---
title: "llama.cpp ggml-metal 内核阅读笔记（decode GEMV、小批量、prefill GEMM、注意力、融合）"
slug: "llama-cpp-metal-kernels"
source_drive_id: "local"
source_url: "https://github.com/ggml-org/llama.cpp"
source_folder: "thesis"
drive_modified: "n/a"
last_synced: "2026-12-10T00:00:00+08:00"
tags: [llama-cpp, metal, gemv, gemm, flash-attention, fusion, apple-silicon, reference]
summary: "llama.cpp ggml-metal 后端（commit e571a692）的 mat-vec、小批量 MMA、mul_mm、FA vec 与非 vec 内核、融合与编码策略的源码阅读笔记，并给出对 Sydrix_RT P2 的采纳顺序。"
---

# llama.cpp Metal 内核阅读笔记

> 来源：`https://github.com/ggml-org/llama.cpp` 浅克隆（`--depth 1`），读取的 commit 为 `e571a692a21a9588bbd591c1f730f77cb2d8e963`，克隆目录为 `.scratch/experiments/20261210-ref-src/llama.cpp`（已 gitignore）。未编译、未运行，所有结论来自源码阅读。
> 用途：P2 重写 decode GEMV、加 simdgroup_matrix GEMM、split-K 注意力与融合的设计输入，见 [`development-plan.md`](../../../dev/development-plan.md)。
> 约定：路径相对 `ggml/src/ggml-metal/`；行号以上述 commit 为准；源码未直接写明、由我推断的内容标「推测」。

## 0. 代码布局与目标硬件

- 内核在 `kernels/*.metal` 与 `kernels/dequantize.h`，这一版已拆成多个文件，不再是单个 `ggml-metal.metal`。
- 常量在 `ggml-metal-impl.h`（N_R0_*、N_SG_*、FC_* 偏移、OP_FLASH_ATTN_EXT_*）。
- 选核与编码在 `ggml-metal-ops.cpp`：mat-mul 分派 L2642–3010，MoE L3059，注意力 L3721 起。
- pipeline 的 nr0/nr1/nsg/smem 在 `ggml-metal-device.cpp`：mul_mv L1070，mul_mm L983，mv_ext L831，mma tiling L902。
- 谓词与重排在 `ggml-metal-common.cpp`；FA vec 调参表在 `ggml-metal-tuning.cpp`；融合表在 `ggml-metal-fusion.cpp`。
- M2 Pro 的能力判定（`ggml-metal-device.m` L1168–1180）：`has_simdgroup_mm` 对应 Apple7 族，为真；`has_tensor` 默认只在 Apple10（M5）上启用（L1117–1140，环境变量可覆盖），M2 Pro 为假。因此 M2 Pro 走 simdgroup_matrix 路径，不走 Metal 4 tensor 路径。
- `gpu_family` 中 M2 为 8（`ggml-metal-tuning.cpp` L276 的 `Apple8 - M2, M2_MAX, M2_PRO`）。

## 1. Decode mat-vec（M=1）

### 1.1 常量

| 类型 | NR0（每 SG 行数） | NSG（每 TG 的 SG 数） | 实现入口 |
| :--- | :---: | :---: | :--- |
| Q4_K | 2（impl.h L66） | 2（L67） | `kernel_mul_mv_q4_K_f32_impl`，`kernels/mul_mv.metal` L1630 |
| Q6_K | 2（L72） | 2（L73） | `kernel_mul_mv_q6_K_f32_impl`，L1882 |
| Q8_0 | 2（L48） | 4（L49） | `kernel_mul_mv_q8_0_f32_impl`，L513 |
| F16 | 2（分派时固定） | min(4, ceil(K/128))（`ggml-metal-device.cpp` L1102） | `kernel_mul_mv_t_t_4_impl`，L1054 |

SIMD 组宽为 32（`kernels/common.h` L23，N_SIMDWIDTH）。

### 1.2 Q4_K（L1630–1737）

- 线程划分：`ix = tiisg/8` 为 4 组，每组处理一个 256 元素超块，循环步长 `ib += 4`；`it = tiisg%8`，`iq = it/4` 选超块内 128 元素的一半，`ir = it%4`。
- 每线程把 32 个激活缓存在 `yl[16]`、`yh[16]` 中，并累加 4 个分段和 `sumy`，供最小值项使用。
- 解包：scale 与 min 用 uint16 掩码（`kmask1=0x3f3f`、`kmask2=0x0f0f`、`kmask3=0xc0c0`）一次展开为 `sc16[4]`。nibble 直接用 uint16 掩码（`0x000F/0x0F00/0x00F0/0xF000`）而不右移，高位 nibble 的 1/256、1/16 折进激活侧的累加（`acc1[1]` 乘 1/256 等）。
- 数学形式：`d*(…sc…) − dmin*(sumy·m)`，最小值项用 `sumy` 一次性减去，不逐元素减。
- 行划分：`first_row = (r0*NSG + sgitg)*nr0`，各 SG 处理不同的行，不做跨 SG 归约。
- 归约：每行 `simd_sum`，`tiisg==0` 写回（L1718–1736）。每次 pass 只处理一列 src1（`r1 = tgpig.y`）。

### 1.3 Q6_K（L1882–1976）

- 线程划分：`tid = tiisg/2`（16 个半块），`ix = tiisg%2`（两个超块交替，`i += 2`），`ip = tid/8`，`il = tid%8`，`l0 = 4*il`；每线程每超块 16 个值。
- 解包：低 4 bit 来自 `ql`，高 2 bit 来自 `qh`，用 `kmask1..4 = 0x03/0x0C/0x30/0xC0` 掩码加移位，结果在 int8 域减 32。
- scale 为 int8 数组，乘在 4 个子累加器上，外层乘 `d`。
- NR0=2、NSG=2、每 SG 自有行、`simd_sum` 归约、每次 pass 一列，与 Q4_K 同构。

### 1.4 Q8_0（L513–586）

- 与 K 系量化不同：同一 TG 的 NSG=4 个 SG 共享同一组 NR0=2 行，**按 K 切分**。每线程 NQ=8 个 int8（`ix = tiisg/4` 为 8 个块组，`il = tiisg%4`），块步长 `NSG*NQ = 32`。
- 每块做 `sumq*d`，没有 nibble 解包。
- 跨 SG 归约：`helper_mv_reduce_and_write`（L169–200），用 threadgroup 内存，每行 NW 个 float。
- 分派：TG 数 `ceil(ne01/NR0)`，不乘 NSG（`ggml-metal-ops.cpp` L2766）；K 系量化为 `ceil(ne01/(NR0*NSG))`（L2768）。两者要分开写。

### 1.5 F16（L1054–1139）

- NB=32 元素/块，NF=16 元素/线程，`ix = tiisg/2`、`il = tiisg%2`，`float4` 点积；K 非 4 的倍数时尾部循环补齐（L1131–1135）。
- 归约同样走 `helper_mv_reduce_and_write`。`ne00 < 32` 走 `_short` 变体（`ggml-metal-device.cpp` L1096）。

## 2. 小批量路径（M = ne11，2 至 16）

### 2.1 选核顺序（`ggml_metal_op_mul_mat_impl`，`ggml-metal-ops.cpp` L2826）

先命中者胜出：

1. `has_simdgroup_mm && ggml_metal_op_mul_mat_use_mma()` → **few-row MMA**（L2642）。
2. src1 为 F32、`ne00 % 128 == 0`，且满足下列之一 → **mul_mv_ext**（L2859–2958）：(a) 类型属于 {F32、F16、BF16、Q1_0、Q2_0、Q4_0、Q4_1、Q5_0、Q5_1、Q8_0、MXFP4、IQ4_NL} 且 `2 ≤ ne11 ≤ 8`；(b) 类型属于 {Q2_K、Q3_K、Q4_K、Q5_K、Q6_K} 且 `4 ≤ ne11 ≤ 8`。
3. `ggml_metal_op_mul_mat_use_mm`：非转置、`has_simdgroup_mm`、`ne11 > 8`、`ne00 >= 32`（`ggml-metal-common.cpp` L35–41）→ **mul_mm**（L3004）。
4. 其余 → **mul_mv**（L2708）。

MMA 谓词（`ggml-metal-common.cpp` L153–165）：src1 为 F32；`rows_min ≤ ne11 ≤ 16`；`ne00 % k_step == 0`；src0 的 nb[0] 等于类型大小；src1 的行步长 16 字节对齐。`rows_min`（L130–150）默认 2，Q4_K/F16/Q5_0/Q5_1/Q2_K/IQ4_NL/MXFP4 为 3，BF16 为 4，F32 为 6。k_step（L108–116）对 BLK 类（Q4_0，以及 rt==1 的 Q8_0）为块大小 32，其余为 `GGML_METAL_MMA_K_CHUNK = 64`。

### 2.2 M2 Pro 上的分派（由规则推出，推测，未实测）

| 类型 | M=1 | M=2 | M=3…8 | M=9…16 | M>16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Q4_K | mul_mv | mul_mv（rows_min=3） | MMA，rt=1 | MMA，rt=2 | mul_mm |
| Q6_K | mul_mv | MMA | MMA，rt=1 | MMA，rt=2 | mul_mm |
| Q8_0 | mul_mv | MMA（BLK，rt=1） | MMA（BLK，rt=1） | MMA（GEN，rt=2） | mul_mm |
| F16 | mul_mv | mul_mv_ext | MMA | MMA | mul_mm |

要点（推测）：在 M2 Pro 上，mul_mv_ext 对 K 系量化与 Q8_0 只在 MMA 前提不满足时才会被选中（如 src1 行步长未 16 字节对齐、src0 指针奇数对齐、转置），常见形状基本走不到。

### 2.3 mul_mv_ext

- `nsg = 2`；`nxpsg` 为 16（ne00%256==0 且 ne11<3）、8（ne00%128==0）或 4（其余）；`r1ptg`：ne11=2→2，3/6→3，4/7/8→4，5→5（L2897–2930）。
- 每线程按 `chpt=4` 个 float4 块推进，同时服务 r1ptg 个 src1 列。K 系量化用 `float4x4` 反量化的变体（`kernel_mul_mv_ext_q4x4_f32_impl`，L706）。分派为 `ceil(ne01/r0ptg) × ceil(ne11/r1ptg) × (ne12*ne13)`（L2958）。

### 2.4 few-row MMA（`kernels/mul_mv_mma.metal`）

- 通用内核 `kernel_mul_mv_mma_gen`（L655–733）：每个实例化含 `NT×RT` 个 8×8 瓦片，NT 为 src0 的 8 行瓦片数，RT 为 src1 的 8 列瓦片数。
- K 切分：`nch = ne00/64`，SG 以 `g = sgitg; g += NSG` 交错取 64 宽的 K 块。每 SG 直接把反量化的 4×4 寄存器片段（每线程 16 个值，`dequantize_func(x + ci/nl, ci%nl, w)`，`nl = QK_NL = 16`）装入 `simdgroup_float8x8`，不经过 threadgroup 内存；src1 同样从 device 内存直接读入 fragment。
- 每个 64-K 块：每个 t 对每个 rt 做 8 次 `simdgroup_multiply_accumulate`。
- 写回：`mul_mv_mma_store`（L67–178）把各 SG 的累加结果写入 threadgroup 的 `red[]`（上限 16 KB），跨 NSG 求和，并在此加入残差（见 §5）。
- 瓦片选择（`ggml_metal_op_mul_mat_mma_tiling`，`ggml-metal-device.cpp` L902–926）：`rt = ne11 > 8 ? 2 : 1`；`nsg = ne01 ≤ 64 ? 32 : (ne01 ≤ 6144 ? 16 : 8)`，再减半到不超过 `ne00/k_step`；`nt = halve(min(4, smem 容量, ne01/(128*8)))`，其中 128 为 `GGML_METAL_MIN_THREADGROUPS`（L866）。`rows0 = 8*nt`，`rows1 = 8*rt`。
- 例：Q4_K、ne00=ne01=4096、M=4，得 rt=1、nsg=16、nt=4，每 TG 32 行、512 线程，共 128×1 个 TG。pipeline 线程数不足时 nsg 减半（L928–937）。

## 3. Prefill mat-mat（`kernel_mul_mm`，`kernels/mul_mm.metal` L36–262）

- 瓦片：`NR0=64`（src0 行）、`NR1=32`（src1 列）、`NK=32`（K 步长）。4 个 SG（128 线程）按 2×2 排布（`ggml-metal-impl.h` L14–15），每个 SG 产出 32×16，累加器 `mc[8]`（4 个 A 片段 × 2 个 B 片段）。
- threadgroup 内存：`sa = 64×32×half = 4096 B`，`sb = 32×32×half = 2048 B`，合计 6144 B（`ggml-metal-device.cpp` L1055–1058）。bc_out 时另加 8192 B 做输出暂存；F32 精度版本为 12288 B。
- 反量化：每线程调用 `dequantize_func`（Q4_K 见 `kernels/dequantize.h` L507）得到 `float4x4`，按 8×8 片段布局（`64*ib + 8*ly + lx`）写入 `sa`。激活 B 以 half 写入 `sb`（精度问题见 §6）。
- 主循环：`loop_k += 32`；屏障后 `ik` 从 0 到 3，每步 4 次 A、2 次 B 的 `simdgroup_load`，接 8 次 `simdgroup_multiply_accumulate`。
- 边界：`FC_mul_mm_bc_inp`（ne00 % 32 != 0）时逐元素补零；`FC_mul_mm_bc_out` 时经 threadgroup 暂存后逐元素写回（L226–262）；tail 行通过 clamp 加载索引处理（L88–89）。
- 函数常量（L4–9）：bc_inp、bc_out、ne12、ne13、r2、r3，每组组合一个 pipeline。
- 分派：`ceil(ne11/32) × ceil(ne01/64) × (ne12*ne13)`，32×4 线程（L3004）。
- `kernels/mul_mm_tensor.metal` 是 Metal 4 tensor 版本，仅 M5 启用（NRA=64、NRB=128，`ggml-metal-device.cpp` L992–993）；M2 Pro 不用。
- MoE 版本 `kernel_mul_mm_id`（L451）配合 `kernel_mul_mm_id_map0`（L271），把 (专家, token) 对按专家分组成瓦片。启用条件 `ne00 >= 64 && ne02 <= 1024 && ne21 >= 32`（`ggml-metal-common.cpp` L44–50）。瓦片数上界见 `ggml_metal_op_mul_mat_id_max_tiles`（`ggml-metal-ops.cpp` L3026）。ne21 不足 32 时走 `kernel_mul_mv_id`（`mul_mv.metal` L3547），每个 (token, 专家) 对做一次 GEMV。

## 4. 注意力

### 4.1 选核规则（`ggml_metal_op_flash_attn_ext_use_vec`，`ggml-metal-ops.cpp` L3321）

- `use_vec = (ne01 < 20) && (head_dim % 32 == 0)`，ne01 为 query 行数。
- tensor 版本（L3333）只在 has_tensor（M5）、非 vec、维度在白名单、`ceil(ne01/nqptg)*ne02*ne03*dk ≥ 8192`、KV 为 F16/BF16 时启用。M2 Pro 不走。
- 因此 M2 Pro：decode 与小 batch 走 vec；prefill 走非 vec（`kernel_flash_attn_ext`，`kernels/fa_common.metal` L679）。

### 4.2 vec（`kernel_flash_attn_ext_vec`，`kernels/fa_vec_common.metal` L53）

- 参数：Q（每 TG 的 query 数，decode 为 1）；C = `OP_FLASH_ATTN_EXT_VEC_NCPSG = 32`（impl.h L150）；NE（模板参数，每个 K 行由 `NL = 32/NE` 个 lane 合作）；NSG（每 TG 的 SG 数，1 至 4）；NWG（KV 方向的 workgroup 数）。
- **split-K**：`nwg = 32`；`nsg` 从 1 起步，当 `2*nwg*nsg*C < ne11 && nsg < 4` 时翻倍（`ggml-metal-ops.cpp` L4383–4420）。推算：ne11=4096 时 nsg=2，ne11≥8192 时 nsg=4。KV 块序号 `ic0 = iwg*NSG + sgitg`，步长 `NWG*NSG`（主循环）。
- 每 SG 内：Q 预先装入 threadgroup 内存（`sq4`）；K 行点积用 `float4` 累加，再用 `simd_shuffle_down` 在 lane 间归约（约 L316–334）；softmax 用 `S[Q]`、`M[Q]` 在线更新，初值 `-FLT_MAX/2`；mask 为 half，用 `simd_max` 判断整块全为 -inf 时跳过。
- 输出：`nwg == 1` 时直接写 dst；否则各 workgroup 把 O、M、S 写入 `htmp`，再由 `kernel_flash_attn_ext_vec_reduce`（`kernels/fa_aux.metal` L393）合并，每行 `32*nwg` 线程，权重 `exp(M − m)`（`ggml-metal-ops.cpp` L4485–4518）。
- GQA：每 TG 只处理 1 个 query head（`nhptg = 1`，L4277）。KV head 映射为 `iq2/(ne02/ne_12_2)`（`fa_vec_common.metal`）。推测：同组 query head 由不同 TG 各自读同一份 KV，靠缓存复用，并非 TG 内共享。
- KV 类型：vec 实例化覆盖 F16、BF16、F32、F8_E4M3、Q4_0、Q4_1、Q5_0、Q5_1、Q8_0，没有 K 系量化 KV。head 维度覆盖 32 至 576（`kernels/fa_vec_*.metal` 实例化表）。
- 调参：`fa_vec_pick`（`ggml-metal-tuning.cpp` L1140）按 (GPU 族, dtype, dk, dv, ne11 桶 {1024, 4096, 16384}, ne01 桶 {2, 3, 4, 5}) 查表，未命中则回退 `fa_vec_baseline_cfg`（Q=1，NE 由 dk/dv 决定，L27–68）。M2 的表项从 L276 起。

### 4.3 非 vec（prefill，`kernels/fa_common.metal`）

- NQPSG=8、NCPSG=64（impl.h L141–142）；`nsg = ne00 ≥ 512 ? 8 : 4`（`ggml-metal-ops.cpp` L4198）。
- QK^T 与 PV 都用 8×8 的 `simdgroup_load` / `simdgroup_multiply_accumulate`（`fa_common.metal` L317–403）。
- 预处理 `kernel_flash_attn_ext_blk`（`kernels/fa_aux.metal` L231）把 mask 的 C×Q 块标为 0（全 -inf，跳过）、1（部分）、2（全零，不读 mask）。另有 pad 内核处理 ne11 不是 64 倍数的尾块。

## 5. 融合与编码

### 5.1 融合表（`ggml-metal-fusion.cpp` L881–930；枚举见 `ggml-metal-fusion.h` L34–45）

- NORM / RMS_NORM + MUL（+ ADD），以及 + SCALE：内核 `kernel_rms_norm_mul_add_f32` 等（`kernels/norm.metal` L111、L178–184），按融合的算子数有 1/2/3 三种变体。
- ADD_CHAIN：连续 2 至 7 个 ADD。
- MUL_MAT + ADD：仅在 few-row MMA 的 store 中加残差（`ggml-metal-ops.cpp` L2655）；mv、mm 路径不融合。
- TOPK_MOE（SOFT_MAX + ARGSORT + GET_ROWS + 归一化或缩放，多种变体）；MOE_REDUCE（MUL + 专家 VIEW + ADD 链，2 至 8 路）；SNAKE；GDN_CACHE；SSM_CONV_SILU。
- 融合组上限 `GGML_METAL_FUSION_MAX = 16`（`ggml-metal-fusion.h` L23）。

### 5.2 编码与屏障

- encoder 为 `MTLDispatchTypeConcurrent`（`ggml-metal-device.m` L848）。只有与前面节点的内存区间冲突时才插入 `memoryBarrierWithScope:Buffers`（`ggml-metal-device.m` L901；`ggml-metal-ops.cpp` L159–255）。冲突判断基于 buffer 内的地址区间（`ggml-metal-common.cpp` 的 `ggml_mem_ranges_*`）。
- 图重排：`ggml_metal_graph_optimize_reorder`（`ggml-metal-common.cpp` L384 起）。对 MUL_MAT、MUL_MAT_ID、ROPE、各类 NORM、MUL/ADD/GET_ROWS/CPY 等安全算子，在 `N_FORWARD = 64`（L524）的前瞻窗口内把互不依赖的节点提前，组成并发集合。
- 命令缓冲：默认 `n_cb = 1`（`ggml-metal.cpp` L707、L803）。n_cb == 1 且无 abort 回调时，图按最多 256 个节点切块，每块编码后立即提交（`ggml-metal-context.m` L570–590），GPU 边跑边编码。n_cb > 1 时用额外线程并行编码，主线程先编码前 `max(64, 0.1*n_nodes)` 个节点（L485–520），注释称 1 到 2 最优。上限 8（L21）。
- 融合不跨命令缓冲：切分边界移到融合组末尾（L495–520）。`GGML_METAL_CONCURRENCY_DISABLE` 可关闭并发（L142）。

## 6. 对 Sydrix_RT 的启示（按优先级）

**P1，应直接采纳**

1. **GEMV 的线程与行划分照抄 ggml 的常量。** Q4_K、Q6_K 用 NR0=2、NSG=2，每 SG 自有行，`simd_sum` 归约，无跨 SG 归约；Q8_0 用 NR0=2、NSG=4，按 K 切分，经 threadgroup 归约。TG 数的公式按类型分别写。
2. **小 M 用 few-row simdgroup MMA，而不是 mul_mv_ext。** 对 MTP 验证的 M=2…5：Q4_K 从 M=3 起、Q6_K 与 Q8_0 从 M=2 起走 MMA。源码注释称这些阈值在 M3 Ultra 上测得（`ggml-metal-common.cpp` L129），M2 Pro 须自测。
3. **decode 注意力用 split-K 加归约内核。** nwg=32、`simd_shuffle_down` 归约、在线 softmax、独立的 reduce 内核。调参表的键含 ne11 桶，我们可先用 baseline（Q=1、NE=4、nwg=32、nsg 按公式），再调参。
4. **prefill GEMM 用 64×32×32 瓦片、4 SG 的 2×2 布局，反量化后经 threadgroup 暂存**，并保留 bc_inp / bc_out 边界处理。这是 M2 Pro 上 mul_mm 的非 tensor 路径。
5. **编码**：单命令缓冲、按 256 节点切块提交；并发 encoder 加区间冲突屏障；做图重排以扩大并发集合。

**P2，随 kernel 一起做**

6. **融合**：residual ADD 放进 GEMV/MMA 的 epilogue（o_proj、down_proj）；RMS_NORM + MUL 融合进 norm 内核。
7. **MoE（P5）**：ne21 ≥ 32 时用 mul_mm_id 按专家分组，否则用 mul_mv_id 对每个 (token, 专家) 对做 GEMV。阈值 32 与瓦片上界公式可以直接借用。

**与 plane 布局的关系（推测）**

- GGUF 的 block_q4_K 把 d、dmin、scales、qs 放在一个 144 字节结构里（`ggml-common.h` 约 L330–337），内核要用 uint16 掩码取 scale。
- 我们的 plane 布局可以把 qs 做成连续 128 字节流，8 个 lane 用 16 字节对齐的向量读取；d、dmin 做成连续 half 数组，可按 8 个超块一次向量化读入；scales 按 12 字节对齐成独立 plane。
- nibble 的「不移位、激活预缩放」技巧（§1.2）在 plane 布局下收益可能变小，因为 nibble 已分开存放。建议先比较两种布局的带宽利用率再决定。
- Q6_K 的 ql 与 qh 也可分开成两个 plane 读取，减少 GGUF 中 qh 的掩码与移位开销。

**未覆盖**：mul_mv_ext 的非量化变体、kernel_mul_mv_id 的内部细节、KV-row 与 sparse 注意力、M5 tensor 路径、IQ 系列类型，以及任何性能数字（未编译运行）。
