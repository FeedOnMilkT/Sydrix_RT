---
title: "MLX Metal 内核实现阅读笔记（steel GEMM、量化 qmv/qmm、SDPA、rms_norm、rope）"
slug: "mlx-metal-kernels"
source_drive_id: "local"
source_url: "https://github.com/ml-explore/mlx"
source_folder: "thesis"
drive_modified: "n/a"
last_synced: "2026-12-10T00:00:00+08:00"
tags: [mlx, metal, simdgroup-matrix, gemm, quantized, sdpa, decode, prefill, m2-pro]
summary: "MLX Metal 后端内核的结构与 host 端参数选择规则：steel GEMM 的 tile 与对齐特化、affine 量化的 qmv/qmv_mma/qmm 分派与寄存器/threadgroup 反量化、decode SDPA 的 1-pass 与 2-pass 分块规则、steel 注意力的在线 softmax，并对照 Sydrix_RT 给出 P2 的落地建议。"
---

# MLX Metal 内核阅读笔记

> 源码：[ml-explore/mlx](https://github.com/ml-explore/mlx) 浅克隆，commit `b38ebf459895a8b93880340d613ee4815b176cb1`（`git rev-parse HEAD`），位于 `.scratch/experiments/20261210-ref-src/mlx/`（`.scratch/` 已 gitignore）。只用 grep / sed / cat 阅读，未编译、未运行。下文路径均相对 `mlx/` 源码根。
> 用途：P2 的 simdgroup_matrix GEMM（prefill）、decode GEMV、长上下文 decode 注意力、prefill 注意力。
> 标记约定：「推测」表示从代码结构推断、源码中没有直接写出；未标注的结论都有文件与符号引用。行号取自本次阅读，个别为近似值（写作「附近」）。

## 0. 前提

- 本机是 M2 Pro。MLX 用 `get_architecture_gen()` 与 `gen < 15`（M3 之前）区分路径；quantized.cpp:740 的注释直接写到「M2 Pro」，所以 M2 Pro 视为 gen 14（推测，需在本机打印确认）。
- MLX 还用 `get_architecture().back()` 的后缀字母区分设备：'g'/'p' 为小型，'d' 为 Ultra，其余为中型。M2 Pro 的后缀在源码中没有标注，下文依赖它的分支都标「推测」。
- NAX（`metal::is_nax_available()`，M5 世代的张量加速路径）本机不可用，只记录门控，不展开。

## 1. Steel GEMM（`steel/gemm/`）

### 1.1 kernel 结构（`gemm.h`）
- `GEMMKernel<T,U,BM,BN,BK,WM,WN,transpose_a,transpose_b,MN_aligned,K_aligned>`（gemm.h:37 起），入口 `run()`（:140）。线程组大小 `WM·WN·32`（:46）；host 默认 WM=WN=2，即 128 线程、4 个 simdgroup。
- threadgroup 内存 padding：每行额外 `16/sizeof(T)` 个元素（:38-39），fp16/bf16 即 +8 元素（16 字节）。A、B 的块尺寸在转置与否之间切换（:40-43）。
- 主循环 `gemm_loop`（:78-137）：`barrier → loader 搬入 As/Bs → barrier → mma → loader.next()`。K 不整除 BK 时在循环后补一个尾块，用 `load_safe` 做边界清零（:122-136）。
- 对齐特化：`MN_aligned`、`K_aligned` 是模板参数，host 通过 function constant 200/201/202 传入（matmul.cpp:258-260、427-429），kernel 名带 `_align_M_t/n` 后缀。MN 对齐时走 `load_unsafe` 快路径（:185-222）；否则按边界 tile 是否整块在界内分四种特化（:225-290），边界输出用 `store_result_safe`。
- swizzle：`tid_y = (tid.y << swizzle_log) + (tid.x & mask)`（:154-156）。非 NAX 的 `steel_matmul_regular_axpby` 固定 `swizzle_log = 0`（matmul.cpp:465，注释为 TODO）。

### 1.2 Loader 与 MMA（`steel/gemm/loader.h`、`mma.h`）
- `BlockLoader<T,BROWS,BCOLS,dst_ld,reduction_dim,tgp_size>`（loader.h:16 起）：每线程读 `n_reads = BROWS·BCOLS/tgp_size` 个连续元素（向量化 `ReadVector`）。`load_unsafe` 直接拷贝；`load_safe` 逐元素判界并补零。
- `BaseMMAFrag<T,8,8>`（mma.h:33 起）：一个 8×8 `simdgroup_matrix` 片段，每线程持 2 个元素（kElemCols=2）。
- `BlockMMA`（mma.h:439 起）：`TM = BM/(8·WM)`、`TN = BN/(8·WN)`（:464-466）；每个 simdgroup 持 `TM×TN` 个累加片段 `Ctile`（:483）。`mma()`（:514 起）沿 BK 以 8 为步长，每步加载 A 的 `TM×1` 与 B 的 `1×TN` 片段后 `tile_matmad`。累加类型默认 float。`store_result`（:542）与 `store_result_safe`（:579）分别写全 tile 与裁剪写。

### 1.3 Host 的 tile 选择（`matmul.cpp`）
- `GEMM_TPARAM_MACRO(devc)`（matmul.cpp:88-173）：
  - 小设备（'g'/'p'）：float32 为 64/32/32、2×2；half/bf16 为 64/64/16、1×2。
  - Ultra（'d'）：输出 ≥ 2^20 元素时再按 dtype 细分（:112-134）。
  - 其它（中型，推测 M2 Pro 属此类）：64/64/16、2×2（:166-171）。
- `steel_matmul_regular_axpby`（matmul.cpp:360 起）：默认 64/64/16、2×2（:388-389）；**M ≤ 32 且 batch·K·N ≥ 2^18 时改为 32/32/16、2×2**（:393-399，注释「few rows」）。grid = (ceil(N/BN), ceil(M/BM), batch)，group = (32, WN, WM)（:488）。
- Split-K（`steel_gemm_splitk_axpby`，matmul.cpp:528 起）：`bm = M<40 ? 16 : 32`，`bn` 同理，bk=16，2×2（:552-555）。`split_k_partitions = min(max(2, nextpow2(_tk/(_tm·_tn))), 32)`（:557-559），其中 `_tm=ceil(M/32)`、`_tn=ceil(N/32)`、`_tk=K/16`。部分和写入 float32 `[P,M,N]`，再由 `steel_gemm_splitk_accum_*` 归约（kernel 在 `steel/gemm/kernels/steel_gemm_splitk.h`）。
- 进入 split-K 的门槛（matmul.cpp:966-982）：非 NAX、batch=1、`_tm·_tn ≤ threshold`（threshold：devc 为 's' 或 'd' 时 2048，否则 1024；此处 `_tm,_tn` 按 16 粒度计算）、`_tk ≥ 8` 且 `K ≥ max(M,N)`。
- gemv_wide（matmul.cpp:1421 起）：`get_architecture_gen() < 15` 直接返回空，注释说明 M3 之前的世代受限于 load 发射速率，不受益于摊销。**即 M2 Pro 不走 gemv_wide。**

## 2. 量化内核（`quantized.h`、`quantized.metal`、`quantized.cpp`）

### 2.1 Affine 格式与打包
- `get_pack_factor`（quantized.h:17-19）：bits 为 3/5 时每个 pack 8 个值，bits 为 6 时 4 个，否则 `wsize/bits`。`get_bytes_per_pack`（:22-25）：2 的幂位宽为 `wsize/8` 字节，3/6 位为 3 字节，5 位为 5 字节。即非 2 的幂位宽按字节组打包。
- 反量化（`dequantize`，quantized.h:617-624，bits=4）：`w = scale·q + bias`。高半字节用 `scale/16` 乘未移位的 `w & 0xf0`，省掉移位。
- 每个 group 一个 scale 与一个 bias，均为 T（全精度），group 实例化为 32/64/128，bits 实例化为 1,2,3,4,5,6,8（quantized.metal:225-258）。

### 2.2 Host 分派（`quantized.cpp`）
`QuantizedMatmul::eval_gpu`（:2571 起）：transpose=true（线性层常见的 W^T 布局）走 `dispatch_qmm_t`（:2446）；transpose=false 时，M ≥ 4 走 `qmm`，M < 4 且 K < 1024 走 `qvm`，否则走 `qvm_splitk`（split_k = K>8192 ? 32 : 8，:812 起）。

`dispatch_qmm_t`（:2446-2569，非 batched 时）按序判定：
1. M ≤ 16 且 `use_qmv_mma` → `qmv_mma`。
2. affine 且 `use_qmm_int_nax` → NAX（M5），本机不走。
3. 8 ≤ M < vector_limit、M·N ≥ 16384、NAX split-K 可用 → NAX，本机不走。
4. M ≥ vector_limit → batch=1 时 `qmm_splitk`，否则 `qmm`。
5. 其余 → `dispatch_qmv`（:2387）：K=128，或 K=64 且 bits≥2（位宽为 2 的幂）→ `qmv_quad`；M ≥ 2 且 `use_qmv_wide`（affine 需 gen≥15）→ `qmv_wide`；否则 `qmv`。

- **vector_limit**（`get_qmv_batch_limit`，:89-147）：gen 13/14 非 Ultra 时，D,O ≤ 2048 → 14；D,O ≤ 4096 → 10；其它 → 6（gen13 的 's' 为 7）。
- **qmv_mma 门槛**（`use_qmv_mma`，:640-693，affine 非 NAX）：min_rows = 3（gen<15 非 Ultra）或 4；K % 128 == 0；N,K ≥ 512、N % 16 == 0；**N·K ≥ 2^21（gen<15）或 2^20（gen≥15）**。

### 2.3 各 kernel 的数据路径
- **qmv / qmv_fast**（`qmv_impl` quantized.h:965 起，`qmv_fast_impl` :851 起）：每 TG 2 个 simdgroup，每 simdgroup 4 行输出，TG 为 (32,2,1)，覆盖 8 行（quantized.cpp:481-496）。`qmv_fast` 要求 `K % (pack_factor·(bits==2?1:2)·32) == 0`，4-bit 即 K % 512 == 0（:151-152）。4-bit 时每线程 16 个 x 值，`block_size = 512`。**权重直接从 device 读入寄存器（`qdot`），不经 threadgroup 内存**；x 一次性读入 float 寄存器数组，行末 `simd_sum`。`qmv` 与 `qmv_fast` 的区别仅在 K 对齐假设与 packs_per_thread（block 为 256）。
- **qmv_quad**（quantized.cpp:406 起）：K=128 或 64 的小内积，单 simdgroup TG，`results_per_quadgroup = 8`。
- **qmv_wide**（`qmv_wide_impl` quantized.h:1128；host :551 起）：一次权重流摊给多个输入向量。tile_cap = 8（affine）或 5（fp）；k_lanes = 8（affine）或 16（fp）；2 个 simdgroup。affine 仅在 gen≥15 启用（:545-547），**M2 Pro 不走**。
- **qmv_mma**（kernel `affine_qmv_mma`，quantized.h:1928 起；host :712-810）：不用 threadgroup 内存。
  - 每个 simdgroup 沿 K 处理 `BK = 128` 的块，WK 个 simdgroup 沿 K 切分（`k = simd_gid·BK; k += WK·BK`），最后跨 simdgroup 归约。
  - 权重以 uint4 从 device 读入，在寄存器里用 0x6400 位技巧把 4-bit 值转成 half 的 `1024+q` 再减去，随后做 8×8 simdgroup 矩阵乘。
  - 行 tile TM = 1（M ≤ 8）或 2（M ≤ 16）（:731）。
  - host 参数：wk=4、bn=16；**gen<15 的 affine、tm=1 时 bn=32**（:740-743，注释提到 M2 Pro）。TG = (32, wk, 1)，grid = N/bn（:809）。
- **qmm_t**（`qmm_t_impl` quantized.h:1332-1460；实例 `affine_qmm_t` 在 quantized.metal 的 `instantiate_qmm_all`）：
  - 默认 BM=BN=BK=32（:1338-1340），WM=WN=2（:1362-1363），128 线程。
  - X 用普通 `BlockLoader`（:1373）。W 用 `QuantizedBlockLoader`（quantized.h:674 起）**在 threadgroup 中反量化**：每线程读一次 group 的 scale/bias（`load_unsafe`，:736-747），把 `n_reads` 个 pack 解码成 T 写入 `dst`，之后与普通 GEMM 一样走 `BlockMMA`。
  - `BK_padded = BK + 16/sizeof(T)`（:1367）。`num_els < BM` 或 `num_outs < BN` 时切到 `load_safe` 分支（:1405-1453）。
  - 64×64 tile 只在 fp4 半精度 loader（`use_fp4_half_loader`）且 transpose 时启用，并要求 tgs_64 ≥ 160（非 Ultra），quantized.cpp:1430-1441。
- **qmm_n**（`qmm_n_impl` :1461 起）：非转置权重，`BN_padded = BN + 16/sizeof(T)`，X loader 的 n_reads 固定为 4（:1500）。
- **qmm host**（quantized.cpp:1387 起）：wm=wn=2，bm=bk=bn=32，grid = (ceil(N/bn), ceil(M/bm), B)，group = (32, wn, wm)。
- **qmm_splitk**（quantized.cpp:1696 起）：bm=bn=32，`split_k = max(1, 512 / current_tgs)`，并要求 K 被 split_k·k_align 整除，否则逐步减 split_k；≤1 时退化为 `qmm`。

## 3. Decode 注意力（`sdpa_vector.h`、`scaled_dot_product_attention.cpp`）

### 3.1 1-pass：`sdpa_vector`（sdpa_vector.h:25-212）
- `BN = 32`（TG 内 simdgroup 数）、`BD = 32`（每 simdgroup 的 lane 数）（:53-54）。每 lane 持 `qk_per_thread = D/32` 个 q 元素与 `v_per_thread = V/32` 个输出元素（:55-56）。
- 每个 simdgroup 扫描 key `lo + simd_gid, +32, …`（:130），即 32 个 simdgroup 沿 KV 长度交错并行；每个 key 的 score 用 `simd_sum` 归约（:153）。
- 在线 softmax（:159-168）：`new_max = max(old, s)`，`factor = exp(old−new)`，`sum = sum·factor + exp(s−new)`，`o = o·factor + exp(s−new)·v`。
- 跨 simdgroup 合并：`outputs[BN·BD]`、`max_scores[BN]`、`sum_exp_scores[BN]` 位于 threadgroup（:66-68，:185-201）。
- host：`group_dims = 1024`，`grid = (B·H_q, qL)`，即一个 TG 处理一个 query 头，内部 1024 线程并行扫 KV。
- GQA：`kv_head_idx = q_head / gqa_factor`（:73）。各 query 头各自读同一 KV 头，无共享（推测：KV 读取量约为 gqa_factor 倍）。

### 3.2 2-pass：`sdpa_vector_2pass_1` / `_2`（sdpa_vector.h:214 起；host :802 起）
- `sdpa_vector_2pass_1`：`TK = (D+V > 512) ? 2 : 4`（:214），每轮先发出 TK 组 K/V 的加载。key 划分**交错**：`i = block_idx`，`i += blocks`（:317 与 :408 附近）。每个 block 写出部分 o（V 维）及 float32 的 `sums`、`maxs`（:282-283，:460-461）。
- `sdpa_vector_2pass_2`（sdpa_vector.h:614 起）：先在 `blocks/BN` 段上求全局 max（:48-51），再用 `exp(maxs − gmax)` 加权 `sums` 得到 `sum_exp`（:54-58），按 factor 加权归并 partial o（:61-70），最后 threadgroup 内 `simd_sum` 并除以 `sum_exp`（:74-78）。
- **GQA 变体** `sdpa_vector_2pass_1_gqa<T,D,V,G,HPT>`（sdpa_vector.h:474 起）：key 划分改为**连续块**（`chunk = ceil(N/blocks)`，:510-513）；每个 simdgroup 负责若干个 query 头（HPT 个），同一份 K/V 在寄存器中被这 HPT 个头复用（:543-565），KV 只读一次。
- 门槛（scaled_dot_product_attention.cpp:819-826）：`gqa_factor == 8 且 D ∈ {64,128}`，或 `gqa_factor ∈ {12,16} 且 D == 128`；且 qL=1、无 mask/sinks/window、`k.shape(2) ≥ 8192`。
- **blocks 选择**（:840-872，`n_simds = gqa_factor·qL`，`n_keys` 为可见 key 数）：
  - 'd'：128；n_simds ≤ 2 且 n_keys > 8192 → 256；n_simds ≥ 6 时 16384–65535 → 512，≥65536 → 1024。
  - 's'：64；n_keys > 1024 且 n_simds > 4 时，≤8192 → 128，≤32768 → 256，≤65536 → 512，其余 → 1024。
  - 其它（推测含 M2 Pro）：n_simds ≥ 4 → 64，否则 32。
  - 环境变量 `MLX_SDPA_BLOCKS` 可覆盖，并向上取整到 32 的倍数（:873-877，注释说明归约按 32 段消费，尾部否则被丢弃）。
- Grid = (kv_heads, B, blocks)，group = (32, gqa_factor, qL)（:884 附近）。中间缓冲：partial o 为 q 的 dtype `[…, blocks, V]`，sums/maxs 为 float32（:889-899）。

### 3.3 1-pass 与 2-pass 的选择（:1967-1986）
- 走 2-pass 当：`devc ∈ {'d','s'}` 且 n_keys ≥ 1024；或 `kv_heads < q_heads` 且 n_keys ≥ 4096（GQA）。
- 否则先试 1-pass；`sdpa_vector` 返回 false（如 `maxTotalThreadsPerThreadgroup < 1024`）时退化到 2-pass。
- 另有判定（:50-67）：D ∈ {64,72,80,96,128,192,256}、qL ≤ 8、`rows = qL·gqa` 位于 `(max_vector_rows, 128]`（gen<15 时 max_vector_rows=8，否则 32）时，走 blocked 路径而非 vector 路径。

### 3.4 对 Sydrix 的意义
- Sydrix 的 `engine/shaders/attention/k_attention.metal` 中 `k_attention` 是「一个 simdgroup 负责一个 head，按 32 个 key 一批顺序扫描」（第 61 行起的 `j0` 循环，第 73-76 行的 `simd_max`/`simd_sum`）。
- 与 MLX 1-pass 对比：MLX 每 TG 1024 线程并行扫 key，我们每 head 只有 32 线程。与 2-pass 对比：我们不沿 KV 长度切块，并行度只有 `n_heads` 个 simdgroup，在 16 核 GPU 上难以吃满带宽（推测，需 roofline 实测）。

## 4. Prefill 注意力（`steel/attn/`）

- kernel `attention<T,BQ,BK,BD,BV,WM,WN,…>`（`steel/attn/kernels/steel_attention.h`，:71 起）。
- host（scaled_dot_product_attention.cpp:545-562）：BQ=32；BK = `(BD==256 && dtype≠f32 && 'd') ? 32 : (BD<128 ? 32 : 16)`；WM=4；WN = `BD==256 ? 2 : 1`。TG = WM·WN·32 线程。
- 静态断言 `BQ == WM·8`（:651）：每个 simdgroup 负责 8 行 query（TQ=1）。
- padding：`padQ = padK = padV = 16/sizeof(T)`（:172-174）。K 与 V 共用 `KV_smem`，大小取两者较大值（:180-182）。
- `q_in_registers = (WN==2) && (BK==32 || sizeof(T)==4)`（:183）：满足时 Q 留在寄存器（`Qtiles`），不进 threadgroup。
- 在线 softmax 在 2 的幂域：`scale = params->scale · M_LOG2E`（:229、:713），用 `exp2`（`ExpSubOp`，:56-59）。每个 kb 块：算 S（`tile_matmad`）；WN=2 时两个 simdgroup 经 threadgroup 交换半块 S（`s_xchg`，约 :366-380）；乘 scale；求行 max；`factor = exp2(old−new)`；`sum = sum·factor + Σ`；`O ← O·factor`（约 :520-560）。
- 因果掩码：`kb_lim` 由当前 q 块的最大位置决定，整块跳过（:140-150）。K 长不整除 BK 时，在 kb 循环内对 `kb == NK_aligned` 的块写 `-inf`。
- NAX 版（`steel_attention_nax`，host :254-261，BQ=64、BK=32、WM=4）只在 M5 路径启用。

## 5. 融合与其它 decode 相关算子

### 5.1 rms_norm（`rms_norm.metal`、`normalization.cpp`）
- `RMS_N_READS = 4`、`RMS_LOOPED_LIMIT = 4096`（`kernels/defines.h:15-16`）。
- `rms_single_row`（rms_norm.metal:13 起）：一个 TG 处理一行（`gid` 为行号）。每线程读 4 个连续元素，`simd_sum`，经 `local_sums[32]` 跨 simdgroup 归约，再逐元素乘权重写出。
- host（normalization.cpp:61-80）：axis ≤ 4096 时线程数 = `32·ceil(ceil(axis/4)/32)`，例如 D=2048 → 512 线程、16 个 simdgroup（:73-76）。超过时走 `rms_looped`，线程数取 `maxTotalThreadsPerThreadgroup`，按 `lsize·4` 步长循环。
- 本次阅读中未见 rms_norm 与残差加或 QKV 投影的融合 kernel（未检查其它文件）。

### 5.2 rope（`rope.metal`、`rope.cpp`）
- 文件头部的 function constant：`forward`、`traditional`、`hs_transpose`。`traditional` 决定相邻配对还是半劈配对（`rope_single_impl` 与 `rope` 的 `traditional` 分支）。
- `rope<T,IdxT,N=4>`（rope.metal:84 起）：**一个线程处理同一（位置、配对）下的 N=4 个头**（`head_idx = (pos.z·N) % n_head_up`）。位置为 `pos.y + offset`，offset 来自按 batch 索引的缓冲。
- cos/sin 在 kernel 内用 `metal::fast::cos/sin` 现算，不用表。
- host 用 `dispatch_threads`，grid = (dim0, dim1, dim2)（rope.cpp:136-168）。
- 本文件范围内未见 rope 与 attention 的融合 kernel（推测：图层级决定融合，不在本文件）。

## 6. 对 Sydrix_RT 的启示（按优先级）

**启示 1：K-quant GEMM 直接套用 `qmm_t` 的结构。**（推测，需实测）
- BM=BN=32、BK=32，4 个 simdgroup（WM=WN=2，128 线程）；`simdgroup_matrix` 8×8，TM=TN=2，每 simdgroup 4 个 float 累加片段。
- 权重在 threadgroup 反量化成 half 瓦片，行 padding 16 字节；X 瓦片用普通 loader。
- BK=32 与 K-quant 块边界对齐（背景知识，未在 MLX 中读到，需对照 llama.cpp 的 ggml-quants 确认）：Q4_K 的 sub-block 为 32 元素，Q8_0 的 block 为 32 元素，Q6_K 的 sub-block 为 16 元素（BK=32 覆盖两个）。因此 Q4_K、Q8_0 每个 BK 瓦片恰好对应 1 组 scale。

**启示 2：MLX affine 与 K-quant 的差异及代价。**
- MLX affine：每 group（32/64/128）一个全精度 scale 与 bias，`w = s·q + b`，位宽 2–8，无超块。
- Q4_K（背景知识）：超块 256 元素、8 个 sub-block，每个 sub-block 有 6-bit 的 sc、m，超块级 fp16 的 d、dmin，`w = d·sc·q − dmin·m`。每个 32 元素 sub-block 在数学上就是一个 affine group（s = d·sc，b = −dmin·m），可以在加载期展开成 fp16 的 (s, b) 对，直接复用 `QuantizedBlockLoader` 的做法（展开有 fp16 舍入，与 ggml 的 float 计算略有差异）。
- 代价（推测）：Q4_K 每 256 元素 144 字节（4.5 bpw）；展开为 8 对 fp16 (s,b) 需额外 32 字节，约 5.0 bpw，权重带宽增加约 11%。若 scale 留在 planes 中按需读取，可避免这部分增量。
- Q6_K 无 min，`w = d·sc·q`，等价于 bias=0 的 affine。Q8_0 同理（`w = d·q`）。

**启示 3：按 M 分派，阈值以 MLX 数值为起点。**
- M = 1–2（decode）：`qmv_fast`（K % 512 == 0）或 `qmv`，寄存器内反量化，每 TG 8 行。
- M = 3–16（MTP verify、小 batch、MoE 专家的小 M）：`qmv_mma`，TM=1（M≤8）或 2（M≤16），WK=4，BN=16（M2 Pro 上 tm=1 时 BN=32）。门槛 N·K ≥ 2^21、N%16==0、K%128==0。
- M ≥ 17 或不满足 qmv_mma 门槛时（prefill 分块 128–2048）：先看 vector_limit（D,O ≤ 2048 时为 14），M ≥ vector_limit 进入 `qmm_t` 32×32×32。`qmm` 的 grid 为 ceil(N/32)·ceil(M/32)，大 M 下远超 512 个 TG，不会触发 split-K；只有 batch=1 且 tile 数很少（如小 N 的 lm_head 或小专家）时才走 `qmm_splitk`（目标 512 TG）。
- dense steel GEMM 的 medium 默认值 64×64×16（2×2）可作为 prefill 候选；M ≤ 32 时改用 32×32×16。需要在 M2 Pro 上对 M=128、512、2048 实测 64×64 与 32×32 的差异（推测）。

**启示 4：decode 注意力改为 2-pass。**
- 最低成本的改进：把 KV 长度切成 `blocks` 段（按 n_keys 取 MLX 的表，推测 64–256 段），每个 `(kv_head, batch, block)` 一个 TG，写出 partial o、max、sum；再加一个归约 kernel，照抄 `sdpa_vector_2pass_2` 的两段式归并。门槛 n_keys ≥ 1024 才切块。
- GQA：照抄 `sdpa_vector_2pass_1_gqa` 的做法，让同一 KV 头的多个 query 头复用寄存器中的 K/V，KV 读取降为 1/G。
- 划分方式：通用版交错（`i += blocks`），GQA 版连续。若我们的 KV 按 head 连续存放，连续块对预取更友好（推测）。

**启示 5：prefill 注意力沿用 steel_attention 的形态。**
- BQ=32、WM=4（每 simdgroup 8 行 query）、BK=16（D≥128）或 32（D<128）、WN=1（D=256 时 WN=2）。
- 在线 softmax 用 exp2，scale 预乘 log2(e)，O 在每个 kb 块末尾 rescale；因果用 `kb_lim` 整块跳过。
- Q 留寄存器的条件：WN=2 且（BK=32 或 fp32）。

**启示 6：不照搬 gen≥15 与 NAX 分支。**
- MLX 在 gen<15（M2 Pro）上禁用了 gemv_wide、affine 的 qmv_wide，且 qmv_mma 的 bn=32 是为 M2 Pro 调过的。P2 应以 M2 Pro 为基准单独校准阈值，不能直接用 M3+ 或 M5 的数字。

## 7. 未读与未验证
- 未读：`gemv.h`（dense GEMV 的 fp 路径）、`steel/attn/nax.h` 与 NAX kernel 细节、`sdpa_blocked.h`、`fp_quantized.*`、`steel/gemm/kernels/steel_gemm_splitk.h` 的归约细节。
- 未验证：所有阈值都来自 commit b38ebf4 的当前代码；M2 Pro 的架构后缀与 gen 值未在本机确认；未编译、未跑 benchmark。
