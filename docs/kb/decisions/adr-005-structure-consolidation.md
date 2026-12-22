---
title: "ADR-005: P1 之后的结构收敛（每份知识只放一处；前向按 Block 拆分）"
slug: "adr-005-structure-consolidation"
source: "local"
status: "accepted"
updated: "2026-12-10"
tags: [adr, architecture, refactor, dtype, blocks, rust, testing]
summary: "P1 结束后的代码仓 review 结论。原则：每份知识只放一处，新增模型 / dtype / Block 只改一处。已做：新 crate sydrix-format（.sdx 读写、dtype 表、$SYDRIX_HOME 模型库）；转换器测试夹具收进 sydrix_convert::testing（test-support 特性）；CLI / server 去重；删除空壳 sydrix-guide；引擎 dtype 知识收进 format/dtype.hpp 的 kDtypes 表（A 的第一步）。P2 完成：A′（测试侧 codec 表、Rust 单表、跨语言端到端测试）与 B（MetalOps 算子层 + 按 kind 的 Block，GpuForward 只剩层循环，数值逐位不变）。"
---

# ADR-005：P1 之后的结构收敛

## 背景

P1（Qwen3 闭环，pi 端到端）完成后对整个仓库做了一次 review。总体规模不大（生产代码约 10.6k 行：C++ 4.6k、Rust 6k），但有两类问题会随着 P2–P7 加模型、加 dtype、加 Block 而放大：

1. **同一份知识散在多处。** 例如一个量化 dtype 的分组 / 平面布局 / 内核名分布在约 10 个文件；`$SYDRIX_HOME` 的解析写了 2 遍，"列出某模型的已转换量化"写了 3 遍，`.sdx` 头读取在 Rust 里写了 2 遍；合成测试模型（tiny Qwen3 GGUF）写了 2 遍。
2. **引擎前向是一整块。** `blocks/` 只有参数结构体，真正的计算在 `GpuForward::run()` 里按 Qwen 层结构写死。P5 的 MoE、P6 的 SSM / 线性注意力、P3 的异构 Planner 都需要"按 Block 展开成算子序列"的接缝。

## 原则

- **每份知识只放一处**：新增一个模型家族、一个 dtype 或一个 Block kind，应当只需要"加一行表项 / 一个文件 + 对应内核"，不需要在别处补 switch。
- **依赖单向、边界不变**：C ABI 仍是 C++ 与 Rust 的唯一边界；不链接引擎的纯 Rust 部分（格式、模型库、转换器、聊天前端）保持可以单独测试。
- **测试辅助不进正式接口**：测试夹具放在 `test-support` 特性后面。
- **不提前抽象**：没有使用者的 crate / 接口不建（`sydrix-guide` 等到需要结构化输出时再建）。

## 决策与状态

| # | 内容 | 状态 |
| :--- | :--- | :--- |
| C | 新 crate **`sydrix-format`**（纯 Rust）：`sdx`（dtype 表、写入器，新增 `read_header` / `Header` / `TensorEntry`）与 `store`（`sydrix_home()`、`ModelStore`：模型目录、`<quant>.sdx` 路径、已转换量化列表）。`sydrix-convert` 重导出 `sdx`；server 的模型解析、CLI 的 `smoke --all` 与转换默认输出路径、冒烟测试、转换器测试都改用它。 | ✅ 本次完成 |
| D | 合成模型夹具收进 **`sydrix_convert::testing`**（`test-support` 特性；原 `gguf::build` 移入）：GGUF 写入器、测试数据编码（Q8_0 / F16 / BF16 / F32 / K-quant 块）、`TinyQwen3`（config.json、张量清单、GGUF 元数据）、`Hub`（写 HF 缓存目录结构）。`convert_gguf.rs` 与 `engine_e2e.rs` 共用。C++ 的 `engine/tests/support/tiny_model` 直接写 `.sdx` 测引擎本身，保留。 | ✅ 本次完成 |
| E | 小处去重：CLI `convert` 直接用 clap `Args` 结构体（删掉逐字段复制的 `ConvertArgs`）；`api.rs` 把工具调用参数转成有序 map 的 40 行"重建 minijinja map"改成一次遍历；删除 4 行空壳 `sydrix-guide`。 | ✅ 本次完成 |
| A | **引擎 dtype 表**：`engine/src/format/dtype.hpp` 的 `kDtypes`（名字、元素字节或平面布局、是否有 GPU 矩阵内核），`static_assert` 保证表序与枚举一致。已改为查表：`parse_dtype`、`planes_of`、`tensor_bytes`、执行计划的矩阵 dtype 白名单、`GpuForward` 的 embed / matmul 管线（按 `k_embed_<name>` / `k_gemv_<name>` / `k_gemm_<name>` 命名约定加载，按 `index_of(dtype)` 索引）。 | ✅ 完成（剩余部分见 A′） |
| A′ | A 的剩余：① CPU 参考实现（`engine/tests/reference/ref_forward.cpp` 的反量化分支）和 `tiny_model` 的量化改为按表分发（每个 dtype 一个 `dequant_row` 函数，挂在测试侧的表上）；② Rust 侧 `sydrix_format::sdx::Dtype` 与 `sydrix_convert::dtype` 的 GGUF 块映射合成一张表；③ 加一个跨语言测试：Rust 与 C++ 两张表的名字和平面布局一致。 | ✅ P2 完成：① `engine/tests/reference/dtype_codec.{hpp,cpp}`，每个 dtype 一行 `{dequant_row, quantize_row}`，缺行编译失败；② `sydrix_format::sdx::DTYPES` + `sydrix_convert` 的 `GGUF_DTYPES`；③ 按 ADR-006 不加 C ABI，改为 `engine_e2e.rs` 对每种 GGUF 量化走「转换 → C++ 加载 → 生成」，平面尺寸取非 256 倍数，变异检验能抓住平面表错位。同时删除 `q8g128` / `q4g64`。 |
| B | **前向按 Block 拆分**（与 P2 的前向重写一起做，见下）。 | ✅ P2 完成：golden 的 logits 与全部 tap 逐位相同，零分配测试通过；实现与下面草图的差异见「实施记录」 |

## B 的目标结构（P2 实施）

P2 本来就要重写前向（一次前向一个命令缓冲、FlashAttention、分块 Prefill、GPU 采样），先拆接缝再做性能，只改一次。

```cpp
// engine/src/backends/metal/ops.hpp —— 算子层：持有管线与编码器，只懂张量与内核，不懂模型
class MetalOps {
 public:
  void matmul(BufView x, const runtime::MatrixRef& w, BufView y, uint32_t rows, uint32_t n, uint32_t k);
  void rmsnorm(BufView x, BufView y, const runtime::WeightRef& w, const NormShape& s);
  void rope(BufView qkv, const RopeShape& s, uint32_t pos0);
  void kv_store(BufView qkv, KvView kv, const KvShape& s, uint32_t pos0);
  void attention(BufView qkv, KvView kv, BufView out, const AttnShape& s, uint32_t pos0);
  void swiglu(BufView gate_up, BufView out, uint32_t rows, uint32_t inter);
  void add(BufView x, BufView y, uint32_t n);
  Status sync();  // 结束当前命令缓冲（tap / 采样读回时用）
};

// engine/src/blocks/block.hpp —— Block 层：每个 kind 一个实现，由 BlockRegistry 按 kind 创建
class MixerBlock {  // gqa；P5 起 moe 是 FfnBlock，P6 起 mamba2 / gated_deltanet 是 MixerBlock
 public:
  virtual ~MixerBlock() = default;
  virtual void encode(MetalOps& ops, const LayerState& s, uint32_t rows, uint32_t pos0) const = 0;
};
class FfnBlock { /* 同上 */ };

// GpuForward::run 只剩：embed → for layer { norm; mixer->encode; add; norm; ffn->encode; add } → head
```

- `LayerState`：该层在 StatePool 里的视图（KV 槽或 SSM 状态），由 Block 声明自己需要什么状态，StatePool 按声明分配。
- P3 的 Planner 在同一接缝上工作：Block 展开成算子序列后再决定每个算子放在哪个计算单元。
- 验收：拆分前后 golden 对拍、`smoke --all`、引擎测试结果逐位一致（拆分本身不改数值）。

### 实施记录（P2.1，2026-12-10）

与上面草图的差异：

- **一个 `blocks::Block` 基类，不分 `MixerBlock` / `FfnBlock`**：两者接口完全相同，角色只决定在注册表的哪张表里按 kind 查找（`registry.cpp` 的 `kMixers` / `kFfns`，新增 kind = 一个 Block 文件 + 一行）。
- **Block 自己绑定权重**：`bind(WeightBinder&, layer)` 按规范名取张量，执行计划里原来那份「名字 → 槽位」映射删掉了。
- **`BlockFootprint` 代替 `LayerState`**：Block 声明每位置状态字节、每行 scratch 字节和 rotary_dim（ADR-006 接缝 ①）；StatePool 每层分一块状态缓冲，所有 Block 共用一块 scratch。Block 在这些区域里自己排布。
- **`MetalOps` 是每次前向一个的栈对象**，持有那次前向的命令缓冲（第一次编码时打开，`sync()` 结束），所以多个会话共享的 `GpuForward` 不需要可变状态。逐元素内核的 threadgroup 宽度取自最小 `runtime::ChipProfile`；内核本身的几何约定仍在 `sdx_shared.h`。
- `WeightRef` / `MatrixRef` 移到 `runtime/weight_ref.hpp`，避免 Block 与执行计划互相包含。（2026-12-22 起在 `format/weight_ref.hpp`；`GpuForward` 移到 `runtime/`，消除 `backends/metal` 与 `runtime` 的循环依赖，规则见 development-conventions §2.1。）

## 不改的部分

- 三层 FFI（C ABI → `sydrix-sys` → `sydrix`）：标准做法，每层都很薄。
- `sydrix-chat` 不依赖引擎、可单独测试的边界。
- 转换器流水线（读源 → 家族映射 → 分段 → 写文件）。

## 影响

- 新增 dtype：C++ 表加一行 + 两个内核 + 测试侧 codec 表一行；Rust 的 `DTYPES` 一行 + `GGUF_DTYPES` 一行。
- 新增模型路径相关功能一律经 `sydrix_format::store::ModelStore`。
- 新的合成模型测试一律用 `sydrix_convert::testing`。
