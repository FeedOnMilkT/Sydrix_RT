---
title: "ArchDescriptor 模型结构描述符"
slug: "arch-descriptor"
source: "local"
status: "accepted"
updated: "2026-12-25"
tags: [spec, arch-descriptor, model-decoupling]
summary: "写入 .sdx 头部 arch 字段的规范化模型结构描述 v1：字段定义与默认值、逐层 mixer/ffn kind 登记表、规范张量名（含按行分段存储）、校验规则和 Qwen3-0.6B 完整示例。引擎据此组装 Block 与执行计划，从不按模型名分支。"
---

# ArchDescriptor 模型结构描述符 v1

> 由 `crates/sydrix-convert/src/arch/<family>.rs` 从 HF `config.json` 生成，写进 `.sdx` 头部的 `arch` 字段（[sdx-format.md](sdx-format.md) §2）。引擎侧由 BlockRegistry 按 `kind` 查找 Block 实现。
> 状态：**accepted**。v1 的顶层字段与 P1 需要的 kind（`gqa`、`dense_swiglu`）已定稿；登记表里其他 kind 的参数在对应阶段实现时补全——只追加参数，不改已有参数含义，所以不需要升 `arch_version`。

## 1. 原则

1. **描述结构，不描述模型名。** 引擎不读 `model_id` 或 `source.id` 做分支；同结构的不同模型（如 Qwen3 0.6B / 1.7B / 4B）只是数字不同。
2. **规范化。** 各家 `config.json` 的同义字段（`num_key_value_heads` / `n_kv_heads` / `multi_query_group_num`…）由转换器统一翻译；引擎只认本文件的名字。
3. **显式优于默认。** 转换器写出所有字段，即使等于默认值；默认值只为手写测试用的小描述符服务。
4. **加载期失败。** 不认识的 `kind`、缺必填参数、形状对不上，`sdx_model_load` 直接返回 `SDX_ERR_UNSUPPORTED` / `SDX_ERR_FORMAT`，不在运行期才出错。

## 2. 顶层字段

| 字段 | 类型 | 必填 | 说明 |
| :--- | :--- | :--- | :--- |
| `arch_version` | int | ✅ | 当前为 `1`；引擎遇到更大的版本返回 `UNSUPPORTED` |
| `vocab_size` | int | ✅ | 词表大小（嵌入矩阵行数，可能大于 tokenizer 实际词数） |
| `hidden` | int | ✅ | 残差流宽度 |
| `n_layers` | int | ✅ | 层数，必须等于 `layers` 展开后的长度 |
| `context_length` | int | ✅ | 训练时的最大上下文 |
| `tie_embeddings` | bool | ✅ | `true` 时没有 `lm_head` 张量，输出层复用 `tok_embd` |
| `norm` | object | ✅ | `{"kind": "rmsnorm" \| "layernorm", "eps": float}`；`rmsnorm` 可带 `"offset": 1.0`（Gemma 式 `x*(1+w)`），默认 `0.0` |
| `rope` | object | ✅ | `{"kind": "neox" \| "gptj" \| "none", "theta": float, "rotary_dim": int, "scaling": null \| {...}}`；`rotary_dim` 默认等于 `head_dim` |
| `layers` | array \| object | ✅ | 逐层描述，见 §3 |
| `final_norm` | bool | ✅ | 输出前是否有 `output_norm` |
| `heads` | object | ✅ | `{"mtp": null \| {...}}`，见 §4.1（`lm_head` 是否独立由 `tie_embeddings` 决定） |
| `activation_dtype` | string | — | 参考实现的激活精度，`"bf16"` / `"f16"` / `"f32"`，只用于对拍容差，默认 `"bf16"` |

`rope.scaling` 目前支持 `{"kind": "yarn", "factor": float, "original_context": int, "beta_fast": float, "beta_slow": float, "attention_factor": float}`，语义同 HF `transformers` 的 YaRN。`attention_factor` 同时乘在旋转后的 Q 和 K 上，因此要求 `rotary_dim == head_dim`；缺省为 `0.1·ln(factor) + 1`。`{"kind": "linear", "factor": float}` 只登记、未实现。新增种类按 §8 流程登记。

顶层 `rope` 是各层的默认值。某一层的位置编码不同时，在它的 `mixer` 里写一个同样格式的 `rope` 对象，整个替换默认值（不逐字段合并）。例：Mellum 的全局层用 YaRN，滑窗层用不缩放的 RoPE。

## 3. 层描述

### 3.1 两种写法

- **完整数组**：`"layers": [ {layer}, {layer}, ... ]`，长度 = `n_layers`。
- **压缩写法**：`"layers": {"pattern": [ {layer}, ... ], "repeat": r}`，展开为 `pattern` 重复 `r` 次，`len(pattern) * r` 必须等于 `n_layers`。用于 Gemma / Mellum 这类「几层滑窗 + 一层全局」的周期结构。

### 3.2 单层

```json
{"mixer": {"kind": "<mixer-kind>", ...参数}, "ffn": {"kind": "<ffn-kind>", ...参数}}
```

每层固定结构为 pre-norm 残差：`x = x + mixer(attn_norm(x))`，`x = x + ffn(ffn_norm(x))`。两个子块可以缺一个（写成 `null` 或不写），但不能都缺：Nemotron-H 的每一层只有一个 mixer 或只有一个 ffn，缺的那一半连同它的 norm 都不存在（P7 起）。需要额外 norm 的结构（Gemma 的 post-norm、sandwich norm）用层级字段 `"post_mixer_norm": true` / `"post_ffn_norm": true` 表达，默认 `false`。对应的子块不存在时写这两个字段为 `true` 是格式错误。引擎里一层是若干「`x += 上一步的输出`、norm、子块」的步骤，上一步的输出留在同一块缓冲里，直到下一步的 norm 把它加进 `x`；所以两个 mixer 或两个 ffn 可以相邻。

## 4. kind 登记表

| 位置 | kind | 状态 | 首次需要 | 参数 |
| :--- | :--- | :--- | :--- | :--- |
| mixer | `gqa` | **定稿** | P1 Qwen3 | `n_heads`、`n_kv_heads`、`head_dim`、`qk_norm`（bool，每个 head 上做 RMSNorm）、`bias`（bool，QKV 是否带偏置，默认 `false`）、`output_gate`（bool，默认 `false`，P7 Qwen3.5 起：注意力的结果先逐元素乘 `sigmoid(g)` 再过 `attn.o`，`g` 与 q、k、v 同一次投影得到，宽 `n_heads·head_dim`） |
| mixer | `swa` | 登记 | P5 Mellum | `gqa` 的全部参数 + `window`（int > 0）：位置 `t` 只看 `(t − window, t]`，即连同自己共 `window` 个位置。引擎据此只保留最近一段 KV（ADR-016） |
| mixer | `mamba2` | 登记 | P7 Nemotron | 选择性状态空间模型，见 §4.6：`n_heads`、`head_dim`、`d_state`、`n_groups`、`conv_kernel`（int ≥ 2）、`conv_bias`（bool，默认 `false`）、`o_norm_offset`（float，默认 `0.0`，见下）。没有位置编码；循环状态 fp32 |
| mixer | `gated_delta_net` | 登记 | P7 Qwen3.5 | 线性注意力（门控 delta 规则），与 `kda` 同族，见 §4.5：`n_heads`、`n_qk_heads`、`qk_layout`（字符串，默认 `"tiled"`，目前只有这一个值，见下；别的值引擎拒绝加载）、`head_dim`、`conv_kernel`（int ≥ 2）、`o_norm_offset`（float，默认 `0.0`，见下）。没有位置编码；循环状态 fp32 |
| mixer | `kda` | 登记 | P6 Ling | 线性注意力（门控 delta 规则），见 §4.2：`n_heads`、`head_dim`、`conv_kernel`（int ≥ 2）、`decay_floor`（float < 0）、`o_norm_offset`（float，默认 `0.0`，见下）。没有位置编码；循环状态 fp32 |
| mixer | `gated_mla` | 登记 | P6 Ling | 逐头门控的多头潜在注意力，见 §4.3：`n_heads`、`q_rank`、`kv_rank`、`nope_dim`、`v_dim`；旋转部分的宽度是 `rope.rotary_dim` |
| ffn | `dense_swiglu` | **定稿** | P1 | `intermediate`；计算 `down(silu(gate(x)) * up(x))` |
| ffn | `dense` | 登记 | P7 Nemotron | 没有门的两层 FFN：`down(act(up(x)))`。`intermediate`、`activation`（目前只有 `"relu2"`，即 `max(x, 0)²`） |
| ffn | `moe` | 登记 | P5 | `n_experts`、`top_k`、`n_shared`（默认 `0`）、`expert_intermediate`、`router`（见 §4.4）。输出 `Σ p_e · down_e(silu(gate_e(x)) * up_e(x))`，对选中的 `top_k` 个专家求和，再加上 `n_shared` 个共享专家：它们对每个 token 都参与，`p = 1` |
| head | `mtp` | 登记 | P5 Mellum | 多 token 预测头，见 §4.1 |

各 `mixer` 都可以带 §2 的 `rope` 覆盖项。

### 4.1 MTP 头

`heads.mtp = {"layers": [ {layer}, ... ]}`，`layers` 的写法同 §3，长度是 MTP 块数（目前只支持 1）。第 `j` 块在位置 `t` 的输入是第 `t + 1` 个 token 的嵌入 `e` 和主干在位置 `t`、**过了 `output_norm` 之后**的隐藏状态 `h`：

```
x = eh_proj( concat(enorm(e), hnorm(h)) )      # e 在前
x = 一个普通的层(x)                              # §3.2，状态与主干各层分开
logits(t + 2) = lm_head( mtp_norm(x) )          # 与主干共用 lm_head
```

再往后猜一个时，`h` 换成这个块自己的 `mtp_norm(x)`，`e` 是刚猜的 token。引擎只在起草时用它（[c-abi.md](c-abi.md) §4.3.3），并把层里的 `gqa` 当成窗口为 1024 的 `swa`；层里有循环状态的块不用。

### 4.2 `kda`

记 `H = n_heads`，`D = head_dim`。输入 `x` 是一个位置的隐藏状态，`S` 是每个头的状态 `[D, D]`（行是键的维，列是值的维），从 0 开始：

```
q, k, f, g, b, v = split( proj · x )               # H·D, H·D, H·D, H·D, H, H·D
q, k, v = silu( causal_conv(q) ), silu( causal_conv(k) ), silu( causal_conv(v) )
q, k    = q / sqrt(Σq² + 1e-6), k / sqrt(Σk² + 1e-6)              # 每个头各自归一
a       = exp( decay_floor · sigmoid( decay_scale[h] · (f + decay_bias) ) )   # 每个头、每个键维一个
S       = a[:, None] * S                                          # 先衰减
S       = S + sigmoid(b[h]) · k ⊗ (v − kᵀS)                       # 再写入：误差的 delta 规则
o       = D^-0.5 · qᵀS
out     = attn.o · ( rmsnorm(o; o_norm) * sigmoid(g) )
```

`causal_conv` 逐通道：`y[t] = Σ_j conv[c, j] · x[t − (conv_kernel − 1) + j]`，`j = conv_kernel − 1` 是当前位置，开头之前的输入为 0。所以一层的状态是全部 `S` 加上 `q, k, v` 最近 `conv_kernel − 1` 个位置的卷积输入，大小与上下文长度无关。

### 4.3 `gated_mla`

记 `H = n_heads`，`R = rope.rotary_dim`：

```
cq, c, kr, g = split( down · x )                   # q_rank, kv_rank, R, H
qn, qr  = split( q_up · rmsnorm(cq; q_norm) )      # 每个头 nope_dim + R
c       = rmsnorm(c; kv_norm)
kn, v   = k_up[h] · c,  v_up[h] · c                # 每个头 nope_dim、v_dim
score   = (nope_dim + R)^-0.5 · ( qn·kn + rope(qr)·rope(kr) )    # kr 由所有头共用
out     = attn.o · concat_h( sigmoid(g[h]) · Σ_t softmax(score)[t] · v[t] )
```

需要缓存的只有 `c` 和 `rope(kr)`：每个位置 `kv_rank + R` 个值，与头数无关。`k_up` 以转置形式存放（`k_up_t`），因为 `qn·(k_up·c) = (k_upᵀ·qn)·c`：把查询变到潜在空间，就不必展开每个键。一次前向的 token 很多时，先展开反而更省，引擎按运算量选择（ADR-019 ①）；缓存的内容两种情况下相同。

### 4.4 `moe` 的 `router`

`{"score": "softmax" \| "sigmoid", "norm_topk": bool, "scale": float, "bias": bool, "groups": int, "groups_used": int}`，后四项的默认值是 `1.0`、`false`、`1`、`1`。

1. `s = softmax(router·x)`，或逐个专家的 `sigmoid(router·x)`。
2. 挑选用 `r = s + router_bias`（`bias: false` 时就是 `s`）。
3. `groups > 1`：专家按编号平均分成 `groups` 组，每组的分数是组内最大两个 `r` 之和，只留分数最高的 `groups_used` 组。
4. 在留下的专家里取 `r` 最大的 `top_k` 个。
5. `p_e = scale · s_e`，`norm_topk` 时先除以选中的 `s_e` 之和。偏置只影响挑选，不进入 `p`。

### 4.5 `gated_delta_net`

记 `H = n_heads`（值的头数），`Q = n_qk_heads`（查询和键的头数，整除 `H`），`D = head_dim`。值的第 `h` 个头用第 `h mod Q` 个查询头和键头。`S` 与 §4.2 相同，是每个值头一个 `[D, D]` 矩阵：

```
q, k, v, z, b, a = split( proj · x )               # Q·D, Q·D, H·D, H·D, H, H
q, k, v = silu( causal_conv(q) ), silu( causal_conv(k) ), silu( causal_conv(v) )
q, k    = q / sqrt(Σq² + 1e-6), k / sqrt(Σk² + 1e-6)              # 每个头各自归一
f       = exp( decay_scale[h] · softplus(a[h] + decay_bias[h]) )  # 每个值头一个数，decay_scale < 0
S       = f · S                                                   # 先衰减
S       = S + sigmoid(b[h]) · k ⊗ (v − kᵀS)                       # 再写入：误差的 delta 规则
o       = D^-0.5 · qᵀS
out     = attn.o · ( rmsnorm(o; o_norm) * silu(z) )
```

`causal_conv` 同 §4.2。与 `kda` 的差别只有三处：遗忘是每个头一个数而不是每个键维一个；查询和键的头可以少于值的头；输出门是 `silu(z)`。

**头的次序**：Hugging Face 把共用一个键头的几个值头排在一起（值头 `h` 用键头 `h / (H/Q)`），llama.cpp 转换时已改成上面的 `h mod Q`。`v`、`z`、`b`、`a`、`conv` 的 v 部分、`decay_*` 和 `attn.o` 的列都按这个次序。

**输出的归一**：`kda`、`gated_delta_net`、`mamba2` 里的 `rmsnorm(…; o_norm)` 用 `x·(w + o_norm_offset)`，`o_norm_offset` 是这些混合器自己的参数，默认 `0.0`（权重就是 `w`），与顶层 `norm.offset` 无关——Qwen3.5 的层归一是 `1 + w`，输出的归一却是普通权重，转换器把前者的 `1` 折进权重、`norm.offset` 写 0，两者互不牵连。

`qk_layout` 写明这个次序：`"tiled"` 就是上面的 `h mod Q`。引擎只实现了它。检查点若用别的次序（例如 Hugging Face 的分组次序），转换器必须重排，使它成为 `"tiled"`；不重排又不写别的值，结果会悄悄出错，所以以后有第三种次序时要加一个值和一个核，而不是靠约定。转换器总是写这个参数；缺省等于 `"tiled"` 只是为了已有的 `.sdx` 文件。

### 4.6 `mamba2`

记 `H = n_heads`，`D = head_dim`，`W = H·D`，`N = d_state`，`G = n_groups`（整除 `H`）。第 `h` 个头属于第 `g = h / (H/G)` 组，同组的头共用 `B`、`C`。`S` 是每个头的状态 `[D, N]`，从 0 开始：

```
z, x, B, C, dt = split( proj · u )                 # W, W, G·N, G·N, H
x, B, C = silu( causal_conv(x) + conv_bias ), …    # 三者一起卷积，逐通道
dt      = softplus( dt + dt_bias )                 # 每个头一个数
S       = exp( dt · decay_scale[h] ) · S + dt · x ⊗ B[g]          # decay_scale < 0
y       = S · C[g] + skip[h] · x
out     = attn.o · rmsnorm( y * silu(z); o_norm )  # 每组 W/G 个元素各自归一
```

`causal_conv` 同 §4.2。状态是全部 `S` 加上 `x, B, C` 最近 `conv_kernel − 1` 个位置的卷积输入。

## 5. 规范张量名（P1 定稿部分）

张量的逻辑形状一律写成 `[out, in]`（行主序意义下），物理布局由 `.sdx` 张量条目的 `layout` 字段说明。`{i}` 是层号，从 0 开始。

| 张量 | 形状 | 说明 |
| :--- | :--- | :--- |
| `tok_embd` | `[vocab_size, hidden]` | |
| `layers.{i}.attn_norm` | `[hidden]` | 有 mixer 的层 |
| `layers.{i}.attn.qkv` | `[(n_heads + 2·n_kv_heads)·head_dim, hidden]` | 转换期融合，顺序 Q、K、V；`output_gate: true` 时前面再加门的 `n_heads·head_dim` 行，顺序 G、Q、K、V |
| `layers.{i}.attn.qkv_bias` | `[(n_heads + 2·n_kv_heads)·head_dim]` | 仅 `bias: true` |
| `layers.{i}.attn.q_norm` / `k_norm` | `[head_dim]` | 仅 `qk_norm: true` |
| `layers.{i}.attn.o` | `[hidden, n_heads·head_dim]` | |
| `layers.{i}.ffn_norm` | `[hidden]` | 有 ffn 的层 |
| `layers.{i}.ffn.gate_up` | `[2·intermediate, hidden]` | 仅 `dense_swiglu`；转换期融合，前半 gate、后半 up |
| `layers.{i}.ffn.up` | `[intermediate, hidden]` | 仅 `dense` |
| `layers.{i}.ffn.down` | `[hidden, intermediate]` | |
| `output_norm` | `[hidden]` | 仅 `final_norm: true` |
| `lm_head` | `[vocab_size, hidden]` | 仅 `tie_embeddings: false` |
| `layers.{i}.ffn.router` | `[n_experts, hidden]` | 仅 `moe`；必须是 `f32`（2 维张量里只有它和 `attn.conv` 如此） |
| `layers.{i}.ffn.router_bias` | `[n_experts]` | 仅 `router.bias: true` |
| `layers.{i}.ffn.experts.gate_up` | `[(n_experts + n_shared)·2·expert_intermediate, hidden]` | 仅 `moe`；按专家连续存放，每个专家内前半 gate、后半 up：专家 `e` 占行 `[e·2f, (e+1)·2f)`；共享专家排在最后 |
| `layers.{i}.ffn.experts.down` | `[(n_experts + n_shared)·hidden, expert_intermediate]` | 仅 `moe`；专家 `e` 占行 `[e·hidden, (e+1)·hidden)`；共享专家排在最后 |
| `layers.{i}.attn.proj` | `[5·H·D + H, hidden]` | 仅 `kda`；转换期融合，顺序 q、k、f、g、b、v（v 在最后：Q4_K_M 里只有它的类型可能不同） |
| `layers.{i}.attn.conv` | `[3·H·D, conv_kernel]` | 仅 `kda`；q、k、v 各通道的卷积权重，必须是 `f32` |
| `layers.{i}.attn.decay_bias` | `[H·D]` | 仅 `kda` |
| `layers.{i}.attn.decay_scale` | `[H]` | 仅 `kda`；直接就是系数，不是它的对数 |
| `layers.{i}.attn.o_norm` | `[D]` | 仅 `kda` |
| `layers.{i}.attn.o` | `[hidden, H·D]`，`gated_mla` 为 `[hidden, H·v_dim]` | `kda`、`gated_mla` |
| `layers.{i}.attn.down` | `[q_rank + kv_rank + R + H, hidden]` | 仅 `gated_mla`；转换期融合，顺序 cq、c、kr、g |
| `layers.{i}.attn.q_norm` / `kv_norm` | `[q_rank]` / `[kv_rank]` | 仅 `gated_mla` |
| `layers.{i}.attn.q_up` | `[H·(nope_dim + R), q_rank]` | 仅 `gated_mla`；每个头先 nope 部分，再旋转部分 |
| `layers.{i}.attn.k_up_t` | `[H·kv_rank, nope_dim]` | 仅 `gated_mla`；头 `h` 的 `k_upᵀ` 占行 `[h·kv_rank, (h+1)·kv_rank)` |
| `layers.{i}.attn.v_up` | `[H·v_dim, kv_rank]` | 仅 `gated_mla`；头 `h` 占行 `[h·v_dim, (h+1)·v_dim)` |
| `layers.{i}.attn.proj` | `[2·Q·D + 2·H·D + 2·H, hidden]` | `gated_delta_net`；转换期融合，顺序 q、k、v、z、b、a |
| `layers.{i}.attn.conv` | `[(2·Q + H)·D, conv_kernel]` | `gated_delta_net`；q、k、v 各通道的卷积权重，必须是 `f32` |
| `layers.{i}.attn.decay_bias` / `decay_scale` | `[H]` | `gated_delta_net`；`decay_scale` 直接就是 `−exp(A_log)` |
| `layers.{i}.attn.o_norm` / `attn.o` | `[D]` / `[hidden, H·D]` | `gated_delta_net` |
| `layers.{i}.attn.proj` | `[2·W + 2·G·N + H, hidden]` | `mamba2`；顺序 z、x、B、C、dt |
| `layers.{i}.attn.conv` | `[W + 2·G·N, conv_kernel]` | `mamba2`；x、B、C 各通道的卷积权重，必须是 `f32` |
| `layers.{i}.attn.conv_bias` | `[W + 2·G·N]` | `mamba2`，仅 `conv_bias: true` |
| `layers.{i}.attn.decay_scale` / `dt_bias` / `skip` | `[H]` | `mamba2`；`decay_scale` 直接就是 `−exp(A_log)`，`skip` 即 Mamba 的 `D` |
| `layers.{i}.attn.o_norm` / `attn.o` | `[W]` / `[hidden, W]` | `mamba2` |
| `mtp.{j}.enorm` / `hnorm` / `norm` | `[hidden]` | 仅 `heads.mtp`；`norm` 即 §4.1 的 `mtp_norm` |
| `mtp.{j}.eh_proj` | `[hidden, 2·hidden]` | 仅 `heads.mtp` |
| `mtp.{j}.<层内张量>` | 同 `layers.{i}.<层内张量>` | MTP 块自己的层，如 `mtp.0.attn.qkv`、`mtp.0.ffn.router` |

其他 kind 的张量名在 §4 定稿时补进本表。

**行分段**：参与矩阵乘的 2 维张量（`attn.qkv`、`attn.proj`、`attn.down`、`attn.q_up`、`attn.o`、`ffn.gate_up`、`ffn.up`、`ffn.down`、`lm_head`）可以不存成一个张量，而按行顺序切成分段 `<名字>.part0`、`<名字>.part1`…：每段形状 `[r_k, in]`，各段 `in` 相同，`Σ r_k` 等于上表的行数，每段有自己的 dtype。转换器只在融合的各来源量化类型不同、拼不成一个张量时这样存（如 GGUF Q4_K_M：Q、K 为 `q4_k`，V 为 `q6_k`，则 `attn.qkv.part0` 为 Q+K 行、`attn.qkv.part1` 为 V 行）。引擎对每段各做一次矩阵乘，写到输出的对应列。同一个名字不能既有整张量又有分段；`tok_embd`、`ffn.experts.*`、`attn.k_up_t`、`attn.v_up` 不分段（专家内 gate 与 up、普通专家与共享专家的来源类型不同时，转换器报错）。

## 6. 校验规则（引擎加载期）

1. `arch_version == 1`；所有必填字段存在且类型正确。
2. `layers` 展开后长度等于 `n_layers`；每层至少有 `mixer`、`ffn` 之一，写了的 `kind` 在 BlockRegistry 里有实现，且该 Block 的 `validate()` 通过（如 `gqa` 要求 `n_heads % n_kv_heads == 0`）。
   每个 Block 拒绝它不认识的参数名（`UNSUPPORTED`，信息里列出它认识的）：拼错的可选参数不会悄悄变成默认值，较新的转换器写的参数也不会被旧引擎忽略。`mixer` / `ffn` 的参数名就是 §4 登记表里列出的那些，`router` 的是 §4.4 的，另有 `rope`（见 §2）。
3. §5 中该结构需要的每个张量都存在，形状与参数推出的形状一致；多出来的张量报 `WARN` 但不失败。
4. `rope.rotary_dim`（含各层的覆盖项）为偶数，且在按头旋转整个 Q、K 的 mixer（`gqa`、`swa`）里 ≤ `head_dim`。

当前内核的额外限制（不满足时返回 `UNSUPPORTED`，随内核扩展放宽）：`head_dim` 是 32 的倍数且 ≤ 256；`hidden`、`n_heads·head_dim`、`intermediate` 是 4 的倍数；`norm.kind = layernorm`、`rope.scaling` 非空、`post_mixer_norm` / `post_ffn_norm` 尚未实现。`heads.mtp` 的张量目前不参与执行：转换器把它们排在文件最后，引擎只映射到执行计划用到的最后一个张量为止，它们不占内存，也不计入权重与 KV 的预算（MTP 已搁置，加载时报一行 `INFO`）。

## 7. 完整示例：Qwen3-0.6B

```json
{
  "arch_version": 1,
  "vocab_size": 151936,
  "hidden": 1024,
  "n_layers": 28,
  "context_length": 40960,
  "tie_embeddings": true,
  "norm": {"kind": "rmsnorm", "eps": 1e-6, "offset": 0.0},
  "rope": {"kind": "neox", "theta": 1000000.0, "rotary_dim": 128, "scaling": null},
  "layers": {
    "pattern": [
      {"mixer": {"kind": "gqa", "n_heads": 16, "n_kv_heads": 8, "head_dim": 128, "qk_norm": true, "bias": false},
       "ffn":   {"kind": "dense_swiglu", "intermediate": 3072}}
    ],
    "repeat": 28
  },
  "final_norm": true,
  "heads": {"mtp": null},
  "activation_dtype": "bf16"
}
```

对应张量：`layers.{i}.attn.qkv` 为 `[4096, 1024]`（(16+2·8)·128 = 4096），`attn.o` 为 `[1024, 2048]`，`ffn.gate_up` 为 `[6144, 1024]`，`ffn.down` 为 `[1024, 3072]`；没有 `lm_head`。

## 8. 新增 kind 的流程

1. 在 §4 登记（同一次提交），写清参数和张量名（§5）。
2. 转换器 `arch/<family>.rs` 生成描述符和规范张量。
3. 引擎 `engine/src/blocks/<kind>/` 实现 Block（`state_requirements()` / `ops()` / `validate()`），至少有 GPU 实现。
4. Golden 对拍通过后，把状态从「登记」改为「定稿」。
