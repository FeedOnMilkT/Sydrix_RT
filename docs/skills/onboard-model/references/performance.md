# 让一个模型跑得快

只看整段对话（`scripts/dev eval`），不看峰值。单项数字用来找原因，不是目标。

## 1. 先算天花板

没有天花板，就不知道 50 tok/s 是好是坏。用本机的 roofline（`$SYDRIX_HOME/calib/<芯片>/roofline.json`，由 `scripts/dev roofline` 测出）：

- **解码**：每个 token 读的字节 ÷ GPU 读带宽。稠密模型要读几乎全部权重；MoE 只算选中的专家。
- **预填充**：每个 token 的乘加次数 × 2 ÷ 算力。GPU 单独算一次，GPU + ANE 再算一次。

M2 Pro 上：GPU 读 192.9 GB/s、矩阵 5.62 TFLOPS；ANE 8.73 TFLOPS，但那是权重固化在图里的数字，**权重作为输入时只有约 5 TFLOPS**（引擎走的是后一种，见 ADR-015），算 GPU + ANE 的天花板要用 5。实测达到天花板的 85% 以上时，再调内核收益很小。

## 2. 看时间花在哪

```bash
scripts/dev profile-ops ~/.sydrix/models/<id>/<quant>.sdx --depth 256 --tokens 64 --reps 2
scripts/dev profile-ops ~/.sydrix/models/<id>/<quant>.sdx --prefill 512 --tokens 0 --reps 2
```

| 看到 | 说明 | 做法 |
| :--- | :--- | :--- |
| `k_gemv_*` 的 GB/s 离读带宽很远 | 这种数据类型的派发形状没为这块 GPU 调过 | `scripts/dev tune-gpu <.sdx>`，把结果填进 `chip_profile.cpp` |
| 只有窄矩阵（不超过 1024 列）上的 `k_gemv_*` 慢 | 一行的活太少，每个 simdgroup 要多算几行 | 同一条命令会单独量窄矩阵，结果是 `narrow_rows_per_sg` |
| `k_gemm_*` 占预填充 90% 以上 | 正常，这是算力瓶颈 | `scripts/dev ane-calibrate <id>` |
| 新写的内核占比超过一成 | 值得优化 | 减少读内存的次数，合并派发 |
| 归一化、门这类小算子合计超过一成 | 派发次数太多 | 融合到相邻的算子里 |
| 各项之和明显小于每步的时间 | 时间在派发之外：同步、采样、等待 | `scripts/dev eval` 的损失排序 |

### GPU 和 ANE 谁在等谁

`ane-calibrate` 会自己试出交出几个矩阵、每个矩阵交出多少行（GPU 同时算其余的行，ADR-015 ⑧），不用手工设。想知道还剩多少空间，看 `scripts/dev eval` 报告里「预填充」的利用率，或者把 `.scratch/eval/<时间>-<名字>/` 里的 Perfetto 文件拖进 <https://ui.perfetto.dev>：

| 看到 | 说明 |
| :--- | :--- |
| GPU 有两成以上的时间在等 ANE（`wait_ane`） | 交出去的太多，或者图是旧的：重新校准 |
| GPU 几乎一直忙，ANE 空着 | 已经到头。再快要靠 GPU 的内核 |
| 两边都有空隙 | 交接次数太多，或者有一段既不是矩阵也不能重叠的活，找出是哪个内核 |

## 3. 改一处，量一处

- 每次只改一个因素。先记下基线，前后交替着测（`scripts/dev eval --ab <git-ref>`），热状态会让先后测的结果差几个百分点。
- 差异小于 1% 就当没有差异。
- 测的时候不要编译，也不要开别的 GPU 程序。
- 没有变快的改动撤掉，但把结论记下来，免得别人再试一遍。
- 改了 GPU 内核之后要重新 `ane-calibrate`：最快的分工取决于 GPU 有多快。

## 4. 不能换来速度的东西

精度标准、1 GiB 的内存安全余量、不用 fp16 权重。快了但工具调用开始出错，就是没有变快。
