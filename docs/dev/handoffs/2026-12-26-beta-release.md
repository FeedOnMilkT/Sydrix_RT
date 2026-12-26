---
title: "交接 2026-12-26：第一个 beta 版"
slug: "2026-12-26-beta-release"
source: "local"
status: "accepted"
updated: "2026-12-26"
tags: [handoff, release, beta, cleanup, open-source]
summary: "0.1.0-beta.1 的整理：删掉了什么、公开与内部的界线、怎样得到不含内部文件的历史、验证快照和剩下的事。"
---

# 交接 2026-12-26：第一个 beta 版

分支 `chore/beta-release`。**写作时没有合并、推送、打标签，也没有改写历史。**

## 1. 删掉的

把权重写进图里的神经引擎路径（`--baked-in`、`int4`、Core AI 后端），约 5800 行。只剩权重在运行时传入的一条路。C ABI 升到 7。

## 2. 公开与内部

- **内部**：`docs/kb/`、`docs/dev/development-plan.md`、`docs/dev/*-okr.md`、`docs/dev/handoffs/`、`scripts/sync_kb.py`。它们的规则在 `docs/kb/AGENTS.md`。
- 公开文件不链接内部文件，只写 `ADR-NNN` 编号。
- 评测、校准和对拍用的文本以前从旧提交里读，改写历史后会断，所以现在是仓库里的冻结副本（`tools/eval/corpus/`、`tests/golden/texts/`）。有几份换成了公开文档，因此新旧的质量数字不能直接比；本地 `.scratch/golden` 的旧数据自带 token，仍然能用。重新导出需要 HF 权重。
- 只写进 `.gitignore` 不够，旧提交里仍有这些文件。办法是 `git fast-export`，去掉内部路径，再 `git fast-import`：作者、日期、说明都保留，哈希全部改变，只改过内部文件的提交消失。

## 3. 验证快照（M2 Pro 16 GB，macOS 27）

| 检查 | 结果 |
| :--- | :--- |
| `scripts/dev test`、`scripts/dev lint` | 通过；Python 有 1 项跳过（没装 Qwen3-0.6B）；命令流记录不变 |
| 与整理前的 `main` 逐字比较回答 | 两个已装模型各 2 个提示词，贪心解码，全部相同 |
| `scripts/dev guard` | 两个模型都没有变慢（最多 +0.6%） |
| 预编译包 | 换目录、带空格的路径、符号链接都能用；服务里换模型、流式、工具调用、报错都正常 |
| 只用 GPU 对 GPU + ANE | Qwen3.5-4B 整段对话慢 16.2%，Mellum Thinking 慢 14.1%；聊天没有差别 |

没有验证：没装的模型（Ling、Nemotron、Mellum Instruct、Qwen3）、别的芯片、macOS 14–26、重新校准。

## 4. 剩下的事

1. Mellum 只用 GPU 时，评测里 10 次有 4 次在第二段对话因内存不够被拒绝（可用约 2.0 GiB，保底 2 GiB）；GPU + ANE 时 10 次都没有。原因没有查。
2. Qwen3.5-4B 开思考时，简单问题也可能想满 6000 token。整理前后输出一样，不是这次引起的。
3. 两个模型的分工还在旧的 `products.json` 里，也没有按新的 GPU 参数重新校准。
4. 预编译包没有经过 Apple 公证。
