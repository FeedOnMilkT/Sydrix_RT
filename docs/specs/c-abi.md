---
title: "Sydrix C ABI"
slug: "c-abi"
source: "local"
status: "draft"
updated: "2026-12-07"
tags: [spec, c-abi, ffi]
summary: "C++ 引擎与 Rust 前端之间唯一的跨语言边界：设计规则、当前（P0）函数清单与 P1 计划扩展。"
---

# Sydrix C ABI

> 头文件：`engine/include/sydrix/sydrix.h`（以头文件为准）。Rust 侧：`crates/sydrix-sys`（原始声明）+ `crates/sydrix`（安全封装）。
> 状态：P1 结束前不稳定；任何改动都要在同一次提交里更新本文件，并在需要时提升 `SDX_ABI_VERSION`。

## 1. 规则

1. 只用 C 类型；句柄不透明（`sdx_runtime*` 等），由对应的 `*_destroy` 释放。
2. 所有传入传出的结构体都以 `uint32_t struct_size` 开头；配置结构体要用 `*_init()` 初始化。
3. 返回 `sdx_status`；失败时 `sdx_last_error()` 给出本线程最近一次的错误信息。绝不跨边界抛异常。
4. 计算单元用位掩码 `SDX_UNIT_CPU | SDX_UNIT_GPU | SDX_UNIT_ANE` 表示；资源档位用 `sdx_profile` 表示，在创建 runtime 时确定。
5. Rust 侧的结构体布局由 `sydrix-sys` 的单元测试守护（`size_of` 断言）。P1 改用 bindgen 生成。

## 2. P0 函数

| 函数 | 作用 |
| :--- | :--- |
| `sdx_abi_version` / `sdx_version_string` | 版本 |
| `sdx_runtime_config_init` / `sdx_runtime_create` / `sdx_runtime_destroy` | 创建和销毁 runtime（选择档位、允许的计算单元、metallib 路径） |
| `sdx_runtime_device_info` | GPU 名称、统一内存、GPU 推荐工作集、P/E 核数、ANE 核数、可用单元 |
| `sdx_runtime_selftest` | GPU 冒烟内核 `k_add_f32` |
| `sdx_file_inspect` | 校验 `.sdx` 前导 |
| `sdx_last_error` | 线程局部错误信息 |

## 3. P1 计划扩展

`sdx_model_load` / `sdx_model_info` / `sdx_session_create` / `sdx_session_prefill` / `sdx_session_decode`（含 token mask）/ `sdx_session_truncate` / `sdx_runtime_set_pacing` / `sdx_runtime_stats`，草案见 development-plan.md §3.2。
