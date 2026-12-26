---
title: "Sydrix_RT 标志"
slug: "brand"
source: "local"
status: "accepted"
updated: "2026-12-26"
tags: [brand, logo, svg]
summary: "两套标志：LU Step（当前使用）和 Fusion（备选）；每个文件的用途、颜色与尺寸规格、使用规则。"
---

# Sydrix_RT 标志

**当前使用 [`lu-step/`](lu-step/)**（2026-12-26 选定）。[`fusion/`](fusion/) 是备选，规格相同，可以直接替换。

| 套 | 图形含义 | 标准配色 |
| :--- | :--- | :--- |
| [LU Step](lu-step/overview.png) | 矩阵的 LU 分解：下三角连同对角线是主色，上三角是青色，分界是阶梯 | 纯青 |
| [Fusion](fusion/overview.png) | 上下两个三角像括号，中间点亮矩阵的对角线 | 青色渐变 |

## 文件

两套的文件名相同；`*-gradient` 只有 LU Step 有。SVG 是原件，PNG 由它导出，背景透明（`overview.png` 除外）。

| 文件 | 用途 |
| :--- | :--- |
| `logo-light`、`logo-dark` | 主标志，分别用在浅色底和深色底 |
| `logo-light-gradient`、`logo-dark-gradient` | 主标志的渐变版 |
| `logo-mono-ink`、`logo-mono-white` | 单色：印刷，或彩色底 |
| `icon-light`、`icon-dark` | 单独的图标，48 px 以上 |
| `icon-small-light`、`icon-small-dark` | 48 px 及以下（favicon）：缝隙加宽，在 16、32、48 px 时每条边都落在整像素上 |
| `app-icon` | 1024 px 的 App 图标，自带深色圆角底 |
| `overview.png` | 全套总览 |

## 规格

- **颜色**：主色深灰 `#3A3F47`，深色底上用白色 `#FFFFFF`；青色 `#14BEDF`；渐变从左到右 `#7DF3E1` → `#22CFE6` → `#0A93D6`；深色底 `#101318`。
- **图标**：3 × 3 网格，边长 100 时缝隙为 6，小尺寸版为 12.5。
- **排版**：字分两行，图标与两行字等高（大写字高 42，行距 61，图标 103，图标与字相距 26）。
- **字标**：自绘的轮廓，不是现成字体，没有字体授权问题，也不能当文字编辑。

## 使用规则

- 不加描边、阴影、圆角，不拉伸，不单独改某一块的颜色。
- 四周至少留出图标的一格（边长的约三分之一）。
- 换用另一套时，改本文第一行和根目录 `README.md` 顶部的图片路径。
- 对外发布或商用前，先做一次商标图形检索（还没有做过）。
