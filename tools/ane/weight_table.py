"""Weights as lookup tables: every GROUP rows share one table of 2^bits values.

More accurate than linear quantization at the same width, because the values go where the weights
are and not where the largest one of a row puts them. The Neural Engine runs both equally fast,
down to 16 rows per table; with fewer it gets slower.
"""

from __future__ import annotations

import numpy as np

GROUP = 16
ROUNDS = 60


def _starting_table(v: np.ndarray, size: int) -> np.ndarray:
    """Spacing after density^(1/3), the best one for a smooth distribution. `v` is sorted."""
    quantiles = v[np.linspace(0, v.size - 1, 4096).astype(int)]
    edges = np.unique(np.concatenate([quantiles, np.linspace(v[0], v[-1], 4096)]))
    counts = np.diff(np.searchsorted(v, edges, side="right"))
    weight = np.concatenate([[0.0], np.cumsum(np.cbrt(counts) * np.diff(edges) ** (2 / 3))])
    return np.interp((np.arange(size) + 0.5) / size * weight[-1], weight, edges)


def fit_table(values: np.ndarray, size: int) -> np.ndarray:
    """`size` ascending values with a small squared error over `values` (1-D k-means)."""
    v = np.sort(values, axis=None).astype(np.float64)
    if v[0] == v[-1]:
        return np.full(size, v[0])
    total = np.concatenate([[0.0], np.cumsum(v)])
    squares = np.concatenate([[0.0], np.cumsum(v * v)])
    table = _starting_table(v, size)
    for i in range(ROUNDS):
        ends = np.concatenate([[0], np.searchsorted(v, (table[1:] + table[:-1]) / 2), [v.size]])
        n = np.diff(ends)
        s = np.diff(total[ends])
        table = np.where(n > 0, s / np.maximum(n, 1), table)
        if i % 2 == 0 and i < ROUNDS * 3 // 4:
            error = np.diff(squares[ends]) - s * s / np.maximum(n, 1)
            table = _move_entries(table, n, s, error)
    return np.sort(table)


def _move_entries(table: np.ndarray, n: np.ndarray, s: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Merges the neighbours that cost least and splits the entries with the largest error.

    Plain k-means only shifts entries to their neighbours' and stops far from the optimum.
    """
    pair = n[:-1] + n[1:]
    merge_cost = n[:-1] * n[1:] / np.maximum(pair, 1) * np.diff(table) ** 2
    used: set[int] = set()
    merged = []
    for j in np.argsort(merge_cost)[: table.size // 4]:
        if j not in used and j + 1 not in used:
            used |= {j, j + 1}
            merged.append(j)
    split = [j for j in np.argsort(-error) if j not in used]
    out = table.copy()
    for a, b in zip(merged, split, strict=False):
        if merge_cost[a] >= 0.75 * error[b]:  # a split removes three quarters of the error
            break
        if pair[a] > 0:
            out[a + 1] = (s[a] + s[a + 1]) / pair[a]
        spread = np.sqrt(error[b] / n[b])
        out[a], out[b] = table[b] - spread, table[b] + spread
    return np.sort(out)


def tabulate(w: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """(f16 tables [groups, 2^bits], uint8 indices like w) of a matrix [rows, cols]."""
    tables, indices = [], []
    for start in range(0, len(w), GROUP):
        rows = w[start : start + GROUP]
        table = np.sort(fit_table(rows, 1 << bits).astype(np.float16))
        middles = (table[1:].astype(np.float32) + table[:-1].astype(np.float32)) / 2
        tables.append(table)
        indices.append(np.searchsorted(middles, rows).astype(np.uint8))
    return np.stack(tables), np.concatenate(indices)
