"""Compact CPU scaling benchmark for sparse power-iteration PPR (2k -> 200k nodes).

Directly addresses supervisor feedback on query-time PPR latency vs. offline Global PageRank
and motivates Forward Push / two-stage ANN + local subgraph PPR at enterprise scale.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from learnai.config import RESULTS_DIR  # noqa: E402
from learnai.kg import power_iteration_ppr  # noqa: E402


def _synthetic_transition_T(
    n_nodes: int, avg_degree: int = 10, seed: int = 439
) -> sparse.csr_matrix:
    rng = np.random.default_rng(seed)
    n_edges = n_nodes * avg_degree
    rows = rng.integers(0, n_nodes, size=n_edges, dtype=np.int32)
    cols = rng.integers(0, n_nodes, size=n_edges, dtype=np.int32)
    vals = np.ones(n_edges, dtype=np.float64)
    adj = sparse.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
    row_sums = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(row_sums > 0, 1.0 / np.maximum(row_sums, 1e-12), 0.0)
    return (sparse.diags(inv_deg) @ adj).T.tocsr()


def main() -> int:
    """Measure sparse PPR power-iteration latency across graph sizes."""
    sizes = [2_000, 10_000, 50_000, 100_000, 200_000]
    avg_degree = 10
    alpha = 0.15
    n_trials = 5

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "scaling_benchmark.csv"
    records: list[dict[str, object]] = []

    print("=== Sparse PPR Power-Iteration Scaling Benchmark (CPU) ===")
    for n in sizes:
        p_T = _synthetic_transition_T(n, avg_degree=avg_degree)
        s = np.zeros(n, dtype=np.float64)
        s[0] = 0.5
        s[1] = 0.5
        # Warmup
        power_iteration_ppr(p_T, s, alpha=alpha, tol=1e-6, max_iter=50)
        times_ms: list[float] = []
        for _ in range(n_trials):
            t0 = time.perf_counter()
            power_iteration_ppr(p_T, s, alpha=alpha, tol=1e-6, max_iter=50)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        median_ms = float(np.median(times_ms))
        p95_ms = float(np.percentile(times_ms, 95))
        records.append(
            {
                "n_nodes": n,
                "n_edges": int(p_T.nnz),
                "alpha": alpha,
                "median_ms": round(median_ms, 2),
                "p95_ms": round(p95_ms, 2),
            }
        )
        print(
            f"  N={n:>7,} | E={p_T.nnz:>9,} | median={median_ms:>7.2f} ms | p95={p95_ms:>7.2f} ms"
        )

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["n_nodes", "n_edges", "alpha", "median_ms", "p95_ms"]
        )
        writer.writeheader()
        writer.writerows(records)
    print(f"\n[OK] Saved scaling curve -> {out_csv.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
