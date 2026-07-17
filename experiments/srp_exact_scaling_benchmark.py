#!/usr/bin/env python3
"""Warm-cache timing benchmark for the exact SRP evaluator."""

from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import tandem.srp_exact as exact_module
from tandem.srp_exact import evaluate_joint_gamma_srp_exact
from tandem.srp_matrix import (
    build_action_kernel_cache,
    clear_srp_matrix_caches,
    mix_gamma_event_kernels,
)


OUTPUT = Path("/tmp/srp_exact_scaling_benchmark.csv")


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    N: int
    L: int


CASES = (
    BenchmarkCase("n3_l2", 3, 2),
    BenchmarkCase("n3_l3", 3, 3),
    BenchmarkCase("n3_l4", 3, 4),
    BenchmarkCase("n4_l2", 4, 2),
    BenchmarkCase("n4_l3", 4, 3),
)


CSV_FIELDS = (
    "name", "N", "L", "structural_state_count",
    "reachable_recurrent_state_count", "kernel_cache_construction_seconds",
    "median_warm_mix_seconds", "median_warm_postmix_seconds",
    "median_warm_exact_evaluation_seconds", "process_peak_rss_mb",
    "dense_solve_count", "dense_solve_conditions_json",
    "maximum_dense_solve_condition_number", "objective", "maximum_residual",
)


def structural_state_count(N: int, L: int) -> int:
    return (1 + N * (L - 1)) * (2**N) * (N + 1)


def full_support_product_gamma(N: int) -> np.ndarray:
    alpha = np.full(N + 1, 1.0 / (N + 1))
    denominator = (N + 1) * (N + 2) / 2.0
    beta = np.arange(N + 1, 0, -1, dtype=float) / denominator
    return np.outer(alpha, beta)


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform != "darwin":
        value *= 1024.0
    return value / (1024.0**2)


def _dense_solve_conditions(result) -> list[dict[str, float | str]]:
    items: list[dict[str, float | str]] = []
    for class_index, recurrent in enumerate(result.recurrent_classes):
        items.extend(
            [
                {"label": f"class{class_index}:stationary", "condition": recurrent.stationary_condition_number},
                {"label": f"class{class_index}:service_age", "condition": recurrent.service_age_condition_number},
            ]
        )
        for source in recurrent.source_diagnostics:
            items.append({"label": f"class{class_index}:source{source.source}:voq", "condition": source.voq_age_condition_number})
            items.append({"label": f"class{class_index}:source{source.source}:stopped_first", "condition": source.stopped_condition_number})
            items.append({"label": f"class{class_index}:source{source.source}:stopped_second", "condition": source.stopped_condition_number})
    return items


def run_benchmark_case(case: BenchmarkCase, *, repeats: int = 3) -> dict[str, object]:
    p = np.linspace(0.85, 0.35, case.N)
    w = np.linspace(case.N + 1.0, 1.0, case.N)
    gamma = full_support_product_gamma(case.N)
    clear_srp_matrix_caches()
    start = time.perf_counter()
    cache = build_action_kernel_cache(case.N, case.L, p, 0.50)
    cache_seconds = time.perf_counter() - start

    # One warmup ensures both branch and numerical-library paths are hot.
    evaluate_joint_gamma_srp_exact(case.N, case.L, p, 0.50, w, gamma)
    mix_times, postmix_times, totals = [], [], []
    last = None
    for _ in range(repeats):
        start = time.perf_counter()
        mixed = mix_gamma_event_kernels(cache, gamma)
        mix_seconds = time.perf_counter() - start
        original = exact_module.mix_gamma_event_kernels
        exact_module.mix_gamma_event_kernels = lambda supplied_cache, supplied_gamma: mixed
        try:
            start = time.perf_counter()
            last = evaluate_joint_gamma_srp_exact(case.N, case.L, p, 0.50, w, gamma)
            post_seconds = time.perf_counter() - start
        finally:
            exact_module.mix_gamma_event_kernels = original
        mix_times.append(mix_seconds)
        postmix_times.append(post_seconds)
        totals.append(mix_seconds + post_seconds)
    assert last is not None
    conditions = _dense_solve_conditions(last)
    recurrent_count = sum(len(item.state_indices) for item in last.recurrent_classes)
    return {
        "name": case.name,
        "N": case.N,
        "L": case.L,
        "structural_state_count": len(cache.state_space),
        "reachable_recurrent_state_count": recurrent_count,
        "kernel_cache_construction_seconds": cache_seconds,
        "median_warm_mix_seconds": float(np.median(mix_times)),
        "median_warm_postmix_seconds": float(np.median(postmix_times)),
        "median_warm_exact_evaluation_seconds": float(np.median(totals)),
        "process_peak_rss_mb": _peak_rss_mb(),
        "dense_solve_count": len(conditions),
        "dense_solve_conditions_json": json.dumps(conditions),
        "maximum_dense_solve_condition_number": max(float(item["condition"]) for item in conditions),
        "objective": last.objective,
        "maximum_residual": last.max_residual,
    }


def run_benchmark(*, output: Path = OUTPUT, repeats: int = 3, cases=CASES):
    rows = []
    for case in cases:
        print(f"benchmark {case.name}", flush=True)
        row = run_benchmark_case(case, repeats=repeats)
        rows.append(row)
        print(json.dumps({key: row[key] for key in CSV_FIELDS if key != "dense_solve_conditions_json"}), flush=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    run_benchmark(output=args.output, repeats=args.repeats)


if __name__ == "__main__":
    main()
