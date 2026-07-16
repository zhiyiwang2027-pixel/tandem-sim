#!/usr/bin/env python3
"""Small exact N=2 sweep for joint, product, and fixed-upstream SRP."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.stats import t as student_t

from tandem.policies import JointGammaSRPV3
from tandem.simulator import TandemAoISimulatorV3
from tandem.srp_exact import evaluate_joint_gamma_srp_exact
from tandem.srp_matrix import build_action_kernel_cache
from tandem.srp_optimization import (
    optimize_joint_gamma_srp_multistart,
    optimize_product_form_srp_multistart,
    optimize_stage2_srp_fixed_upstream_multistart,
)


MASTER_SEED = 202706
SECOND_SEED_SETTINGS = {
    "base_aligned",
    "base_conflict",
    "long_stage1",
    "slow_stage2",
}
CSV_PATH = Path("/tmp/srp_small_exact_sweep.csv")
SUMMARY_PATH = Path("/tmp/srp_small_exact_sweep_summary.md")
FULL_PATH = Path("/tmp/srp_small_exact_sweep_full.txt")


@dataclass(frozen=True)
class SweepSetting:
    name: str
    N: int
    L: int
    p: tuple[float, ...]
    mu: float
    w: tuple[float, ...]


SETTINGS = (
    SweepSetting("base_aligned", 2, 2, (0.80, 0.45), 0.60, (2.0, 1.0)),
    SweepSetting("base_conflict", 2, 2, (0.45, 0.80), 0.60, (2.0, 1.0)),
    SweepSetting("symmetric_weights", 2, 2, (0.80, 0.45), 0.60, (1.0, 1.0)),
    SweepSetting("strong_weight_skew", 2, 2, (0.80, 0.45), 0.60, (4.0, 1.0)),
    SweepSetting("long_stage1", 2, 4, (0.80, 0.45), 0.60, (2.0, 1.0)),
    SweepSetting("slow_stage2", 2, 2, (0.80, 0.45), 0.30, (2.0, 1.0)),
    SweepSetting("fast_stage2", 2, 2, (0.80, 0.45), 0.90, (2.0, 1.0)),
    SweepSetting(
        "homogeneous_good_channels", 2, 2, (0.80, 0.80), 0.60, (2.0, 1.0)
    ),
    SweepSetting(
        "homogeneous_poor_channels", 2, 2, (0.45, 0.45), 0.60, (2.0, 1.0)
    ),
)


CSV_FIELDS = (
    "setting",
    "N",
    "L",
    "p_json",
    "mu",
    "w_json",
    "joint_objective",
    "product_objective",
    "fixed_alpha_objective",
    "same_marginal_objective",
    "product_minus_joint",
    "fixed_minus_joint",
    "same_minus_joint",
    "same_marginal_penalty_pct",
    "optimized_product_penalty_pct",
    "fixed_alpha_penalty_pct",
    "marginal_retuning_gain_pct",
    "fixed_alpha_vs_product_pct",
    "joint_gamma_json",
    "joint_alpha_json",
    "joint_beta_json",
    "same_source_mass",
    "cross_source_mass",
    "dummy_containing_mass",
    "mutual_information",
    "rank",
    "singular_values_json",
    "max_outer_deviation",
    "refresh_rates_json",
    "delivery_rates_json",
    "service_start_rates_json",
    "overwrite_rates_json",
    "empty_selection_rates_json",
    "joint_robustness_json",
    "product_robustness_json",
    "fixed_robustness_json",
    "second_seed_json",
    "optimizer_warnings_json",
    "runtime_seconds",
)


def same_marginal_product(gamma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return direct row/column marginals and their unmodified outer product."""

    gamma = np.asarray(gamma, dtype=float)
    alpha = gamma.sum(axis=1)
    beta = gamma.sum(axis=0)
    return alpha, beta, np.outer(alpha, beta)


def joint_structure_metrics(gamma: np.ndarray) -> dict[str, object]:
    """Compute descriptive dependence metrics; mutual information is noncausal."""

    gamma = np.asarray(gamma, dtype=float)
    alpha, beta, outer = same_marginal_product(gamma)
    real = gamma[1:, 1:]
    same_source = float(np.trace(real))
    cross_source = float(real.sum() - np.trace(real))
    dummy_containing = float(1.0 - real.sum())
    mutual_information = 0.0
    for row, column in zip(*np.nonzero(gamma > 0.0)):
        mass = float(gamma[row, column])
        mutual_information += mass * np.log(
            mass / float(alpha[row] * beta[column])
        )
    singular_values = np.linalg.svd(gamma, compute_uv=False)
    return {
        "same_source_mass": same_source,
        "cross_source_mass": cross_source,
        "dummy_containing_mass": dummy_containing,
        "mutual_information": float(mutual_information),
        "rank": int(np.linalg.matrix_rank(gamma)),
        "singular_values": singular_values,
        "max_outer_deviation": float(np.max(np.abs(gamma - outer))),
    }


def objective_gaps(
    joint: float,
    product: float,
    fixed: float,
    same: float,
) -> dict[str, float]:
    return {
        "product_minus_joint": float(product - joint),
        "fixed_minus_joint": float(fixed - joint),
        "same_minus_joint": float(same - joint),
        "same_marginal_penalty_pct": 100.0 * (same / joint - 1.0),
        "optimized_product_penalty_pct": 100.0 * (product / joint - 1.0),
        "fixed_alpha_penalty_pct": 100.0 * (fixed / joint - 1.0),
        "marginal_retuning_gain_pct": 100.0 * (same / product - 1.0),
        "fixed_alpha_vs_product_pct": 100.0 * (fixed / product - 1.0),
    }


def optimizer_inequality_warnings(
    joint: float,
    product: float,
    fixed: float,
    same: float,
    *,
    tolerance: float = 1e-7,
) -> tuple[str, ...]:
    warnings = []
    scale = max(1.0, abs(joint), abs(product), abs(fixed), abs(same))
    allowed = tolerance * scale
    if joint > product + allowed:
        warnings.append("numerical search found J_joint > J_product")
    if product > same + allowed:
        warnings.append("numerical search found J_product > J_same_marginal")
    if fixed > same + allowed:
        warnings.append("numerical search found J_fixed_alpha > J_same_marginal")
    return tuple(warnings)


def _category_totals(restarts) -> dict[str, int]:
    totals = {
        "invalid_candidate": 0,
        "mathematical_infinity": 0,
        "numerical_failure": 0,
        "finite_evaluation": 0,
    }
    for outcome in restarts:
        counts = outcome.objective_call_counts
        for category in totals:
            totals[category] += int(getattr(counts, category))
    return totals


def restart_robustness(restarts) -> dict[str, object]:
    feasible = [outcome for outcome in restarts if outcome.feasible]
    if not feasible:
        return {
            "best_restart": None,
            "feasible_endpoints": 0,
            "within_1e-8": 0,
            "within_1e-6": 0,
            "within_1e-4": 0,
            "objective_min": float("inf"),
            "objective_max": float("inf"),
            "objective_range": float("inf"),
            "call_counts": _category_totals(restarts),
        }
    best = min(feasible, key=lambda outcome: outcome.fresh_objective)
    values = np.asarray([outcome.fresh_objective for outcome in feasible])
    return {
        "best_restart": best.label,
        "best_scipy_success": bool(best.success),
        "feasible_endpoints": len(feasible),
        "within_1e-8": int(np.sum(values <= best.fresh_objective + 1e-8)),
        "within_1e-6": int(np.sum(values <= best.fresh_objective + 1e-6)),
        "within_1e-4": int(np.sum(values <= best.fresh_objective + 1e-4)),
        "objective_min": float(values.min()),
        "objective_max": float(values.max()),
        "objective_range": float(values.max() - values.min()),
        "call_counts": _category_totals(restarts),
    }


def exact_branch_event_rates(setting: SweepSetting, gamma: np.ndarray, exact) -> dict[str, np.ndarray]:
    """Accumulate start/overwrite/empty rates from immutable physical branches."""

    cache = build_action_kernel_cache(setting.N, setting.L, setting.p, setting.mu)
    service_start = np.zeros(setting.N)
    overwrite = np.zeros(setting.N)
    empty = np.zeros(setting.N)
    for class_result in exact.recurrent_classes:
        for local_index, state_index in enumerate(class_result.state_indices):
            state_weight = (
                class_result.absorption_probability
                * class_result.stationary_distribution[local_index]
            )
            state = cache.state_space.states[state_index]
            if state_weight == 0.0:
                continue
            for action_weight, action in zip(
                np.asarray(gamma).ravel(), cache.action_branches
            ):
                if action_weight == 0.0:
                    continue
                for branch in action.branches_by_state[state_index]:
                    mass = state_weight * action_weight * branch.probability
                    if branch.service_start_source is not None:
                        service_start[branch.service_start_source] += mass
                    if branch.empty_selection_source is not None:
                        empty[branch.empty_selection_source] += mass
                    refreshed = branch.refresh_source
                    if (
                        refreshed is not None
                        and state.V_mask & (1 << refreshed)
                        and branch.removed_source != refreshed
                    ):
                        overwrite[refreshed] += mass
    return {
        "refresh": np.asarray(exact.refresh_rates, dtype=float),
        "delivery": np.asarray(exact.delivery_rates, dtype=float),
        "service_start": service_start,
        "overwrite": overwrite,
        "empty_selection": empty,
    }


def _derived_seeds(index: int, *, second: bool = False) -> tuple[int, int, int]:
    offset = MASTER_SEED + 100 * index + (50_000 if second else 0)
    return offset + 1, offset + 2, offset + 3


def optimize_setting(setting: SweepSetting, index: int) -> dict[str, object]:
    started = time.perf_counter()
    joint_seed, product_seed, fixed_seed = _derived_seeds(index)
    arguments = (setting.N, setting.L, setting.p, setting.mu, setting.w)
    joint_primary = optimize_joint_gamma_srp_multistart(
        *arguments, restart_count=16, seed=joint_seed, maxiter=250, ftol=1e-10
    )
    joint_second = None
    product_seed_2 = fixed_seed_2 = None
    if setting.name in SECOND_SEED_SETTINGS:
        joint_seed_2, product_seed_2, fixed_seed_2 = _derived_seeds(index, second=True)
        joint_second = optimize_joint_gamma_srp_multistart(
            *arguments,
            restart_count=16,
            seed=joint_seed_2,
            maxiter=250,
            ftol=1e-10,
        )
    joint = min(
        (candidate for candidate in (joint_primary, joint_second) if candidate is not None),
        key=lambda candidate: candidate.objective,
    )
    alpha_aug, beta_aug, gamma_same = same_marginal_product(joint.gamma)
    same = evaluate_joint_gamma_srp_exact(*arguments, gamma_same)
    product_primary = optimize_product_form_srp_multistart(
        *arguments,
        restart_count=20,
        seed=product_seed,
        maxiter=250,
        ftol=1e-10,
        additional_initializations=(("joint same marginals", alpha_aug, beta_aug),),
    )
    product_second = None
    if product_seed_2 is not None:
        product_second = optimize_product_form_srp_multistart(
            *arguments,
            restart_count=20,
            seed=product_seed_2,
            maxiter=250,
            ftol=1e-10,
            additional_initializations=(("joint same marginals", alpha_aug, beta_aug),),
        )
    product = min(
        (
            candidate
            for candidate in (product_primary, product_second)
            if candidate is not None
        ),
        key=lambda candidate: candidate.objective,
    )
    literal_alpha = joint.gamma.sum(axis=1)[1:]
    fixed_primary = optimize_stage2_srp_fixed_upstream_multistart(
        *arguments,
        literal_alpha,
        restart_count=16,
        seed=fixed_seed,
        maxiter=250,
        ftol=1e-10,
        additional_beta_initializations=(
            ("joint beta marginal", beta_aug),
            ("optimized product beta", product.beta_augmented),
        ),
    )
    fixed_second = None
    if fixed_seed_2 is not None:
        fixed_second = optimize_stage2_srp_fixed_upstream_multistart(
            *arguments,
            literal_alpha,
            restart_count=16,
            seed=fixed_seed_2,
            maxiter=250,
            ftol=1e-10,
            additional_beta_initializations=(
                ("joint beta marginal", beta_aug),
                ("optimized product beta", product.beta_augmented),
            ),
        )
    fixed = min(
        (candidate for candidate in (fixed_primary, fixed_second) if candidate is not None),
        key=lambda candidate: candidate.objective,
    )
    if not np.array_equal(fixed.alpha, literal_alpha):
        raise RuntimeError(f"{setting.name}: fixed optimizer altered literal alpha")
    exact_joint = evaluate_joint_gamma_srp_exact(*arguments, joint.gamma)
    exact_product = evaluate_joint_gamma_srp_exact(*arguments, product.gamma)
    exact_fixed = evaluate_joint_gamma_srp_exact(*arguments, fixed.gamma)
    gaps = objective_gaps(
        exact_joint.objective,
        exact_product.objective,
        exact_fixed.objective,
        same.objective,
    )
    warnings = optimizer_inequality_warnings(
        exact_joint.objective,
        exact_product.objective,
        exact_fixed.objective,
        same.objective,
    )
    structure = joint_structure_metrics(joint.gamma)
    rates = exact_branch_event_rates(setting, joint.gamma, exact_joint)
    second_seed = None
    if joint_second is not None:
        second_seed = {
            "primary_joint_objective": joint_primary.objective,
            "second_joint_objective": joint_second.objective,
            "primary_product_objective": product_primary.objective,
            "second_product_objective": product_second.objective,
            "primary_fixed_objective": fixed_primary.objective,
            "second_fixed_objective": fixed_second.objective,
            "joint_difference": joint_second.objective - joint_primary.objective,
            "product_difference": product_second.objective - product_primary.objective,
            "fixed_difference": fixed_second.objective - fixed_primary.objective,
            "joint_same_within_1e-7": abs(joint_second.objective - joint_primary.objective) <= 1e-7,
            "product_same_within_1e-7": abs(product_second.objective - product_primary.objective) <= 1e-7,
            "fixed_same_within_1e-7": abs(fixed_second.objective - fixed_primary.objective) <= 1e-7,
            "selected_joint_seed": joint.seed,
            "selected_product_seed": product.seed,
            "selected_fixed_seed": fixed.seed,
        }
    joint_restarts = joint_primary.restarts + (
        joint_second.restarts if joint_second is not None else ()
    )
    product_restarts = product_primary.restarts + (
        product_second.restarts if product_second is not None else ()
    )
    fixed_restarts = fixed_primary.restarts + (
        fixed_second.restarts if fixed_second is not None else ()
    )
    return {
        "setting": setting,
        "joint": joint,
        "product": product,
        "fixed": fixed,
        "same": same,
        "exact_joint": exact_joint,
        "exact_product": exact_product,
        "exact_fixed": exact_fixed,
        "alpha_aug": alpha_aug,
        "beta_aug": beta_aug,
        "gamma_same": gamma_same,
        "structure": structure,
        "rates": rates,
        "gaps": gaps,
        "warnings": warnings,
        "joint_robustness": restart_robustness(joint_restarts),
        "product_robustness": restart_robustness(product_restarts),
        "fixed_robustness": restart_robustness(fixed_restarts),
        "second_seed": second_seed,
        "runtime_seconds": time.perf_counter() - started,
    }


def result_to_csv_row(result: dict[str, object]) -> dict[str, object]:
    setting = result["setting"]
    joint = result["joint"]
    product = result["product"]
    fixed = result["fixed"]
    same = result["same"]
    structure = result["structure"]
    rates = result["rates"]
    gaps = result["gaps"]
    row = {
        "setting": setting.name,
        "N": setting.N,
        "L": setting.L,
        "p_json": json.dumps(setting.p),
        "mu": setting.mu,
        "w_json": json.dumps(setting.w),
        "joint_objective": joint.objective,
        "product_objective": product.objective,
        "fixed_alpha_objective": fixed.objective,
        "same_marginal_objective": same.objective,
        "joint_gamma_json": json.dumps(joint.gamma.tolist()),
        "joint_alpha_json": json.dumps(result["alpha_aug"].tolist()),
        "joint_beta_json": json.dumps(result["beta_aug"].tolist()),
        "same_source_mass": structure["same_source_mass"],
        "cross_source_mass": structure["cross_source_mass"],
        "dummy_containing_mass": structure["dummy_containing_mass"],
        "mutual_information": structure["mutual_information"],
        "rank": structure["rank"],
        "singular_values_json": json.dumps(structure["singular_values"].tolist()),
        "max_outer_deviation": structure["max_outer_deviation"],
        "refresh_rates_json": json.dumps(rates["refresh"].tolist()),
        "delivery_rates_json": json.dumps(rates["delivery"].tolist()),
        "service_start_rates_json": json.dumps(rates["service_start"].tolist()),
        "overwrite_rates_json": json.dumps(rates["overwrite"].tolist()),
        "empty_selection_rates_json": json.dumps(rates["empty_selection"].tolist()),
        "joint_robustness_json": json.dumps(result["joint_robustness"]),
        "product_robustness_json": json.dumps(result["product_robustness"]),
        "fixed_robustness_json": json.dumps(result["fixed_robustness"]),
        "second_seed_json": json.dumps(result["second_seed"]),
        "optimizer_warnings_json": json.dumps(result["warnings"]),
        "runtime_seconds": result["runtime_seconds"],
    }
    row.update(gaps)
    if set(row) != set(CSV_FIELDS):
        missing = set(CSV_FIELDS) - set(row)
        extra = set(row) - set(CSV_FIELDS)
        raise RuntimeError(f"CSV schema mismatch missing={missing} extra={extra}")
    return {field: row[field] for field in CSV_FIELDS}


def select_simulation_settings(results: Sequence[dict[str, object]]) -> tuple[str, ...]:
    by_name = {result["setting"].name: result for result in results}
    ranked_largest = sorted(
        results,
        key=lambda item: item["gaps"]["optimized_product_penalty_pct"],
        reverse=True,
    )
    nonnegative = sorted(
        (
            result
            for result in results
            if result["gaps"]["optimized_product_penalty_pct"] >= -1e-9
        ),
        key=lambda item: item["gaps"]["optimized_product_penalty_pct"],
    )
    selected = ["base_aligned"]
    for candidates in (ranked_largest, nonnegative):
        for candidate in candidates:
            name = candidate["setting"].name
            if name not in selected:
                selected.append(name)
                break
    if len(selected) != 3 or any(name not in by_name for name in selected):
        raise RuntimeError("could not select three distinct simulation settings")
    return tuple(selected)


def _simulate_law(setting: SweepSetting, gamma: np.ndarray, seeds, K, warmup):
    values = []
    for seed in seeds:
        result = TandemAoISimulatorV3(
            setting.N, setting.L, setting.p, setting.mu, setting.w, seed=seed
        ).run(JointGammaSRPV3(gamma), K=K, warmup=warmup)
        values.append(float(result["weighted_dest_aoi"]))
    return np.asarray(values)


def simulation_summary(values: np.ndarray, exact: float) -> dict[str, object]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(values.size))
    critical = float(student_t.ppf(0.975, values.size - 1))
    interval = (mean - critical * se, mean + critical * se)
    return {
        "values": values,
        "mean": mean,
        "standard_error": se,
        "confidence_interval": interval,
        "exact": float(exact),
        "z_score": (mean - exact) / se,
    }


def paired_summary(left: np.ndarray, right: np.ndarray, exact: float) -> dict[str, object]:
    differences = np.asarray(left) - np.asarray(right)
    summary = simulation_summary(differences, exact)
    summary["differences"] = differences
    return summary


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(type(value).__name__)


def _format_summary_markdown(results: Sequence[dict[str, object]]) -> str:
    ordered = sorted(
        results,
        key=lambda item: item["gaps"]["optimized_product_penalty_pct"],
        reverse=True,
    )
    lines = [
        "# Small exact SRP sweep",
        "",
        "Numerical multistart results; none are claimed globally optimal.",
        "",
        "| Setting | Joint | Product | Fixed alpha | Same marginals | Product penalty % | MI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in ordered:
        lines.append(
            f"| {result['setting'].name} | {result['joint'].objective:.9f} | "
            f"{result['product'].objective:.9f} | {result['fixed'].objective:.9f} | "
            f"{result['same'].objective:.9f} | "
            f"{result['gaps']['optimized_product_penalty_pct']:.6f} | "
            f"{result['structure']['mutual_information']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Mutual information uses natural logarithms and is only a dependence metric, not causal evidence.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_outputs(results: Sequence[dict[str, object]], full_lines: Sequence[str]) -> None:
    rows = [result_to_csv_row(result) for result in results]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    SUMMARY_PATH.write_text(_format_summary_markdown(results), encoding="utf-8")
    FULL_PATH.write_text("\n".join(full_lines) + "\n", encoding="utf-8")


def main() -> None:
    total_started = time.perf_counter()
    lines: list[str] = []

    def emit(message=""):
        message = str(message)
        lines.append(message)
        print(message, flush=True)

    emit("INFOCOM 2027 small exact SRP structural sweep")
    emit("All optimizer labels denote best feasible laws found by deterministic multistart searches.")
    results = []
    for index, setting in enumerate(SETTINGS):
        emit(f"\n[{index + 1}/{len(SETTINGS)}] {setting.name} starting")
        result = optimize_setting(setting, index)
        results.append(result)
        structure = result["structure"]
        emit("best joint SRP found gamma =")
        emit(np.array2string(result["joint"].gamma, precision=16))
        emit(f"alpha = {np.array2string(result['alpha_aug'], precision=16)}")
        emit(f"beta = {np.array2string(result['beta_aug'], precision=16)}")
        emit(
            "objectives: "
            f"joint={result['joint'].objective:.12f} "
            f"product={result['product'].objective:.12f} "
            f"fixed={result['fixed'].objective:.12f} "
            f"same={result['same'].objective:.12f}"
        )
        emit(f"gaps = {json.dumps(result['gaps'], sort_keys=True)}")
        emit(
            "structure: "
            f"same={structure['same_source_mass']:.12g} "
            f"cross={structure['cross_source_mass']:.12g} "
            f"dummy={structure['dummy_containing_mass']:.12g} "
            f"MI={structure['mutual_information']:.12g} "
            f"rank={structure['rank']} "
            f"singular={np.array2string(structure['singular_values'], precision=8)} "
            f"max_outer_deviation={structure['max_outer_deviation']:.12g}"
        )
        emit(
            "joint exact rates = "
            + json.dumps(result["rates"], default=_jsonable, sort_keys=True)
        )
        emit(f"joint robustness = {json.dumps(result['joint_robustness'], sort_keys=True)}")
        emit(f"product robustness = {json.dumps(result['product_robustness'], sort_keys=True)}")
        emit(f"fixed robustness = {json.dumps(result['fixed_robustness'], sort_keys=True)}")
        emit(f"second seed = {json.dumps(result['second_seed'], sort_keys=True)}")
        emit(f"optimizer warnings = {result['warnings']}")
        emit(f"setting runtime seconds = {result['runtime_seconds']:.3f}")

    selected = select_simulation_settings(results)
    emit(f"\nSimulation-selected settings = {selected}")
    by_name = {result["setting"].name: result for result in results}
    for selection_index, name in enumerate(selected):
        result = by_name[name]
        setting = result["setting"]
        seeds = tuple(
            MASTER_SEED + 900_000 + 100 * selection_index + offset
            for offset in range(5)
        )
        K, warmup = 150_000, 15_000
        laws = {
            "joint": (result["joint"].gamma, result["joint"].objective),
            "product": (result["product"].gamma, result["product"].objective),
            "fixed": (result["fixed"].gamma, result["fixed"].objective),
        }
        simulated = {}
        emit(f"\nSimulation {name}: seeds={seeds} K={K} warmup={warmup}")
        for label, (gamma, exact) in laws.items():
            values = _simulate_law(setting, gamma, seeds, K, warmup)
            simulated[label] = values
            summary = simulation_summary(values, exact)
            emit(
                f"{label}: values={np.array2string(values, precision=10)} "
                f"mean={summary['mean']:.12f} SE={summary['standard_error']:.12f} "
                f"95%CI={summary['confidence_interval']} exact={exact:.12f} "
                f"z={summary['z_score']:.9f}"
            )
        for label, left, right, exact_difference in (
            (
                "product-minus-joint",
                simulated["product"],
                simulated["joint"],
                result["product"].objective - result["joint"].objective,
            ),
            (
                "fixed-minus-joint",
                simulated["fixed"],
                simulated["joint"],
                result["fixed"].objective - result["joint"].objective,
            ),
        ):
            summary = paired_summary(left, right, exact_difference)
            emit(
                f"paired physical-parameter/seed {label}: "
                f"differences={np.array2string(summary['differences'], precision=10)} "
                f"mean={summary['mean']:.12f} SE={summary['standard_error']:.12f} "
                f"95%CI={summary['confidence_interval']} exact={exact_difference:.12f} "
                f"z={summary['z_score']:.9f}"
            )

    emit(f"\nTotal runtime seconds = {time.perf_counter() - total_started:.3f}")
    write_outputs(results, lines)
    emit(f"CSV = {CSV_PATH}")
    emit(f"Markdown = {SUMMARY_PATH}")
    emit(f"Full text = {FULL_PATH}")
    FULL_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
