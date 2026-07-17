#!/usr/bin/env python3
"""Runtime-gated larger exact SRP study.

The optimization outputs in this module are deterministic multistart search
results.  They are never described as globally optimal.  All policies retain
the exact intended-action, empty-selection, and tandem dynamics implemented by
the shared matrix evaluator.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.stats import t as student_t

from experiments.srp_small_exact_sweep import (
    SweepSetting,
    exact_branch_event_rates,
    same_marginal_product,
)
from tandem.policies import JointGammaSRPV3
from tandem.simulator import TandemAoISimulatorV3
from tandem.srp_exact import evaluate_joint_gamma_srp_exact
from tandem.srp_iso_composition import optimize_iso1_plus_stage2_srp
from tandem.srp_optimization import (
    optimize_joint_gamma_srp_multistart,
    optimize_product_form_srp_multistart,
)


MASTER_SEED = 202711
SECOND_SEED_SETTINGS = {
    "n3_aligned",
    "n3_conflict",
    "n3_slow_stage2",
    "n3_very_slow_stage2",
}
PARTS_DIR = Path("/tmp/srp_larger_exact_study_parts")
CSV_PATH = Path("/tmp/srp_larger_exact_study.csv")
SUMMARY_PATH = Path("/tmp/srp_larger_exact_study_summary.md")
FULL_PATH = Path("/tmp/srp_larger_exact_study_full.txt")
BENCHMARK_PATH = Path("/tmp/srp_exact_scaling_benchmark.csv")

BEST_JOINT_LABEL = "Best Joint SRP Found"
BEST_PRODUCT_LABEL = "Best Product-Form Tandem SRP Found"
ISO1PLUS2_LABEL = "Optimal Iso1 + Fixed-Upstream-Optimal Stage2 SRP"
DISPLAY_LABELS = {
    "joint": BEST_JOINT_LABEL,
    "product": BEST_PRODUCT_LABEL,
    "iso1plus2": ISO1PLUS2_LABEL,
}


@dataclass(frozen=True)
class LargerSetting:
    name: str
    N: int
    L: int
    p: tuple[float, ...]
    mu: float
    w: tuple[float, ...]

    def as_sweep_setting(self) -> SweepSetting:
        return SweepSetting(self.name, self.N, self.L, self.p, self.mu, self.w)


N3_SETTINGS = (
    LargerSetting("n3_aligned", 3, 2, (0.85, 0.55, 0.30), 0.60, (4.0, 2.0, 1.0)),
    LargerSetting("n3_conflict", 3, 2, (0.30, 0.55, 0.85), 0.60, (4.0, 2.0, 1.0)),
    LargerSetting("n3_slow_stage2", 3, 2, (0.85, 0.55, 0.30), 0.25, (4.0, 2.0, 1.0)),
    LargerSetting("n3_very_slow_stage2", 3, 2, (0.85, 0.55, 0.30), 0.15, (4.0, 2.0, 1.0)),
    LargerSetting("n3_long_stage1", 3, 4, (0.85, 0.55, 0.30), 0.60, (4.0, 2.0, 1.0)),
    LargerSetting("n3_strong_weight_skew", 3, 2, (0.85, 0.55, 0.30), 0.60, (8.0, 2.0, 1.0)),
)


CSV_FIELDS = (
    "setting", "N", "L", "p_json", "mu", "w_json", "structural_state_count",
    "recurrent_state_count", "joint_objective", "product_objective",
    "iso1plus2_objective", "same_marginal_objective", "product_minus_joint",
    "iso_minus_product", "iso_minus_joint", "same_minus_joint",
    "correlation_penalty_pct", "isolated_upstream_penalty_pct",
    "total_iso_gap_pct", "same_marginal_penalty_pct", "joint_gamma_json",
    "product_gamma_json", "iso1plus2_gamma_json", "same_marginal_gamma_json",
    "joint_alpha_json", "joint_beta_json", "product_alpha_json",
    "product_beta_json", "iso1_alpha_json", "iso1_beta_json",
    "lambda_iso1_json", "joint_structure_json", "joint_conditional_es_json",
    "joint_profile_json", "product_profile_json", "iso1plus2_profile_json",
    "joint_weighted_contributions_json", "product_weighted_contributions_json",
    "iso1plus2_weighted_contributions_json", "marginal_distances_json",
    "joint_robustness_json", "product_robustness_json", "iso1_robustness_json",
    "second_seed_json", "optimizer_warnings_json", "runtime_seconds",
)


@dataclass(frozen=True)
class RuntimeGateDecision:
    passed: bool
    median_warm_seconds: float
    estimated_12_restart_minutes: float
    assumed_calls_per_restart: int
    reasons: tuple[str, ...]


def structural_state_count(N: int, L: int) -> int:
    return (1 + N * (L - 1)) * (2**N) * (N + 1)


def decide_n4_runtime_gate(
    median_warm_seconds: float,
    *,
    calls_per_restart: int = 500,
) -> RuntimeGateDecision:
    """Apply the declared gate using an explicit, conservative call estimate."""

    estimated = median_warm_seconds * 12 * calls_per_restart / 60.0
    reasons = []
    if median_warm_seconds > 5.0:
        reasons.append("warm-cache N=4,L=2 evaluation exceeds five seconds")
    if estimated > 45.0:
        reasons.append("estimated 12-restart joint search exceeds 45 minutes")
    return RuntimeGateDecision(
        passed=not reasons,
        median_warm_seconds=float(median_warm_seconds),
        estimated_12_restart_minutes=float(estimated),
        assumed_calls_per_restart=int(calls_per_restart),
        reasons=tuple(reasons),
    )


def load_runtime_gate(path: Path = BENCHMARK_PATH) -> RuntimeGateDecision:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = next(item for item in rows if item["name"] == "n4_l2")
    return decide_n4_runtime_gate(float(row["median_warm_exact_evaluation_seconds"]))


def conditional_action_matrix(gamma: np.ndarray) -> np.ndarray:
    """Return Pr{I_ES=s | I_BS=r} for real BS rows and all ES actions."""

    law = np.asarray(gamma, dtype=float)
    result = np.zeros((law.shape[0] - 1, law.shape[1]))
    for source, row in enumerate(law[1:]):
        total = float(row.sum())
        if total > 0.0:
            result[source] = row / total
    return result


def joint_structure_metrics(gamma: np.ndarray) -> dict[str, object]:
    law = np.asarray(gamma, dtype=float)
    alpha, beta, same = same_marginal_product(law)
    real = law[1:, 1:]
    diagonal = float(np.trace(real))
    real_real = float(real.sum())
    off_diagonal = real_real - diagonal
    dummy = 1.0 - real_real
    mutual_information = 0.0
    for row, column in zip(*np.nonzero(law > 0.0)):
        mass = float(law[row, column])
        mutual_information += mass * math.log(mass / float(alpha[row] * beta[column]))
    singular_values = np.linalg.svd(law, compute_uv=False)
    directional = {
        f"bs{row}_es{column}": float(law[row, column])
        for row in range(1, law.shape[0])
        for column in range(1, law.shape[1])
        if row != column
    }
    return {
        "real_diagonal_mass": diagonal,
        "real_off_diagonal_mass": off_diagonal,
        "real_real_mass": real_real,
        "dummy_containing_mass": dummy,
        "mass_partition_residual": abs(diagonal + off_diagonal + dummy - 1.0),
        "same_source_avoidance_ratio": (
            1.0 - diagonal / real_real if real_real > 0.0 else float("nan")
        ),
        "mutual_information": float(mutual_information),
        "singular_values": singular_values.tolist(),
        "numerical_rank": int(np.linalg.matrix_rank(law)),
        "max_same_marginal_deviation": float(np.max(np.abs(law - same))),
        "directional_real_off_diagonal": directional,
    }


def objective_gaps(joint: float, product: float, iso: float, same: float) -> dict[str, float]:
    return {
        "product_minus_joint": product - joint,
        "iso_minus_product": iso - product,
        "iso_minus_joint": iso - joint,
        "same_minus_joint": same - joint,
        "correlation_penalty_pct": 100.0 * (product / joint - 1.0),
        "isolated_upstream_penalty_pct": 100.0 * (iso / product - 1.0),
        "total_iso_gap_pct": 100.0 * (iso / joint - 1.0),
        "same_marginal_penalty_pct": 100.0 * (same / joint - 1.0),
    }


def _call_totals(restarts) -> dict[str, int]:
    keys = ("invalid_candidate", "mathematical_infinity", "numerical_failure", "finite_evaluation")
    return {
        key: sum(int(getattr(item.objective_call_counts, key)) for item in restarts)
        for key in keys
    }


def restart_robustness(restarts) -> dict[str, object]:
    feasible = [item for item in restarts if item.feasible]
    values = np.asarray([item.fresh_objective for item in feasible], dtype=float)
    if not feasible:
        return {
            "total_restarts": len(restarts), "feasible_finite_endpoints": 0,
            "scipy_success_endpoints": sum(bool(item.success) for item in restarts),
            "within_1e-8": 0, "within_1e-6": 0, "within_1e-4": 0,
            "best": float("inf"), "worst": float("inf"), "range": float("inf"),
            "call_counts": _call_totals(restarts), "best_label": None,
        }
    best = min(feasible, key=lambda item: item.fresh_objective)
    return {
        "total_restarts": len(restarts),
        "feasible_finite_endpoints": len(feasible),
        "scipy_success_endpoints": sum(bool(item.success) for item in restarts),
        "within_1e-8": int(np.sum(values <= best.fresh_objective + 1e-8)),
        "within_1e-6": int(np.sum(values <= best.fresh_objective + 1e-6)),
        "within_1e-4": int(np.sum(values <= best.fresh_objective + 1e-4)),
        "best": float(values.min()), "worst": float(values.max()),
        "range": float(values.max() - values.min()),
        "call_counts": _call_totals(restarts), "best_label": best.label,
        "best_scipy_success": bool(best.success),
        "best_reevaluation_residual": float(best.reevaluation_residual),
    }


def _profile(setting: LargerSetting, gamma: np.ndarray, exact) -> dict[str, object]:
    rates = exact_branch_event_rates(setting.as_sweep_setting(), gamma, exact)
    return {
        "source_aoi": np.asarray(exact.source_aoi).tolist(),
        "refresh": rates["refresh"].tolist(),
        "delivery": rates["delivery"].tolist(),
        "service_start": rates["service_start"].tolist(),
        "overwrite": rates["overwrite"].tolist(),
        "empty_selection": rates["empty_selection"].tolist(),
        "max_residual": float(exact.max_residual),
    }


def _warnings(joint: float, product: float, iso: float, same: float) -> list[str]:
    scale = max(1.0, abs(joint), abs(product), abs(iso), abs(same))
    tolerance = 1e-7 * scale
    warnings = []
    if joint > product + tolerance:
        warnings.append("J_joint > J_product: joint multistart warning")
    if product > iso + tolerance:
        warnings.append("J_product > J_iso1plus2: product multistart warning")
    if product > same + tolerance:
        warnings.append("J_product > J_same_marginal: product multistart warning")
    return warnings


def _pick_best(candidates):
    return min(candidates, key=lambda item: item.objective)


def optimize_study_setting(
    setting: LargerSetting,
    index: int,
    *,
    joint_restarts: int = 24,
    product_restarts: int = 24,
    fixed_restarts: int = 20,
    maxiter: int = 250,
) -> dict[str, object]:
    """Run one deterministic N=3 campaign and return a JSON-ready record."""

    started = time.perf_counter()
    args = (setting.N, setting.L, setting.p, setting.mu, setting.w)
    base = MASTER_SEED + 1000 * index
    second = setting.name in SECOND_SEED_SETTINGS

    joint_runs = [
        optimize_joint_gamma_srp_multistart(
            *args, restart_count=joint_restarts, seed=base + 1,
            maxiter=maxiter, ftol=1e-10,
        )
    ]
    if second:
        joint_runs.append(
            optimize_joint_gamma_srp_multistart(
                *args, restart_count=joint_restarts, seed=base + 101,
                maxiter=maxiter, ftol=1e-10,
            )
        )
    joint = _pick_best(joint_runs)
    alpha_joint, beta_joint, gamma_same = same_marginal_product(joint.gamma)
    same_exact = evaluate_joint_gamma_srp_exact(*args, gamma_same)

    product_initializations = (("joint same marginals", alpha_joint, beta_joint),)
    product_runs = [
        optimize_product_form_srp_multistart(
            *args, restart_count=product_restarts, seed=base + 2,
            maxiter=maxiter, ftol=1e-10,
            additional_initializations=product_initializations,
        )
    ]
    if second:
        product_runs.append(
            optimize_product_form_srp_multistart(
                *args, restart_count=product_restarts, seed=base + 102,
                maxiter=maxiter, ftol=1e-10,
                additional_initializations=product_initializations,
            )
        )
    product = _pick_best(product_runs)

    beta_starts = (
        ("optimized product beta", product.beta_augmented),
        ("joint beta marginal", beta_joint),
        ("same-marginal beta", beta_joint),
    )
    iso_runs = [
        optimize_iso1_plus_stage2_srp(
            *args, restart_count=fixed_restarts, seed=base + 3,
            maxiter=maxiter, ftol=1e-10,
            additional_beta_initializations=beta_starts,
        )
    ]
    if second:
        iso_runs.append(
            optimize_iso1_plus_stage2_srp(
                *args, restart_count=fixed_restarts, seed=base + 103,
                maxiter=maxiter, ftol=1e-10,
                additional_beta_initializations=beta_starts,
            )
        )
    iso = min(iso_runs, key=lambda item: item.exact_tandem_objective)

    exact_joint = evaluate_joint_gamma_srp_exact(*args, joint.gamma)
    exact_product = evaluate_joint_gamma_srp_exact(*args, product.gamma)
    exact_iso = evaluate_joint_gamma_srp_exact(*args, iso.gamma_iso1plus2)
    objectives = (
        exact_joint.objective, exact_product.objective,
        exact_iso.objective, same_exact.objective,
    )
    gaps = objective_gaps(*objectives)
    joint_profile = _profile(setting, joint.gamma, exact_joint)
    product_profile = _profile(setting, product.gamma, exact_product)
    iso_profile = _profile(setting, iso.gamma_iso1plus2, exact_iso)
    joint_restarts_all = tuple(item for run in joint_runs for item in run.restarts)
    product_restarts_all = tuple(item for run in product_runs for item in run.restarts)
    iso_restarts_all = tuple(item for run in iso_runs for item in run.stage2.restarts)
    second_seed = None
    if second:
        second_seed = {
            "joint_primary": joint_runs[0].objective,
            "joint_second": joint_runs[1].objective,
            "joint_gap": joint_runs[1].objective - joint_runs[0].objective,
            "product_primary": product_runs[0].objective,
            "product_second": product_runs[1].objective,
            "product_gap": product_runs[1].objective - product_runs[0].objective,
            "iso_primary": iso_runs[0].exact_tandem_objective,
            "iso_second": iso_runs[1].exact_tandem_objective,
            "iso_gap": iso_runs[1].exact_tandem_objective - iso_runs[0].exact_tandem_objective,
        }
    recurrent_states = sum(len(item.state_indices) for item in exact_joint.recurrent_classes)
    product_alpha = np.asarray(product.alpha_augmented)
    product_beta = np.asarray(product.beta_augmented)
    iso_alpha = np.asarray(iso.alpha_iso1_augmented)
    iso_beta = np.asarray(iso.beta_iso2_augmented)
    distances = {
        "joint_alpha_to_product_alpha_l1": float(np.abs(alpha_joint - product_alpha).sum()),
        "product_alpha_to_iso1_alpha_l1": float(np.abs(product_alpha - iso_alpha).sum()),
        "joint_beta_to_product_beta_l1": float(np.abs(beta_joint - product_beta).sum()),
        "product_beta_to_iso1plus2_beta_l1": float(np.abs(product_beta - iso_beta).sum()),
    }
    record = {
        "setting": setting.name, "N": setting.N, "L": setting.L,
        "p_json": json.dumps(setting.p), "mu": setting.mu,
        "w_json": json.dumps(setting.w),
        "structural_state_count": structural_state_count(setting.N, setting.L),
        "recurrent_state_count": recurrent_states,
        "joint_objective": objectives[0], "product_objective": objectives[1],
        "iso1plus2_objective": objectives[2], "same_marginal_objective": objectives[3],
        "joint_gamma_json": json.dumps(np.asarray(joint.gamma).tolist()),
        "product_gamma_json": json.dumps(np.asarray(product.gamma).tolist()),
        "iso1plus2_gamma_json": json.dumps(np.asarray(iso.gamma_iso1plus2).tolist()),
        "same_marginal_gamma_json": json.dumps(gamma_same.tolist()),
        "joint_alpha_json": json.dumps(alpha_joint.tolist()),
        "joint_beta_json": json.dumps(beta_joint.tolist()),
        "product_alpha_json": json.dumps(product_alpha.tolist()),
        "product_beta_json": json.dumps(product_beta.tolist()),
        "iso1_alpha_json": json.dumps(iso_alpha.tolist()),
        "iso1_beta_json": json.dumps(iso_beta.tolist()),
        "lambda_iso1_json": json.dumps(np.asarray(iso.lambda_q_iso1).tolist()),
        "joint_structure_json": json.dumps(joint_structure_metrics(joint.gamma)),
        "joint_conditional_es_json": json.dumps(conditional_action_matrix(joint.gamma).tolist()),
        "joint_profile_json": json.dumps(joint_profile),
        "product_profile_json": json.dumps(product_profile),
        "iso1plus2_profile_json": json.dumps(iso_profile),
        "joint_weighted_contributions_json": json.dumps(
            (np.asarray(setting.w) * np.asarray(exact_joint.source_aoi) / setting.N).tolist()
        ),
        "product_weighted_contributions_json": json.dumps(
            (np.asarray(setting.w) * np.asarray(exact_product.source_aoi) / setting.N).tolist()
        ),
        "iso1plus2_weighted_contributions_json": json.dumps(
            (np.asarray(setting.w) * np.asarray(exact_iso.source_aoi) / setting.N).tolist()
        ),
        "marginal_distances_json": json.dumps(distances),
        "joint_robustness_json": json.dumps(restart_robustness(joint_restarts_all)),
        "product_robustness_json": json.dumps(restart_robustness(product_restarts_all)),
        "iso1_robustness_json": json.dumps(restart_robustness(iso_restarts_all)),
        "second_seed_json": json.dumps(second_seed),
        "optimizer_warnings_json": json.dumps(_warnings(*objectives)),
        "runtime_seconds": time.perf_counter() - started,
    }
    record.update(gaps)
    if set(record) != set(CSV_FIELDS):
        raise RuntimeError(
            f"CSV schema mismatch missing={set(CSV_FIELDS)-set(record)} "
            f"extra={set(record)-set(CSV_FIELDS)}"
        )
    return record


def _setting_from_record(record: dict[str, str]) -> LargerSetting:
    return LargerSetting(
        record["setting"], int(record["N"]), int(record["L"]),
        tuple(json.loads(record["p_json"])), float(record["mu"]),
        tuple(json.loads(record["w_json"])),
    )


def _simulate(setting: LargerSetting, gamma: np.ndarray, seeds: Iterable[int], K: int, warmup: int):
    results = []
    for seed in seeds:
        result = TandemAoISimulatorV3(
            setting.N, setting.L, setting.p, setting.mu, setting.w, seed=int(seed)
        ).run(JointGammaSRPV3(gamma), K=K, warmup=warmup)
        results.append(
            {
                "seed": int(seed),
                "weighted_aoi": float(result["weighted_dest_aoi"]),
                "source_aoi": np.asarray(result["per_source_dest_aoi"]).tolist(),
                "refresh": np.asarray(result["VOQ_arrival_rate"]).tolist(),
                "delivery": np.asarray(result["stage2_delivery_rate"]).tolist(),
                "service_start": np.asarray(result["stage2_start_rate"]).tolist(),
                "overwrite": np.asarray(result["overwrite_rate"]).tolist(),
                "empty_selection": (
                    np.asarray(result["empty_voq_es_waste_count_by_source"], dtype=float)
                    / (K - warmup)
                ).tolist(),
            }
        )
    return results


def _sample_summary(values: Sequence[float], exact: float) -> dict[str, object]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    se = float(array.std(ddof=1) / np.sqrt(array.size))
    critical = float(student_t.ppf(0.975, array.size - 1))
    return {
        "values": array.tolist(), "mean": mean, "standard_error": se,
        "confidence_interval": [mean - critical * se, mean + critical * se],
        "exact": float(exact), "z_score": float((mean - exact) / se),
    }


def select_simulation_settings(records: Sequence[dict[str, str]]) -> tuple[str, ...]:
    largest = sorted(records, key=lambda row: float(row["total_iso_gap_pct"]), reverse=True)
    smallest = sorted(
        (row for row in records if float(row["total_iso_gap_pct"]) >= -1e-9),
        key=lambda row: float(row["total_iso_gap_pct"]),
    )
    selected = ["n3_aligned"]
    for collection in (largest, smallest):
        for row in collection:
            if row["setting"] not in selected:
                selected.append(row["setting"])
                break
    return tuple(selected)


def run_simulations(records: Sequence[dict[str, str]], *, K: int = 300_000, warmup: int = 30_000):
    by_name = {row["setting"]: row for row in records}
    output = {}
    for selection_index, name in enumerate(select_simulation_settings(records)):
        row = by_name[name]
        setting = _setting_from_record(row)
        seeds = [MASTER_SEED + 900_000 + 100 * selection_index + value for value in range(8)]
        laws = {
            "joint": (json.loads(row["joint_gamma_json"]), float(row["joint_objective"])),
            "product": (json.loads(row["product_gamma_json"]), float(row["product_objective"])),
            "iso1plus2": (json.loads(row["iso1plus2_gamma_json"]), float(row["iso1plus2_objective"])),
        }
        simulations = {
            label: _simulate(setting, np.asarray(gamma), seeds, K, warmup)
            for label, (gamma, _) in laws.items()
        }
        summaries = {
            label: _sample_summary(
                [item["weighted_aoi"] for item in simulations[label]], exact
            )
            for label, (_, exact) in laws.items()
        }
        paired = {}
        for label, left, right in (
            ("product_minus_joint", "product", "joint"),
            ("iso1plus2_minus_joint", "iso1plus2", "joint"),
            ("iso1plus2_minus_product", "iso1plus2", "product"),
        ):
            differences = [
                a["weighted_aoi"] - b["weighted_aoi"]
                for a, b in zip(simulations[left], simulations[right])
            ]
            exact_difference = laws[left][1] - laws[right][1]
            paired[label] = _sample_summary(differences, exact_difference)
        output[name] = {
            "seeds": seeds, "K": K, "warmup": warmup,
            "runs": simulations, "summaries": summaries, "paired": paired,
        }
    return output


def _long_stage1_validation_lines(
    simulations: dict[str, object] | None,
) -> list[str]:
    heading = ["", "## Long-Stage-1 validation note", ""]
    if not simulations or "n3_long_stage1" not in simulations:
        return heading + [
            "Stored long-Stage-1 simulation statistics were not supplied to this "
            "report-only assembly, so no paired-discrepancy conclusion is emitted."
        ]

    validation = simulations["n3_long_stage1"]
    summaries = validation["summaries"]
    individual_inside = all(
        summary["confidence_interval"][0]
        <= summary["exact"]
        <= summary["confidence_interval"][1]
        for summary in summaries.values()
    )
    paired = validation["paired"]["iso1plus2_minus_joint"]
    exact_difference = float(paired["exact"])
    paired_mean = float(paired["mean"])
    paired_interval = tuple(float(value) for value in paired["confidence_interval"])
    paired_inconsistent = not (
        paired_interval[0] <= exact_difference <= paired_interval[1]
    )

    individual_statement = (
        "Every individual-law exact objective lies inside its own simulation "
        "confidence interval."
        if individual_inside
        else
        "At least one individual-law exact objective lies outside its own "
        "simulation confidence interval."
    )
    paired_statement = (
        "The same-seed Iso1+2-minus-joint difference remains inconsistent with "
        "the exact difference under the reported paired interval"
        if paired_inconsistent
        else
        "The same-seed Iso1+2-minus-joint difference is consistent with the "
        "exact difference under the reported paired interval"
    )
    return heading + [
        individual_statement,
        (
            f"{paired_statement}: exact difference {exact_difference:.12g}, "
            f"paired mean {paired_mean:.12g}, reported paired 95% confidence "
            f"interval [{paired_interval[0]:.12g}, {paired_interval[1]:.12g}]."
        ),
        "The simulations were not designed as a valid common-random-number coupling.",
        (
            "The paired discrepancy is an unresolved secondary simulation "
            "diagnostic. It is not currently an individual-law exact-evaluator failure."
        ),
    ]


def _markdown(
    records: Sequence[dict[str, str]],
    gate: RuntimeGateDecision,
    simulations: dict[str, object] | None = None,
) -> str:
    rows = sorted(records, key=lambda row: float(row["total_iso_gap_pct"]), reverse=True)
    lines = [
        "# Larger exact SRP study", "",
        "All objectives are best feasible values found by deterministic multistart; no global-optimality claim is made.",
        "",
        (
            f"| Setting | {BEST_JOINT_LABEL} | {BEST_PRODUCT_LABEL} | "
            f"{ISO1PLUS2_LABEL} | Same marg. | Corr. % | Iso upstream % | Total Iso % |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['setting']} | {float(row['joint_objective']):.9f} | "
            f"{float(row['product_objective']):.9f} | {float(row['iso1plus2_objective']):.9f} | "
            f"{float(row['same_marginal_objective']):.9f} | "
            f"{float(row['correlation_penalty_pct']):.5f} | "
            f"{float(row['isolated_upstream_penalty_pct']):.5f} | "
            f"{float(row['total_iso_gap_pct']):.5f} |"
        )
    lines.extend([
        "",
        "## N=4 scaling feasibility assessment",
        "",
        (
            "This branch performs the exact N=3 study and a report-only N=4 "
            "scaling feasibility assessment. No N=4 optimization was executed "
            "on this branch."
        ),
    ])
    if gate.estimated_12_restart_minutes > 45.0:
        lines.append(
            "N=4 exact optimization was skipped because the estimated serial "
            "runtime for twelve joint restarts "
            f"({gate.estimated_12_restart_minutes:.2f} minutes) exceeded the "
            "45-minute threshold."
        )
    else:
        lines.append(
            "N=4 exact optimization was skipped because this branch is report-only; "
            "the estimated serial runtime for twelve joint restarts did not exceed "
            "the 45-minute threshold."
        )
    lines.append(
        f"Warm evaluation: {gate.median_warm_seconds:.6f}s; feasibility-estimate "
        f"runtime: {gate.estimated_12_restart_minutes:.2f} minutes."
    )
    lines.extend(_long_stage1_validation_lines(simulations))
    return "\n".join(lines) + "\n"


def write_outputs(records: Sequence[dict[str, object]], simulations: dict[str, object], gate: RuntimeGateDecision):
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    SUMMARY_PATH.write_text(_markdown(records, gate, simulations), encoding="utf-8")
    FULL_PATH.write_text(
        json.dumps(
            {
                "display_labels": DISPLAY_LABELS,
                "runtime_gate": gate.__dict__,
                "records": records,
                "simulations": simulations,
            },
            indent=2, sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )


def run_one(name: str, *, maxiter: int = 250) -> Path:
    setting = next(item for item in N3_SETTINGS if item.name == name)
    index = N3_SETTINGS.index(setting)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    record = optimize_study_setting(setting, index, maxiter=maxiter)
    path = PARTS_DIR / f"{name}.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "setting": name,
        BEST_JOINT_LABEL: record["joint_objective"],
        BEST_PRODUCT_LABEL: record["product_objective"],
        ISO1PLUS2_LABEL: record["iso1plus2_objective"],
        "same": record["same_marginal_objective"], "runtime": record["runtime_seconds"],
        "warnings": json.loads(record["optimizer_warnings_json"]),
    }, sort_keys=True), flush=True)
    return path


def assemble(*, simulate: bool = True, K: int = 300_000, warmup: int = 30_000):
    records = [
        json.loads((PARTS_DIR / f"{setting.name}.json").read_text(encoding="utf-8"))
        for setting in N3_SETTINGS
    ]
    gate = load_runtime_gate()
    simulations = run_simulations(records, K=K, warmup=warmup) if simulate else {}
    write_outputs(records, simulations, gate)
    print(_markdown(records, gate, simulations), flush=True)
    print(json.dumps(simulations, indent=2, sort_keys=True), flush=True)
    print(f"CSV={CSV_PATH}\nSUMMARY={SUMMARY_PATH}\nFULL={FULL_PATH}", flush=True)
    return records, simulations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting", choices=[item.name for item in N3_SETTINGS])
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--no-simulation", action="store_true")
    parser.add_argument("--K", type=int, default=300_000)
    parser.add_argument("--warmup", type=int, default=30_000)
    parser.add_argument("--maxiter", type=int, default=250)
    args = parser.parse_args()
    gate = load_runtime_gate()
    print(f"N4 runtime gate: {gate}", flush=True)
    if args.setting:
        run_one(args.setting, maxiter=args.maxiter)
    elif args.assemble:
        assemble(simulate=not args.no_simulation, K=args.K, warmup=args.warmup)
    else:
        for setting in N3_SETTINGS:
            run_one(setting.name, maxiter=args.maxiter)
        assemble(simulate=not args.no_simulation, K=args.K, warmup=args.warmup)


if __name__ == "__main__":
    main()
