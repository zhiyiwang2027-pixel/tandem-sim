#!/usr/bin/env python3
"""Exact joint/product/Iso1+2 comparison for the nine small SRP settings."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.stats import t as student_t

from experiments.srp_small_exact_sweep import (
    MASTER_SEED,
    SECOND_SEED_SETTINGS,
    SETTINGS,
    SweepSetting,
    exact_branch_event_rates,
    restart_robustness,
    same_marginal_product,
)
from tandem.policies import JointGammaSRPV3
from tandem.simulator import TandemAoISimulatorV3
from tandem.srp_exact import evaluate_joint_gamma_srp_exact
from tandem.srp_iso_composition import (
    compute_optimal_isolated_stage1_srp,
    optimize_iso1_plus_stage2_srp,
)
from tandem.srp_optimization import (
    optimize_joint_gamma_srp_multistart,
    optimize_product_form_srp_multistart,
)


ISO_MASTER_SEED = 202711
ISO_SECOND_SEED_SETTINGS = {
    "base_aligned",
    "base_conflict",
    "slow_stage2",
    "long_stage1",
}
CSV_PATH = Path("/tmp/srp_joint_product_iso1plus2.csv")
SUMMARY_PATH = Path("/tmp/srp_joint_product_iso1plus2_summary.md")
FULL_PATH = Path("/tmp/srp_joint_product_iso1plus2_full.txt")


CSV_FIELDS = (
    "setting",
    "N",
    "L",
    "p_json",
    "mu",
    "w_json",
    "joint_objective",
    "product_objective",
    "iso1plus2_objective",
    "same_marginal_objective",
    "product_minus_joint",
    "iso_minus_product",
    "iso_minus_joint",
    "same_minus_joint",
    "correlation_penalty_pct",
    "isolated_upstream_penalty_pct",
    "total_iso_gap_pct",
    "same_marginal_penalty_pct",
    "lambda_iso1_json",
    "alpha_iso1_json",
    "beta_iso2_json",
    "gamma_iso1plus2_json",
    "alpha_joint_json",
    "alpha_product_json",
    "beta_joint_json",
    "beta_product_json",
    "lambda_joint_json",
    "lambda_product_json",
    "alpha_iso_product_l1",
    "alpha_iso_joint_l1",
    "lambda_iso_product_l1",
    "lambda_iso_joint_l1",
    "dummy_alpha_joint",
    "dummy_alpha_product",
    "dummy_alpha_iso1",
    "resource_usage_joint",
    "resource_usage_product",
    "resource_usage_iso1",
    "joint_rates_json",
    "product_rates_json",
    "iso1plus2_rates_json",
    "joint_source_aoi_json",
    "product_source_aoi_json",
    "iso1plus2_source_aoi_json",
    "iso_stage1_objective",
    "iso_kkt_multiplier",
    "iso_kkt_stationarity_residual",
    "iso_mapping_residual",
    "iso_fresh_reevaluation_residual",
    "joint_restart_robustness_json",
    "product_restart_robustness_json",
    "iso_restart_robustness_json",
    "iso_second_seed_json",
    "optimizer_warnings_json",
    "runtime_seconds",
)


def refresh_rates_from_alpha(alpha_real, p, L: int) -> np.ndarray:
    alpha = np.asarray(alpha_real, dtype=float)
    probabilities = np.asarray(p, dtype=float)
    return alpha * probabilities / (
        1.0 + (L - 1.0) * float(alpha @ probabilities)
    )


def iso_gap_metrics(
    joint: float,
    product: float,
    iso1plus2: float,
    same_marginal: float,
) -> dict[str, float]:
    return {
        "product_minus_joint": float(product - joint),
        "iso_minus_product": float(iso1plus2 - product),
        "iso_minus_joint": float(iso1plus2 - joint),
        "same_minus_joint": float(same_marginal - joint),
        "correlation_penalty_pct": 100.0 * (product / joint - 1.0),
        "isolated_upstream_penalty_pct": 100.0 * (iso1plus2 / product - 1.0),
        "total_iso_gap_pct": 100.0 * (iso1plus2 / joint - 1.0),
        "same_marginal_penalty_pct": 100.0 * (same_marginal / joint - 1.0),
    }


def upstream_metrics(setting: SweepSetting, joint_gamma, product, stage1) -> dict[str, object]:
    alpha_joint_aug = np.asarray(joint_gamma).sum(axis=1)
    alpha_product_aug = np.asarray(product.alpha_augmented)
    alpha_iso_aug = np.asarray(stage1.alpha_augmented)
    alpha_joint = alpha_joint_aug[1:]
    alpha_product = alpha_product_aug[1:]
    alpha_iso = alpha_iso_aug[1:]
    lambda_joint = refresh_rates_from_alpha(alpha_joint, setting.p, setting.L)
    lambda_product = refresh_rates_from_alpha(alpha_product, setting.p, setting.L)
    lambda_iso = np.asarray(stage1.lambda_q_opt)
    coefficients = (setting.L - 1.0) + 1.0 / np.asarray(setting.p)
    return {
        "alpha_joint_aug": alpha_joint_aug,
        "alpha_product_aug": alpha_product_aug,
        "alpha_iso_aug": alpha_iso_aug,
        "lambda_joint": lambda_joint,
        "lambda_product": lambda_product,
        "lambda_iso": lambda_iso,
        "alpha_iso_product_l1": float(np.sum(np.abs(alpha_iso - alpha_product))),
        "alpha_iso_joint_l1": float(np.sum(np.abs(alpha_iso - alpha_joint))),
        "lambda_iso_product_l1": float(np.sum(np.abs(lambda_iso - lambda_product))),
        "lambda_iso_joint_l1": float(np.sum(np.abs(lambda_iso - lambda_joint))),
        "resource_usage_joint": float(coefficients @ lambda_joint),
        "resource_usage_product": float(coefficients @ lambda_product),
        "resource_usage_iso1": float(coefficients @ lambda_iso),
    }


def optimizer_warnings(
    joint, product, iso, same_marginal, *, tolerance=1e-7
) -> tuple[str, ...]:
    scale = max(1.0, abs(joint), abs(product), abs(iso), abs(same_marginal))
    allowed = tolerance * scale
    warnings = []
    if joint > product + allowed:
        warnings.append("numerical search found J_joint > J_product")
    if product > iso + allowed:
        warnings.append("numerical search found J_product > J_iso1plus2")
    if product > same_marginal + allowed:
        warnings.append("numerical search found J_product > J_same_marginal")
    return tuple(warnings)


def _joint_product_seeds(index: int, *, second=False) -> tuple[int, int]:
    offset = MASTER_SEED + 100 * index + (50_000 if second else 0)
    return offset + 1, offset + 2


def _iso_seed(index: int, *, second=False) -> int:
    return ISO_MASTER_SEED + 100 * index + (50_000 if second else 0)


def _best(candidates):
    return min((item for item in candidates if item is not None), key=lambda x: x.objective)


def optimize_comparison_setting(setting: SweepSetting, index: int) -> dict[str, object]:
    started = time.perf_counter()
    arguments = (setting.N, setting.L, setting.p, setting.mu, setting.w)
    joint_seed, product_seed = _joint_product_seeds(index)
    joint_primary = optimize_joint_gamma_srp_multistart(
        *arguments, restart_count=16, seed=joint_seed, maxiter=250, ftol=1e-10
    )
    joint_second = None
    product_seed_second = None
    if setting.name in SECOND_SEED_SETTINGS:
        joint_seed_second, product_seed_second = _joint_product_seeds(index, second=True)
        joint_second = optimize_joint_gamma_srp_multistart(
            *arguments,
            restart_count=16,
            seed=joint_seed_second,
            maxiter=250,
            ftol=1e-10,
        )
    joint = _best((joint_primary, joint_second))
    alpha_joint_aug, beta_joint_aug, gamma_same = same_marginal_product(joint.gamma)
    same = evaluate_joint_gamma_srp_exact(*arguments, gamma_same)

    # First obtain an Iso1-feasible product point.  It is then supplied to the
    # full product search, which makes J_product <= this feasible composition
    # an explicit numerical check rather than an assumption.
    preliminary_iso = optimize_iso1_plus_stage2_srp(
        *arguments,
        restart_count=16,
        seed=_iso_seed(index),
        maxiter=250,
        ftol=1e-10,
        additional_beta_initializations=(
            ("joint beta marginal", beta_joint_aug),
            ("same-marginal beta", beta_joint_aug),
        ),
    )
    product_primary = optimize_product_form_srp_multistart(
        *arguments,
        restart_count=20,
        seed=product_seed,
        maxiter=250,
        ftol=1e-10,
        additional_initializations=(
            ("joint same marginals", alpha_joint_aug, beta_joint_aug),
            (
                "Iso1+2 feasible point",
                preliminary_iso.alpha_iso1_augmented,
                preliminary_iso.beta_iso2_augmented,
            ),
        ),
    )
    product_second = None
    if product_seed_second is not None:
        product_second = optimize_product_form_srp_multistart(
            *arguments,
            restart_count=20,
            seed=product_seed_second,
            maxiter=250,
            ftol=1e-10,
            additional_initializations=(
                ("joint same marginals", alpha_joint_aug, beta_joint_aug),
                (
                    "Iso1+2 feasible point",
                    preliminary_iso.alpha_iso1_augmented,
                    preliminary_iso.beta_iso2_augmented,
                ),
            ),
        )
    product = _best((product_primary, product_second))

    iso_primary = optimize_iso1_plus_stage2_srp(
        *arguments,
        restart_count=16,
        seed=_iso_seed(index),
        maxiter=250,
        ftol=1e-10,
        additional_beta_initializations=(
            ("optimized product beta", product.beta_augmented),
            ("joint beta marginal", beta_joint_aug),
            ("same-marginal beta", beta_joint_aug),
            ("preliminary Iso1 beta", preliminary_iso.beta_iso2_augmented),
        ),
    )
    iso_second = None
    if setting.name in ISO_SECOND_SEED_SETTINGS:
        iso_second = optimize_iso1_plus_stage2_srp(
            *arguments,
            restart_count=16,
            seed=_iso_seed(index, second=True),
            maxiter=250,
            ftol=1e-10,
            additional_beta_initializations=(
                ("optimized product beta", product.beta_augmented),
                ("joint beta marginal", beta_joint_aug),
                ("same-marginal beta", beta_joint_aug),
                ("primary Iso1 beta", iso_primary.beta_iso2_augmented),
            ),
        )
    iso = min(
        (candidate for candidate in (iso_primary, iso_second) if candidate is not None),
        key=lambda candidate: candidate.exact_tandem_objective,
    )

    # If the refined fixed-alpha search improves the preliminary feasible
    # point below the full product result, explicitly rerun product with that
    # point rather than reporting a search-order artifact.
    product_refinement = None
    if iso.exact_tandem_objective < product.objective - 1e-8:
        product_refinement = optimize_product_form_srp_multistart(
            *arguments,
            restart_count=20,
            seed=product_seed + 90_000,
            maxiter=250,
            ftol=1e-10,
            additional_initializations=(
                ("joint same marginals", alpha_joint_aug, beta_joint_aug),
                (
                    "refined Iso1+2 feasible point",
                    iso.alpha_iso1_augmented,
                    iso.beta_iso2_augmented,
                ),
            ),
        )
        product = _best((product, product_refinement))

    # A refinement can change the selected product beta after the main Iso1
    # fixed-alpha searches.  If so, run one deterministic follow-up that
    # explicitly includes the final selected product beta as required.
    iso_product_followup = None
    if product_refinement is not None and product is product_refinement:
        iso_product_followup = optimize_iso1_plus_stage2_srp(
            *arguments,
            restart_count=16,
            seed=_iso_seed(index) + 91_000,
            maxiter=250,
            ftol=1e-10,
            additional_beta_initializations=(
                ("final optimized product beta", product.beta_augmented),
                ("joint beta marginal", beta_joint_aug),
                ("previous selected Iso1 beta", iso.beta_iso2_augmented),
            ),
        )
        iso = min(
            (iso, iso_product_followup),
            key=lambda candidate: candidate.exact_tandem_objective,
        )

    exact_joint = evaluate_joint_gamma_srp_exact(*arguments, joint.gamma)
    exact_product = evaluate_joint_gamma_srp_exact(*arguments, product.gamma)
    exact_iso = evaluate_joint_gamma_srp_exact(*arguments, iso.gamma_iso1plus2)
    gaps = iso_gap_metrics(
        exact_joint.objective, exact_product.objective, exact_iso.objective, same.objective
    )
    upstream = upstream_metrics(setting, joint.gamma, product, iso.stage1)
    joint_rates = exact_branch_event_rates(setting, joint.gamma, exact_joint)
    product_rates = exact_branch_event_rates(setting, product.gamma, exact_product)
    iso_rates = exact_branch_event_rates(setting, iso.gamma_iso1plus2, exact_iso)
    iso_restarts = iso_primary.stage2.restarts + (
        iso_second.stage2.restarts if iso_second is not None else ()
    ) + (
        iso_product_followup.stage2.restarts
        if iso_product_followup is not None
        else ()
    )
    joint_restarts = joint_primary.restarts + (
        joint_second.restarts if joint_second is not None else ()
    )
    product_restarts = product_primary.restarts + (
        product_second.restarts if product_second is not None else ()
    ) + (
        product_refinement.restarts if product_refinement is not None else ()
    )
    second_seed = None
    if iso_second is not None:
        second_seed = {
            "primary_objective": iso_primary.exact_tandem_objective,
            "second_objective": iso_second.exact_tandem_objective,
            "difference": iso_second.exact_tandem_objective
            - iso_primary.exact_tandem_objective,
            "same_within_1e-7": abs(
                iso_second.exact_tandem_objective - iso_primary.exact_tandem_objective
            )
            <= 1e-7,
            "selected_seed": iso.stage2.seed,
        }
    return {
        "setting": setting,
        "joint": joint,
        "product": product,
        "iso": iso,
        "same": same,
        "exact_joint": exact_joint,
        "exact_product": exact_product,
        "exact_iso": exact_iso,
        "alpha_joint_aug": alpha_joint_aug,
        "beta_joint_aug": beta_joint_aug,
        "gaps": gaps,
        "upstream": upstream,
        "joint_rates": joint_rates,
        "product_rates": product_rates,
        "iso_rates": iso_rates,
        "joint_robustness": restart_robustness(joint_restarts),
        "product_robustness": restart_robustness(product_restarts),
        "iso_robustness": restart_robustness(iso_restarts),
        "iso_second_seed": second_seed,
        "warnings": optimizer_warnings(
            exact_joint.objective,
            exact_product.objective,
            exact_iso.objective,
            same.objective,
        ),
        "runtime_seconds": time.perf_counter() - started,
    }


def _json_array(array) -> str:
    return json.dumps(np.asarray(array).tolist())


def _rate_json(rates) -> str:
    return json.dumps({key: np.asarray(value).tolist() for key, value in rates.items()})


def result_to_csv_row(result: dict[str, object]) -> dict[str, object]:
    setting = result["setting"]
    joint = result["joint"]
    product = result["product"]
    iso = result["iso"]
    upstream = result["upstream"]
    row = {
        "setting": setting.name,
        "N": setting.N,
        "L": setting.L,
        "p_json": json.dumps(setting.p),
        "mu": setting.mu,
        "w_json": json.dumps(setting.w),
        "joint_objective": result["exact_joint"].objective,
        "product_objective": result["exact_product"].objective,
        "iso1plus2_objective": result["exact_iso"].objective,
        "same_marginal_objective": result["same"].objective,
        "lambda_iso1_json": _json_array(iso.lambda_q_iso1),
        "alpha_iso1_json": _json_array(iso.alpha_iso1_augmented),
        "beta_iso2_json": _json_array(iso.beta_iso2_augmented),
        "gamma_iso1plus2_json": _json_array(np.asarray(iso.gamma_iso1plus2).ravel()),
        "alpha_joint_json": _json_array(result["alpha_joint_aug"]),
        "alpha_product_json": _json_array(product.alpha_augmented),
        "beta_joint_json": _json_array(result["beta_joint_aug"]),
        "beta_product_json": _json_array(product.beta_augmented),
        "lambda_joint_json": _json_array(upstream["lambda_joint"]),
        "lambda_product_json": _json_array(upstream["lambda_product"]),
        "alpha_iso_product_l1": upstream["alpha_iso_product_l1"],
        "alpha_iso_joint_l1": upstream["alpha_iso_joint_l1"],
        "lambda_iso_product_l1": upstream["lambda_iso_product_l1"],
        "lambda_iso_joint_l1": upstream["lambda_iso_joint_l1"],
        "dummy_alpha_joint": upstream["alpha_joint_aug"][0],
        "dummy_alpha_product": upstream["alpha_product_aug"][0],
        "dummy_alpha_iso1": upstream["alpha_iso_aug"][0],
        "resource_usage_joint": upstream["resource_usage_joint"],
        "resource_usage_product": upstream["resource_usage_product"],
        "resource_usage_iso1": upstream["resource_usage_iso1"],
        "joint_rates_json": _rate_json(result["joint_rates"]),
        "product_rates_json": _rate_json(result["product_rates"]),
        "iso1plus2_rates_json": _rate_json(result["iso_rates"]),
        "joint_source_aoi_json": _json_array(result["exact_joint"].source_aoi),
        "product_source_aoi_json": _json_array(result["exact_product"].source_aoi),
        "iso1plus2_source_aoi_json": _json_array(result["exact_iso"].source_aoi),
        "iso_stage1_objective": iso.isolated_stage1_objective,
        "iso_kkt_multiplier": iso.stage1.kkt_multiplier,
        "iso_kkt_stationarity_residual": iso.stage1.kkt_stationarity_residual,
        "iso_mapping_residual": max(
            np.max(np.abs(iso.stage1.inverse_mapping_residuals)),
            np.max(np.abs(iso.stage1.forward_mapping_residuals)),
        ),
        "iso_fresh_reevaluation_residual": iso.fresh_reevaluation_residual,
        "joint_restart_robustness_json": json.dumps(result["joint_robustness"]),
        "product_restart_robustness_json": json.dumps(result["product_robustness"]),
        "iso_restart_robustness_json": json.dumps(result["iso_robustness"]),
        "iso_second_seed_json": json.dumps(result["iso_second_seed"]),
        "optimizer_warnings_json": json.dumps(result["warnings"]),
        "runtime_seconds": result["runtime_seconds"],
    }
    row.update(result["gaps"])
    if set(row) != set(CSV_FIELDS):
        raise RuntimeError(
            f"CSV schema mismatch missing={set(CSV_FIELDS)-set(row)} "
            f"extra={set(row)-set(CSV_FIELDS)}"
        )
    return {field: row[field] for field in CSV_FIELDS}


def select_simulation_settings(results: Sequence[dict[str, object]]) -> tuple[str, ...]:
    largest = sorted(results, key=lambda r: r["gaps"]["total_iso_gap_pct"], reverse=True)
    smallest = sorted(
        (r for r in results if r["gaps"]["total_iso_gap_pct"] >= -1e-9),
        key=lambda r: r["gaps"]["total_iso_gap_pct"],
    )
    selected = ["base_aligned"]
    for candidates in (largest, smallest):
        for candidate in candidates:
            name = candidate["setting"].name
            if name not in selected:
                selected.append(name)
                break
    if len(selected) != 3:
        raise RuntimeError("could not choose three distinct simulation settings")
    return tuple(selected)


def _simulate_law(setting, gamma, seeds, K, warmup):
    records = []
    for seed in seeds:
        records.append(
            TandemAoISimulatorV3(
                setting.N, setting.L, setting.p, setting.mu, setting.w, seed=seed
            ).run(JointGammaSRPV3(gamma), K=K, warmup=warmup)
        )
    return records


def simulation_summary(records, exact):
    values = np.asarray([record["weighted_dest_aoi"] for record in records])
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(values.size))
    critical = float(student_t.ppf(0.975, values.size - 1))
    return {
        "values": values,
        "mean": mean,
        "standard_error": se,
        "confidence_interval": (mean - critical * se, mean + critical * se),
        "exact": float(exact),
        "gap": mean - exact,
        "z_score": (mean - exact) / se,
        "refresh": np.mean([r["VOQ_arrival_rate"] for r in records], axis=0),
        "delivery": np.mean([r["stage2_delivery_rate"] for r in records], axis=0),
        "service_start": np.mean([r["stage2_start_rate"] for r in records], axis=0),
        "overwrite": np.mean([r["overwrite_rate"] for r in records], axis=0),
        "empty_selection": np.mean(
            [
                r["empty_voq_es_waste_count_by_source"]
                / float(np.asarray(r["intended_joint_pair_counts"]).sum())
                for r in records
            ],
            axis=0,
        ),
    }


def paired_summary(left_records, right_records, exact_difference):
    differences = np.asarray(
        [
            left["weighted_dest_aoi"] - right["weighted_dest_aoi"]
            for left, right in zip(left_records, right_records)
        ]
    )
    mean = float(differences.mean())
    se = float(differences.std(ddof=1) / np.sqrt(differences.size))
    critical = float(student_t.ppf(0.975, differences.size - 1))
    return {
        "differences": differences,
        "mean": mean,
        "standard_error": se,
        "confidence_interval": (mean - critical * se, mean + critical * se),
        "exact": float(exact_difference),
        "z_score": (mean - exact_difference) / se,
    }


def _summary_markdown(results):
    ordered = sorted(results, key=lambda r: r["gaps"]["total_iso_gap_pct"], reverse=True)
    lines = [
        "# Joint, product, and Optimal Iso1 + Fixed-Upstream-Optimal Stage2 SRP",
        "",
        "All joint/product values are best feasible multistart results, not global-optimality claims.",
        "",
        "| Setting | Joint | Product | Iso1+2 | Same marg. | Corr. % | Upstream % | Total Iso % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in ordered:
        gaps = result["gaps"]
        lines.append(
            f"| {result['setting'].name} | {result['exact_joint'].objective:.9f} | "
            f"{result['exact_product'].objective:.9f} | {result['exact_iso'].objective:.9f} | "
            f"{result['same'].objective:.9f} | {gaps['correlation_penalty_pct']:.6f} | "
            f"{gaps['isolated_upstream_penalty_pct']:.6f} | {gaps['total_iso_gap_pct']:.6f} |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(results, lines):
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(result_to_csv_row(result) for result in results)
    SUMMARY_PATH.write_text(_summary_markdown(results), encoding="utf-8")
    FULL_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    total_started = time.perf_counter()
    lines = []

    def emit(message=""):
        message = str(message)
        print(message, flush=True)
        lines.append(message)

    emit("Optimal Iso1 + Fixed-Upstream-Optimal Stage2 SRP exact comparison")
    emit("Joint/product labels are best feasible laws found; no global optimum is claimed.")
    results = []
    for index, setting in enumerate(SETTINGS):
        emit(f"\n[{index+1}/{len(SETTINGS)}] {setting.name} starting")
        result = optimize_comparison_setting(setting, index)
        results.append(result)
        iso = result["iso"]
        emit(
            f"objectives joint={result['exact_joint'].objective:.12f} "
            f"product={result['exact_product'].objective:.12f} "
            f"iso1plus2={result['exact_iso'].objective:.12f} "
            f"same={result['same'].objective:.12f}"
        )
        emit(f"gaps={json.dumps(result['gaps'], sort_keys=True)}")
        emit(f"lambda_iso1={np.array2string(iso.lambda_q_iso1, precision=16)}")
        emit(f"alpha_iso1={np.array2string(iso.alpha_iso1_augmented, precision=16)}")
        emit(f"beta_iso2={np.array2string(iso.beta_iso2_augmented, precision=16)}")
        emit(f"upstream={json.dumps({k: (v.tolist() if isinstance(v,np.ndarray) else v) for k,v in result['upstream'].items()}, sort_keys=True)}")
        emit(f"joint rates={_rate_json(result['joint_rates'])}")
        emit(f"product rates={_rate_json(result['product_rates'])}")
        emit(f"iso1plus2 rates={_rate_json(result['iso_rates'])}")
        emit(
            "fresh exact reevaluation residual="
            f"{iso.fresh_reevaluation_residual:.17g}"
        )
        emit(
            "joint restart robustness="
            f"{json.dumps(result['joint_robustness'], sort_keys=True)}"
        )
        emit(
            "product restart robustness="
            f"{json.dumps(result['product_robustness'], sort_keys=True)}"
        )
        emit(f"iso restart robustness={json.dumps(result['iso_robustness'], sort_keys=True)}")
        emit(f"iso second seed={json.dumps(result['iso_second_seed'], sort_keys=True)}")
        emit(f"warnings={result['warnings']}")
        emit(f"runtime_seconds={result['runtime_seconds']:.3f}")

    selected = select_simulation_settings(results)
    emit(f"\nsimulation settings={selected}")
    by_name = {result["setting"].name: result for result in results}
    for selection_index, name in enumerate(selected):
        result = by_name[name]
        setting = result["setting"]
        seeds = tuple(ISO_MASTER_SEED + 900_000 + 100 * selection_index + i for i in range(8))
        laws = {
            "joint": (result["joint"].gamma, result["exact_joint"], result["joint_rates"]),
            "product": (result["product"].gamma, result["exact_product"], result["product_rates"]),
            "iso1plus2": (result["iso"].gamma_iso1plus2, result["exact_iso"], result["iso_rates"]),
        }
        records = {}
        emit(f"\nSimulation {name}: seeds={seeds} K=200000 warmup=20000")
        for label, (gamma, exact, exact_rates) in laws.items():
            records[label] = _simulate_law(setting, gamma, seeds, 200_000, 20_000)
            summary = simulation_summary(records[label], exact.objective)
            emit(
                f"{label}: values={np.array2string(summary['values'], precision=10)} "
                f"mean={summary['mean']:.12f} SE={summary['standard_error']:.12f} "
                f"95%CI={summary['confidence_interval']} exact={exact.objective:.12f} "
                f"gap={summary['gap']:.12f} z={summary['z_score']:.8f}"
            )
            for metric in ("refresh", "delivery", "service_start", "overwrite", "empty_selection"):
                emit(
                    f"  {metric}: simulation={np.array2string(summary[metric], precision=9)} "
                    f"exact={np.array2string(exact_rates[metric], precision=9)}"
                )
        for label, left, right, exact_difference in (
            ("product-minus-joint", "product", "joint", result["exact_product"].objective-result["exact_joint"].objective),
            ("iso1plus2-minus-joint", "iso1plus2", "joint", result["exact_iso"].objective-result["exact_joint"].objective),
            ("iso1plus2-minus-product", "iso1plus2", "product", result["exact_iso"].objective-result["exact_product"].objective),
        ):
            paired = paired_summary(records[left], records[right], exact_difference)
            emit(
                f"paired physical-parameter/seed {label}: differences={np.array2string(paired['differences'], precision=10)} "
                f"mean={paired['mean']:.12f} SE={paired['standard_error']:.12f} "
                f"95%CI={paired['confidence_interval']} exact={paired['exact']:.12f} "
                f"z={paired['z_score']:.8f}"
            )

    emit(f"\ntotal_runtime_seconds={time.perf_counter()-total_started:.3f}")
    write_outputs(results, lines)
    emit(f"CSV={CSV_PATH}")
    emit(f"Markdown={SUMMARY_PATH}")
    emit(f"Full={FULL_PATH}")
    FULL_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
