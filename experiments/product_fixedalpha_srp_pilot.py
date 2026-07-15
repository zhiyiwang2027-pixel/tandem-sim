#!/usr/bin/env python3
"""Exact product-form and fixed-upstream Stage-2 SRP pilot."""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import t as student_t

from tandem.policies import JointGammaSRPV3
from tandem.simulator import TandemAoISimulatorV3
from tandem.srp_exact import evaluate_joint_gamma_srp_exact
from tandem.srp_matrix import build_action_kernel_cache, mix_gamma_event_kernels
from tandem.srp_optimization import (
    optimize_joint_gamma_srp_multistart,
    optimize_product_form_srp_multistart,
    optimize_stage2_srp_fixed_upstream_multistart,
)


N = 2
L = 2
P = np.array([0.80, 0.45])
MU = 0.60
W = np.array([2.0, 1.0])
PREVIOUS_JOINT_OBJECTIVE = 14.117291748206322
PREVIOUS_PRODUCT_OBJECTIVE = 14.258147559111187
PREVIOUS_FIXED_OBJECTIVE = 14.258631472441582


def _category_totals(restarts):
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


def _exact_empty_waste_rates(exact, gamma):
    cache = build_action_kernel_cache(N, L, P, MU)
    mixed = mix_gamma_event_kernels(cache, gamma)
    rates = np.zeros(N)
    for class_result in exact.recurrent_classes:
        indices = np.asarray(class_result.state_indices, dtype=int)
        ones = np.ones(indices.size)
        for source in range(N):
            kernel = mixed.events.empty_waste[source][indices][:, indices].toarray()
            rates[source] += class_result.absorption_probability * float(
                class_result.stationary_distribution @ kernel @ ones
            )
    return rates


def _simulate(gamma, seeds, K, warmup):
    rows = []
    effective_slots = K - warmup
    for seed in seeds:
        result = TandemAoISimulatorV3(N, L, P, MU, W, seed=seed).run(
            JointGammaSRPV3(gamma),
            K=K,
            warmup=warmup,
        )
        rows.append(
            {
                "seed": int(seed),
                "weighted_aoi": float(result["weighted_dest_aoi"]),
                "refresh": np.asarray(result["VOQ_arrival_rate"], dtype=float),
                "delivery": np.asarray(result["stage2_delivery_rate"], dtype=float),
                "empty_waste": np.asarray(
                    result["empty_voq_es_waste_count_by_source"], dtype=float
                )
                / effective_slots,
            }
        )
    return rows


def _simulation_summary(rows, exact_objective):
    values = np.asarray([row["weighted_aoi"] for row in rows])
    mean = float(values.mean())
    standard_error = float(values.std(ddof=1) / np.sqrt(values.size))
    critical = float(student_t.ppf(0.975, values.size - 1))
    confidence_interval = (
        mean - critical * standard_error,
        mean + critical * standard_error,
    )
    exact_minus_simulation = float(exact_objective - mean)
    relative_gap = 100.0 * exact_minus_simulation / exact_objective
    z_score = (mean - exact_objective) / standard_error
    return {
        "mean": mean,
        "standard_error": standard_error,
        "confidence_interval": confidence_interval,
        "exact_minus_simulation": exact_minus_simulation,
        "relative_gap": relative_gap,
        "z_score": z_score,
        "refresh": np.mean([row["refresh"] for row in rows], axis=0),
        "delivery": np.mean([row["delivery"] for row in rows], axis=0),
        "empty_waste": np.mean([row["empty_waste"] for row in rows], axis=0),
    }


def _print_paired_difference(label, left_rows, right_rows, exact_difference):
    differences = np.asarray(
        [
            left["weighted_aoi"] - right["weighted_aoi"]
            for left, right in zip(left_rows, right_rows)
        ]
    )
    standard_error = float(differences.std(ddof=1) / np.sqrt(differences.size))
    critical = float(student_t.ppf(0.975, differences.size - 1))
    interval = (
        float(differences.mean() - critical * standard_error),
        float(differences.mean() + critical * standard_error),
    )
    print(
        f"{label}: per-seed={differences} mean={differences.mean():.12f} "
        f"SE={standard_error:.12f} 95%_t_CI={interval} "
        f"exact={exact_difference:.12f} "
        f"inside={interval[0] <= exact_difference <= interval[1]}"
    )


def main():
    started = time.perf_counter()
    np.set_printoptions(precision=15, linewidth=160)
    print("INFOCOM 2027 product-form/fixed-upstream exact SRP pilot")
    print("\nResidual-parameterized joint optimization")
    joint = optimize_joint_gamma_srp_multistart(
        N,
        L,
        P,
        MU,
        W,
        restart_count=16,
        seed=202707,
        maxiter=250,
        ftol=1e-10,
    )
    joint_exact = evaluate_joint_gamma_srp_exact(N, L, P, MU, W, joint.gamma)
    joint_alpha_augmented = joint.alpha_augmented
    joint_beta_augmented = joint.beta_augmented
    print("gamma =")
    print(joint.gamma)
    print(f"objective = {joint.objective:.15f}")
    print(
        "difference from previous joint value = "
        f"{joint.objective - PREVIOUS_JOINT_OBJECTIVE:.15e}"
    )
    print(f"alpha_augmented = {joint_alpha_augmented}")
    print(f"beta_augmented = {joint_beta_augmented}")
    print(
        "joint diagnostics: "
        f"gamma00={joint.gamma_dummy_dummy:.17g} "
        f"gamma_mass={joint.gamma_mass:.17g} "
        f"real_alpha_sum={joint.real_alpha_sum:.17g} "
        f"real_beta_sum={joint.real_beta_sum:.17g} "
        f"minimum={joint.minimum_gamma_entry:.17g} "
        f"exact_law_valid={joint.exact_law_valid}"
    )
    print(f"objective-call categories = {_category_totals(joint.restarts)}")
    print(
        "restart endpoints: "
        f"scipy_success={sum(outcome.success for outcome in joint.restarts)} "
        f"independently_feasible_finite={sum(outcome.feasible for outcome in joint.restarts)}"
    )
    same_marginal_gamma = np.outer(
        joint_alpha_augmented, joint_beta_augmented
    )
    same_marginal_exact = evaluate_joint_gamma_srp_exact(
        N, L, P, MU, W, same_marginal_gamma
    )

    print("\nFull product-form optimization")
    product = optimize_product_form_srp_multistart(
        N,
        L,
        P,
        MU,
        W,
        restart_count=20,
        seed=202708,
        maxiter=250,
        ftol=1e-10,
        additional_initializations=(
            (
                "joint same marginals",
                joint_alpha_augmented,
                joint_beta_augmented,
            ),
        ),
    )
    print(f"label = {product.label}")
    print(f"alpha_augmented = {product.alpha_augmented}")
    print(f"beta_augmented = {product.beta_augmented}")
    print("gamma =")
    print(product.gamma)
    print(f"objective = {product.objective:.15f}")
    print(
        "difference from previous product value = "
        f"{product.objective - PREVIOUS_PRODUCT_OBJECTIVE:.15e}"
    )
    print(f"fresh reevaluation residual = {product.reevaluation_residual:.3e}")
    print(f"selected = {product.selected_candidate_label}")
    print(f"objective-call categories = {_category_totals(product.restarts)}")
    print(
        "restart endpoints: "
        f"scipy_success={sum(outcome.success for outcome in product.restarts)} "
        f"independently_feasible_finite={sum(outcome.feasible for outcome in product.restarts)}"
    )
    print(
        f"product minus joint percent = "
        f"{100.0 * (product.objective / joint_exact.objective - 1.0):.12f}"
    )
    print(
        f"product improvement over same-marginal product = "
        f"{same_marginal_exact.objective - product.objective:.15f}"
    )

    literal_joint_alpha = joint.gamma.sum(axis=1)[1:]
    print("\nLiteral fixed-alpha handoff")
    print(f"literal joint real alpha = {literal_joint_alpha}")
    print(f"literal joint real alpha sum = {literal_joint_alpha.sum():.17g}")

    fixed_joint_alpha = optimize_stage2_srp_fixed_upstream_multistart(
        N,
        L,
        P,
        MU,
        W,
        literal_joint_alpha,
        restart_count=16,
        seed=202709,
        maxiter=250,
        ftol=1e-10,
        additional_beta_initializations=(
            ("joint beta marginal", joint_beta_augmented),
            ("optimized product beta", product.beta_augmented),
        ),
    )
    if not np.array_equal(fixed_joint_alpha.alpha, literal_joint_alpha):
        raise RuntimeError("fixed-alpha optimizer changed the literal joint marginal")
    print("\nFixed beta given literal joint alpha")
    print(f"label = {fixed_joint_alpha.label}")
    print(f"alpha_augmented = {fixed_joint_alpha.alpha_augmented}")
    print(f"beta_augmented = {fixed_joint_alpha.beta_augmented}")
    print("gamma =")
    print(fixed_joint_alpha.gamma)
    print(f"objective = {fixed_joint_alpha.objective:.15f}")
    print(
        "difference from previous fixed-alpha value = "
        f"{fixed_joint_alpha.objective - PREVIOUS_FIXED_OBJECTIVE:.15e}"
    )
    print(f"fresh reevaluation residual = {fixed_joint_alpha.reevaluation_residual:.3e}")
    print(f"objective-call categories = {_category_totals(fixed_joint_alpha.restarts)}")
    print(
        "restart endpoints: "
        f"scipy_success={sum(outcome.success for outcome in fixed_joint_alpha.restarts)} "
        f"independently_feasible_finite={sum(outcome.feasible for outcome in fixed_joint_alpha.restarts)}"
    )
    print(
        f"recovery versus same-marginal product = "
        f"{same_marginal_exact.objective - fixed_joint_alpha.objective:.15f}"
    )

    fixed_product_alpha = optimize_stage2_srp_fixed_upstream_multistart(
        N,
        L,
        P,
        MU,
        W,
        product.alpha,
        restart_count=16,
        seed=202710,
        maxiter=250,
        ftol=1e-10,
        additional_beta_initializations=(
            ("optimized product beta", product.beta_augmented),
        ),
    )
    print("\nFixed-alpha consistency at optimized product alpha")
    print(f"objective = {fixed_product_alpha.objective:.15f}")
    print(
        f"fixed-beta minus product objective = "
        f"{fixed_product_alpha.objective - product.objective:.15e}"
    )
    print(
        f"objective-call categories = "
        f"{_category_totals(fixed_product_alpha.restarts)}"
    )

    policies = {
        "joint": (joint_exact, joint.gamma),
        "product": (
            evaluate_joint_gamma_srp_exact(N, L, P, MU, W, product.gamma),
            product.gamma,
        ),
        "fixed_joint_alpha": (
            evaluate_joint_gamma_srp_exact(
                N, L, P, MU, W, fixed_joint_alpha.gamma
            ),
            fixed_joint_alpha.gamma,
        ),
    }
    exact_changes = (
        abs(joint.objective - PREVIOUS_JOINT_OBJECTIVE),
        abs(product.objective - PREVIOUS_PRODUCT_OBJECTIVE),
        abs(fixed_joint_alpha.objective - PREVIOUS_FIXED_OBJECTIVE),
    )
    if max(exact_changes) <= 1e-6:
        simulation_path = "short three-seed confirmation; all exact changes <= 1e-6"
        seeds = tuple(range(9700, 9703))
        K, warmup = 100_000, 10_000
    else:
        simulation_path = "full eight-seed validation; an exact change exceeded 1e-6"
        seeds = tuple(range(9500, 9508))
        K, warmup = 150_000, 15_000
    simulations = {}
    print(f"\nSimulation path: {simulation_path}")
    print(f"exact objective changes = {exact_changes}")
    print(f"Simulation seeds={seeds}, K={K}, warmup={warmup}")
    for name, (exact, gamma) in policies.items():
        rows = _simulate(gamma, seeds, K, warmup)
        simulations[name] = rows
        print(f"\n{name}")
        for row in rows:
            print(f"seed {row['seed']}: weighted_AoI={row['weighted_aoi']:.12f}")
        summary = _simulation_summary(rows, exact.objective)
        exact_empty = _exact_empty_waste_rates(exact, gamma)
        print(
            f"mean={summary['mean']:.12f} SE={summary['standard_error']:.12f} "
            f"95%_t_CI={summary['confidence_interval']} exact={exact.objective:.12f} "
            f"exact_minus_sim={summary['exact_minus_simulation']:.12f} "
            f"relative_gap_percent={summary['relative_gap']:.9f} "
            f"z_score={summary['z_score']:.9f}"
        )
        print(
            f"refresh exact={exact.refresh_rates} "
            f"closed_form={exact.closed_form_refresh_rates} "
            f"simulation={summary['refresh']}"
        )
        print(
            f"delivery exact={exact.delivery_rates} "
            f"simulation={summary['delivery']}"
        )
        print(
            f"empty_waste exact={exact_empty} "
            f"simulation={summary['empty_waste']}"
        )

    print("\nPaired physical-parameter/seed comparisons (not claimed CRN)")
    _print_paired_difference(
        "product minus joint",
        simulations["product"],
        simulations["joint"],
        product.objective - joint_exact.objective,
    )
    _print_paired_difference(
        "fixed-joint-alpha minus joint",
        simulations["fixed_joint_alpha"],
        simulations["joint"],
        fixed_joint_alpha.objective - joint_exact.objective,
    )
    _print_paired_difference(
        "product minus fixed-joint-alpha",
        simulations["product"],
        simulations["fixed_joint_alpha"],
        product.objective - fixed_joint_alpha.objective,
    )
    print(f"\nTotal runtime seconds = {time.perf_counter() - started:.3f}")


if __name__ == "__main__":
    main()
