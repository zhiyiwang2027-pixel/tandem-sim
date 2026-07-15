#!/usr/bin/env python3
"""Intermediate exact-versus-simulation pilot for joint tandem SRP."""

from __future__ import annotations

import time

import numpy as np

from tandem.policies import JointGammaSRPV3, validate_joint_gamma_law
from tandem.simulator import TandemAoISimulatorV3
from tandem.srp_exact import evaluate_joint_gamma_srp_exact
from tandem.srp_optimization import optimize_joint_gamma_srp_multistart


def simulate_replications(N, L, p, mu, w, gamma, *, seeds, K, warmup):
    rows = []
    for seed in seeds:
        result = TandemAoISimulatorV3(N, L, p, mu, w, seed=seed).run(
            JointGammaSRPV3(gamma),
            K=K,
            warmup=warmup,
        )
        rows.append(
            {
                "seed": seed,
                "weighted_aoi": float(result["weighted_dest_aoi"]),
                "source_aoi": np.asarray(result["per_source_dest_aoi"], dtype=float),
                "refresh_rate": np.asarray(result["VOQ_arrival_rate"], dtype=float),
            }
        )
    return rows


def main():
    started = time.perf_counter()
    np.set_printoptions(precision=15, suppress=False, linewidth=140)
    print("INFOCOM 2027 joint-SRP exact-vs-simulation pilot")
    print("Numerical label: best feasible joint SRP found by multistart numerical optimization")

    print("\nDeterministic N=1 slot-convention check")
    deterministic = evaluate_joint_gamma_srp_exact(
        1,
        2,
        [1.0],
        1.0,
        [1.0],
        np.array([[0.0, 0.0], [0.0, 1.0]]),
    )
    print(f"exact objective = {deterministic.objective:.12f}")
    print(f"target 1.5*L+1.5 = {1.5 * 2 + 1.5:.12f}")

    print("\nN=1 sanity")
    gamma_one = np.array([[0.10, 0.20], [0.20, 0.50]])
    for label, invalid_N, invalid_L in (
        ("N=1.5", 1.5, 2),
        ("L=2.9", 1, 2.9),
    ):
        try:
            evaluate_joint_gamma_srp_exact(
                invalid_N,
                invalid_L,
                [0.80],
                0.60,
                [1.0],
                gamma_one,
            )
        except ValueError as exc:
            print(f"strict dimension validation {label}: rejected ({exc})")
        else:
            raise RuntimeError(f"strict dimension validation failed for {label}")
    exact_one = evaluate_joint_gamma_srp_exact(
        1, 2, [0.80], 0.60, [1.0], gamma_one
    )
    sanity_simulation = simulate_replications(
        1,
        2,
        [0.80],
        0.60,
        [1.0],
        gamma_one,
        seeds=(701,),
        K=300_000,
        warmup=30_000,
    )[0]
    print("gamma =")
    print(gamma_one)
    print(f"exact objective = {exact_one.objective:.12f}")
    print(f"simulation seed 701 = {sanity_simulation['weighted_aoi']:.12f}")
    print(
        f"absolute sanity gap = "
        f"{abs(sanity_simulation['weighted_aoi'] - exact_one.objective):.12f}"
    )
    print(f"maximum exact-system residual = {exact_one.max_residual:.3e}")

    N, L, mu = 2, 2, 0.60
    p = np.array([0.80, 0.45])
    w = np.array([2.0, 1.0])
    print("\nN=2 heterogeneous multistart optimization")
    optimization = optimize_joint_gamma_srp_multistart(
        N,
        L,
        p,
        mu,
        w,
        restart_count=16,
        seed=202707,
        maxiter=250,
        ftol=1e-10,
    )
    for outcome in optimization.restarts:
        counts = outcome.objective_call_counts
        print(
            f"restart {outcome.index:02d} {outcome.label!r}: "
            f"scipy_success={outcome.success} feasible={outcome.feasible} "
            f"independent_feasible={outcome.independently_feasible} "
            f"independent_finite={outcome.independently_finite} "
            f"nit={outcome.iterations} nfev={outcome.function_evaluations} "
            f"initial={outcome.initial_objective:.12f} "
            f"recorded={outcome.optimizer_objective:.12f} "
            f"fresh={outcome.fresh_objective:.12f} "
            f"reeval_residual={outcome.reevaluation_residual:.3e} "
            f"final_classification={outcome.final_classification} "
            f"calls=(invalid={counts.invalid_candidate},"
            f"infinite={counts.mathematical_infinity},"
            f"numerical={counts.numerical_failure},"
            f"finite={counts.finite_evaluation}) "
            f"failure={outcome.final_failure_message!r} "
            f"message={outcome.message}"
        )

    gamma = validate_joint_gamma_law(optimization.gamma, expected_N=N)
    exact = evaluate_joint_gamma_srp_exact(N, L, p, mu, w, gamma)
    print("\nbest feasible joint SRP found by multistart numerical optimization")
    print("gamma =")
    print(gamma)
    print(f"gamma sum = {gamma.sum():.17g}")
    print(f"gamma minimum = {gamma.min():.17g}")
    print(f"optimizer-recorded objective = {optimization.optimizer_recorded_objective:.12f}")
    print(f"fresh exact objective = {exact.objective:.12f}")
    print(f"optimizer/fresh residual = {optimization.reevaluation_residual:.3e}")
    print(f"source exact AoI = {exact.source_aoi}")
    print(f"maximum exact-system residual = {exact.max_residual:.3e}")
    print(
        "exact result arrays read-only = "
        f"{all(not array.flags.writeable for array in (exact.gamma, exact.source_aoi, exact.refresh_rates, exact.delivery_rates, exact.closed_form_refresh_rates, exact.absorption_probabilities))}"
    )
    print(f"reachable states = {len(exact.graph.reachable_state_indices)}")
    print(
        "closed recurrent class sizes = "
        f"{[len(item.state_indices) for item in exact.recurrent_classes]}"
    )

    seeds = tuple(range(9100, 9110))
    K, warmup = 200_000, 20_000
    print(f"\nIndependent simulation: seeds={seeds}, K={K}, warmup={warmup}")
    simulations = simulate_replications(
        N,
        L,
        p,
        mu,
        w,
        gamma,
        seeds=seeds,
        K=K,
        warmup=warmup,
    )
    for row in simulations:
        print(
            f"seed {row['seed']}: weighted AoI={row['weighted_aoi']:.12f} "
            f"source AoI={row['source_aoi']} refresh={row['refresh_rate']}"
        )

    values = np.asarray([row["weighted_aoi"] for row in simulations])
    mean = float(values.mean())
    standard_error = float(values.std(ddof=1) / np.sqrt(values.size))
    confidence_interval = (
        mean - 1.96 * standard_error,
        mean + 1.96 * standard_error,
    )
    absolute_gap = abs(mean - exact.objective)
    relative_gap = 100.0 * absolute_gap / exact.objective
    z_score = (mean - exact.objective) / standard_error
    empirical_refresh = np.mean(
        np.asarray([row["refresh_rate"] for row in simulations]), axis=0
    )

    print("\nExact-versus-simulation summary")
    print(f"exact Palm/matrix objective = {exact.objective:.12f}")
    print(f"simulation mean = {mean:.12f}")
    print(f"simulation standard error = {standard_error:.12f}")
    print(
        f"approximate 95% CI = "
        f"[{confidence_interval[0]:.12f}, {confidence_interval[1]:.12f}]"
    )
    print(f"absolute gap = {absolute_gap:.12f}")
    print(f"relative gap percent = {relative_gap:.9f}")
    print(f"z-score = {z_score:.9f}")
    print(f"exact value inside CI = {confidence_interval[0] <= exact.objective <= confidence_interval[1]}")

    print("\nSource refresh-rate comparison")
    for source in range(N):
        print(
            f"source {source}: exact_kernel={exact.refresh_rates[source]:.12f} "
            f"closed_form={exact.closed_form_refresh_rates[source]:.12f} "
            f"simulation={empirical_refresh[source]:.12f}"
        )

    alpha_augmented = gamma.sum(axis=1)
    beta_augmented = gamma.sum(axis=0)
    same_marginal_product_gamma = np.outer(alpha_augmented, beta_augmented)
    product_exact = evaluate_joint_gamma_srp_exact(
        N,
        L,
        p,
        mu,
        w,
        same_marginal_product_gamma,
    )
    coupling_gain = product_exact.objective - exact.objective
    relative_coupling_gain = 100.0 * (
        product_exact.objective / exact.objective - 1.0
    )
    print("\nSame-marginal product-form diagnostic (not an optimization)")
    print(f"alpha_augmented = {alpha_augmented}")
    print(f"beta_augmented = {beta_augmented}")
    print(f"product gamma sum = {same_marginal_product_gamma.sum():.17g}")
    print(f"joint exact objective = {exact.objective:.12f}")
    print(f"same-marginal product exact objective = {product_exact.objective:.12f}")
    print(f"absolute coupling gain = {coupling_gain:.12f}")
    print(f"relative coupling gain percent = {relative_coupling_gain:.9f}")
    print(f"total runtime seconds = {time.perf_counter() - started:.3f}")


if __name__ == "__main__":
    main()
