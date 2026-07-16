from __future__ import annotations

import inspect

import numpy as np

from experiments import srp_small_exact_sweep as sweep
from tandem.srp_exact import evaluate_joint_gamma_srp_exact
from tandem.srp_optimization import (
    optimize_joint_gamma_srp_multistart,
    optimize_product_form_srp_multistart,
    optimize_stage2_srp_fixed_upstream_multistart,
)


def test_all_nine_named_setting_definitions():
    expected = {
        "base_aligned": (2, (0.80, 0.45), 0.60, (2.0, 1.0)),
        "base_conflict": (2, (0.45, 0.80), 0.60, (2.0, 1.0)),
        "symmetric_weights": (2, (0.80, 0.45), 0.60, (1.0, 1.0)),
        "strong_weight_skew": (2, (0.80, 0.45), 0.60, (4.0, 1.0)),
        "long_stage1": (4, (0.80, 0.45), 0.60, (2.0, 1.0)),
        "slow_stage2": (2, (0.80, 0.45), 0.30, (2.0, 1.0)),
        "fast_stage2": (2, (0.80, 0.45), 0.90, (2.0, 1.0)),
        "homogeneous_good_channels": (2, (0.80, 0.80), 0.60, (2.0, 1.0)),
        "homogeneous_poor_channels": (2, (0.45, 0.45), 0.60, (2.0, 1.0)),
    }
    assert len(sweep.SETTINGS) == 9
    assert {setting.name for setting in sweep.SETTINGS} == set(expected)
    for setting in sweep.SETTINGS:
        assert setting.N == 2
        assert (setting.L, setting.p, setting.mu, setting.w) == expected[setting.name]


def test_same_marginal_construction_preserves_both_marginals():
    gamma = np.array(
        [
            [0.10, 0.05, 0.05],
            [0.00, 0.20, 0.25],
            [0.10, 0.25, 0.00],
        ]
    )
    alpha, beta, product = sweep.same_marginal_product(gamma)

    np.testing.assert_array_equal(alpha, gamma.sum(axis=1))
    np.testing.assert_array_equal(beta, gamma.sum(axis=0))
    np.testing.assert_allclose(product.sum(axis=1), alpha, rtol=0.0, atol=1e-16)
    np.testing.assert_allclose(product.sum(axis=0), beta, rtol=0.0, atol=1e-16)
    np.testing.assert_array_equal(product, np.outer(alpha, beta))


def test_mutual_information_for_independent_and_diagonal_laws():
    independent = np.outer([0.30, 0.70], [0.40, 0.60])
    diagonal = np.diag([0.50, 0.50])

    assert abs(sweep.joint_structure_metrics(independent)["mutual_information"]) < 1e-15
    np.testing.assert_allclose(
        sweep.joint_structure_metrics(diagonal)["mutual_information"],
        np.log(2.0),
        rtol=0.0,
        atol=1e-15,
    )


def test_same_cross_and_dummy_mass_partition():
    gamma = np.array(
        [
            [0.10, 0.05, 0.05],
            [0.05, 0.20, 0.15],
            [0.10, 0.25, 0.05],
        ]
    )
    metrics = sweep.joint_structure_metrics(gamma)

    assert metrics["same_source_mass"] == 0.25
    assert metrics["cross_source_mass"] == 0.40
    assert metrics["dummy_containing_mass"] == 0.35
    np.testing.assert_allclose(
        metrics["same_source_mass"]
        + metrics["cross_source_mass"]
        + metrics["dummy_containing_mass"],
        1.0,
    )


def test_objective_gap_formulas_and_feasible_inequality_checks():
    gaps = sweep.objective_gaps(10.0, 11.0, 10.5, 12.0)
    assert gaps["product_minus_joint"] == 1.0
    assert gaps["fixed_minus_joint"] == 0.5
    assert gaps["same_minus_joint"] == 2.0
    np.testing.assert_allclose(gaps["optimized_product_penalty_pct"], 10.0)
    np.testing.assert_allclose(gaps["same_marginal_penalty_pct"], 20.0)
    np.testing.assert_allclose(gaps["fixed_alpha_penalty_pct"], 5.0)
    np.testing.assert_allclose(gaps["marginal_retuning_gain_pct"], 100 * (12 / 11 - 1))
    np.testing.assert_allclose(gaps["fixed_alpha_vs_product_pct"], 100 * (10.5 / 11 - 1))
    assert sweep.optimizer_inequality_warnings(10.0, 11.0, 10.5, 12.0) == ()
    assert len(sweep.optimizer_inequality_warnings(11.0, 10.0, 12.0, 10.5)) == 2


def test_restart_robustness_counts_feasible_endpoints():
    first = optimize_joint_gamma_srp_multistart(
        1, 2, [0.8], 0.6, [1.0], restart_count=12, seed=451, maxiter=10, ftol=1e-8
    )
    summary = sweep.restart_robustness(first.restarts)

    assert summary["feasible_endpoints"] > 0
    assert summary["within_1e-8"] >= 1
    assert summary["within_1e-6"] >= summary["within_1e-8"]
    assert summary["within_1e-4"] >= summary["within_1e-6"]
    assert summary["objective_range"] >= 0.0


def test_tiny_reduced_optimizers_are_deterministic_for_fixed_seeds():
    joint_arguments = dict(
        N=1,
        L=2,
        p=[0.8],
        mu=0.6,
        w=[1.0],
        restart_count=12,
        seed=452,
        maxiter=15,
        ftol=1e-8,
    )
    joint_first = optimize_joint_gamma_srp_multistart(**joint_arguments)
    joint_second = optimize_joint_gamma_srp_multistart(**joint_arguments)
    np.testing.assert_array_equal(joint_first.gamma, joint_second.gamma)
    assert joint_first.objective == joint_second.objective

    product_arguments = dict(
        N=1,
        L=2,
        p=[0.8],
        mu=0.6,
        w=[1.0],
        restart_count=20,
        seed=453,
        maxiter=15,
        ftol=1e-8,
    )
    product_first = optimize_product_form_srp_multistart(**product_arguments)
    product_second = optimize_product_form_srp_multistart(**product_arguments)
    np.testing.assert_array_equal(product_first.gamma, product_second.gamma)
    assert product_first.objective == product_second.objective


def test_literal_joint_alpha_is_passed_unchanged_to_fixed_optimizer():
    reduced = np.array([0.0, 0.0, 0.0, 0.10, 0.40, 0.0, 0.50, 0.0])
    gamma = np.empty((3, 3))
    gamma.flat[0] = 1.0 - float(reduced.sum())
    gamma.flat[1:] = reduced
    literal_alpha = gamma.sum(axis=1)[1:]

    fixed = optimize_stage2_srp_fixed_upstream_multistart(
        2,
        2,
        [0.8, 0.45],
        0.6,
        [2.0, 1.0],
        literal_alpha,
        restart_count=16,
        seed=454,
        maxiter=5,
        ftol=1e-8,
    )

    np.testing.assert_array_equal(fixed.alpha, literal_alpha)
    assert fixed.alpha_dummy_mass == 1.0 - float(literal_alpha.sum())
    assert fixed.alpha_dummy_mass >= 0.0


def test_csv_output_schema_contains_all_required_families():
    assert len(sweep.CSV_FIELDS) == len(set(sweep.CSV_FIELDS))
    required = {
        "joint_objective",
        "product_objective",
        "fixed_alpha_objective",
        "same_marginal_objective",
        "joint_gamma_json",
        "joint_alpha_json",
        "joint_beta_json",
        "mutual_information",
        "service_start_rates_json",
        "overwrite_rates_json",
        "empty_selection_rates_json",
        "joint_robustness_json",
        "second_seed_json",
        "runtime_seconds",
    }
    assert required <= set(sweep.CSV_FIELDS)


def test_sweep_contains_no_probability_repair_or_work_conserving_path():
    source = inspect.getsource(sweep)
    forbidden = (
        "np.clip",
        ".clip(",
        "WorkConserving",
        "prob / prob.sum",
        "gamma / gamma.sum",
        "renormal",
        "project_onto",
    )
    assert all(token not in source for token in forbidden)
    assert "np.outer(alpha, beta)" in source
    assert "literal_alpha = joint.gamma.sum(axis=1)[1:]" in source


def test_exact_branch_rate_shapes_and_nonnegativity():
    setting = sweep.SweepSetting("tiny", 1, 2, (0.8,), 0.6, (1.0,))
    gamma = np.array([[0.10, 0.20], [0.20, 0.50]])
    exact = evaluate_joint_gamma_srp_exact(1, 2, [0.8], 0.6, [1.0], gamma)
    rates = sweep.exact_branch_event_rates(setting, gamma, exact)

    assert set(rates) == {
        "refresh",
        "delivery",
        "service_start",
        "overwrite",
        "empty_selection",
    }
    assert all(value.shape == (1,) for value in rates.values())
    assert all(np.all(value >= 0.0) for value in rates.values())
    assert rates["service_start"][0] >= rates["delivery"][0]


def test_short_exact_versus_simulation_smoke():
    setting = sweep.SweepSetting("tiny", 1, 2, (0.8,), 0.6, (1.0,))
    gamma = np.array([[0.10, 0.20], [0.20, 0.50]])
    exact = evaluate_joint_gamma_srp_exact(1, 2, [0.8], 0.6, [1.0], gamma)
    values = sweep._simulate_law(
        setting,
        gamma,
        seeds=(610, 611, 612, 613),
        K=40_000,
        warmup=4_000,
    )
    summary = sweep.simulation_summary(values, exact.objective)

    assert abs(summary["mean"] - exact.objective) <= 4.0 * summary["standard_error"]
