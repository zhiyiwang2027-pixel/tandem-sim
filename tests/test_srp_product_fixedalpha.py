from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

import tandem.srp_exact as srp_exact_module
import tandem.srp_optimization as srp_optimization_module
from tandem.policies import ProductFormSRPV3
from tandem.simulator import TandemAoISimulatorV3
from tandem.srp_exact import (
    evaluate_fixed_upstream_stage2_srp_exact,
    evaluate_joint_gamma_srp_exact,
    evaluate_product_form_srp_exact,
)
from tandem.srp_optimization import (
    optimize_product_form_srp_multistart,
    optimize_stage2_srp_fixed_upstream_multistart,
)


RESIDUAL_PARAMETERIZED_N2_GAMMA = np.array(
    [
        [1.6542323066914832e-14, 0.0, 0.0],
        [
            1.6506693949477560e-14,
            4.2712355980338249e-02,
            4.3389469697574373e-01,
        ],
        [
            2.5959238963068829e-14,
            5.2339294704384165e-01,
            1.7451851799083450e-14,
        ],
    ]
)


def test_product_form_exact_wrapper_equals_direct_joint_evaluation():
    alpha = np.array([0.35, 0.45])
    beta = np.array([0.25, 0.55])
    alpha_augmented = np.concatenate(([1.0 - alpha.sum()], alpha))
    beta_augmented = np.concatenate(([1.0 - beta.sum()], beta))
    gamma = np.outer(alpha_augmented, beta_augmented)

    wrapped = evaluate_product_form_srp_exact(
        2, 2, [0.80, 0.45], 0.60, [2.0, 1.0], alpha, beta
    )
    direct = evaluate_joint_gamma_srp_exact(
        2, 2, [0.80, 0.45], 0.60, [2.0, 1.0], gamma
    )

    np.testing.assert_array_equal(wrapped.gamma, gamma)
    assert wrapped.objective == direct.objective
    np.testing.assert_array_equal(wrapped.source_aoi, direct.source_aoi)


def test_fixed_upstream_exact_wrapper_is_product_form_semantic_alias():
    arguments = (2, 2, [0.80, 0.45], 0.60, [2.0, 1.0])
    alpha = np.array([0.30, 0.50])
    beta = np.array([0.40, 0.35])

    fixed = evaluate_fixed_upstream_stage2_srp_exact(
        *arguments, alpha, beta
    )
    product = evaluate_product_form_srp_exact(*arguments, alpha, beta)

    assert fixed.objective == product.objective
    np.testing.assert_array_equal(fixed.gamma, product.gamma)


@pytest.mark.parametrize(
    "alpha,beta",
    [
        ([0.4], [0.2, 0.3]),
        ([-0.1, 0.5], [0.2, 0.3]),
        ([0.2, 0.3], [np.nan, 0.3]),
        ([0.2, np.inf], [0.2, 0.3]),
        ([0.6, 0.400000000000001], [0.2, 0.3]),
        ([0.2, 0.3], [0.7, 0.300000000000001]),
    ],
)
def test_product_form_validation_rejects_invalid_real_vectors(alpha, beta):
    with pytest.raises(ValueError):
        evaluate_product_form_srp_exact(
            2, 2, [0.80, 0.45], 0.60, [2.0, 1.0], alpha, beta
        )


def test_product_form_dummy_mass_and_exact_law_are_not_repaired():
    alpha = np.array([0.20, 0.30])
    beta = np.array([0.10, 0.60])
    result = evaluate_product_form_srp_exact(
        2, 2, [0.80, 0.45], 0.60, [2.0, 1.0], alpha, beta
    )
    alpha_augmented = np.concatenate(([1.0 - float(alpha.sum())], alpha))
    beta_augmented = np.concatenate(([1.0 - float(beta.sum())], beta))

    np.testing.assert_array_equal(
        result.gamma, np.outer(alpha_augmented, beta_augmented)
    )
    np.testing.assert_array_equal(result.gamma.sum(axis=1), alpha_augmented)
    np.testing.assert_allclose(result.gamma.sum(axis=0), beta_augmented, atol=1e-16)


def test_product_optimizer_trial_law_is_direct_outer_product_without_repair(
    monkeypatch,
):
    alpha_augmented = np.array([0.17, 0.31, 0.52])
    beta_augmented = np.array([0.23, 0.41, 0.36])
    captured = []

    def record_exact(N, L, p, mu, w, gamma):
        captured.append(np.asarray(gamma).copy())
        return SimpleNamespace(finite=True, objective=12.5, status="finite")

    monkeypatch.setattr(
        srp_optimization_module,
        "evaluate_joint_gamma_srp_exact",
        record_exact,
    )
    evaluated = srp_optimization_module._evaluate_product_candidate(
        np.concatenate((alpha_augmented[1:], beta_augmented[1:])),
        2,
        2,
        [0.80, 0.45],
        0.60,
        [2.0, 1.0],
        penalty=1e9,
    )

    assert evaluated.classification == "finite_evaluation"
    reconstructed_alpha = np.r_[
        1.0 - float(alpha_augmented[1:].sum()), alpha_augmented[1:]
    ]
    reconstructed_beta = np.r_[
        1.0 - float(beta_augmented[1:].sum()), beta_augmented[1:]
    ]
    np.testing.assert_array_equal(
        captured[0], np.outer(reconstructed_alpha, reconstructed_beta)
    )


def test_product_and_fixed_optimizers_use_real_inequality_variables_only():
    product_source = inspect.getsource(
        srp_optimization_module._run_product_form_restarts
    )
    assert '"type": "eq"' not in product_source
    assert product_source.count('"type": "ineq"') == 3

    accepted = srp_optimization_module._evaluate_product_candidate(
        np.array([0.31, 0.52, 0.41, 0.36]),
        2,
        2,
        [0.80, 0.45],
        0.60,
        [2.0, 1.0],
        penalty=1e9,
    )
    old_augmented_shape = srp_optimization_module._evaluate_product_candidate(
        np.array([0.17, 0.31, 0.52, 0.23, 0.41, 0.36]),
        2,
        2,
        [0.80, 0.45],
        0.60,
        [2.0, 1.0],
        penalty=1e9,
    )
    fixed = srp_optimization_module._evaluate_product_candidate(
        np.array([0.41, 0.36]),
        2,
        2,
        [0.80, 0.45],
        0.60,
        [2.0, 1.0],
        penalty=1e9,
        fixed_alpha=np.array([0.31, 0.52]),
    )
    assert accepted.classification == "finite_evaluation"
    assert old_augmented_shape.classification == "invalid_candidate"
    assert fixed.classification == "finite_evaluation"


def _small_product_optimization(seed=81):
    return optimize_product_form_srp_multistart(
        1,
        2,
        [0.80],
        0.60,
        [1.0],
        restart_count=20,
        seed=seed,
        maxiter=40,
        ftol=1e-8,
        additional_initializations=(
            ("supplied feasible", [0.20, 0.80], [0.30, 0.70]),
        ),
    )


def test_product_form_optimizer_feasibility_outer_product_and_read_only():
    result = _small_product_optimization()
    supplied = evaluate_joint_gamma_srp_exact(
        1,
        2,
        [0.80],
        0.60,
        [1.0],
        np.outer([0.20, 0.80], [0.30, 0.70]),
    )
    fresh = evaluate_joint_gamma_srp_exact(
        1, 2, [0.80], 0.60, [1.0], result.gamma
    )

    np.testing.assert_allclose(result.alpha_augmented.sum(), 1.0, atol=1e-13)
    np.testing.assert_allclose(result.beta_augmented.sum(), 1.0, atol=1e-13)
    np.testing.assert_array_equal(
        result.gamma,
        np.outer(result.alpha_augmented, result.beta_augmented),
    )
    assert result.objective <= supplied.objective + 1e-10
    np.testing.assert_allclose(result.objective, fresh.objective, atol=1e-11)
    assert result.reevaluation_residual < 1e-10
    assert result.reduced_inequality_residuals == (
        result.alpha_augmented[0],
        result.beta_augmented[0],
    )
    assert result.real_alpha_sum == float(result.alpha.sum()) <= 1.0
    assert result.real_beta_sum == float(result.beta.sum()) <= 1.0
    assert result.minimum_gamma_entry >= 0.0
    assert result.exact_law_valid
    for array in (
        result.alpha,
        result.alpha_augmented,
        result.beta,
        result.beta_augmented,
        result.gamma,
    ):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flat[0] = 0.123
    assert len(result.restarts) == 20
    assert all(
        sum(vars(outcome.objective_call_counts).values()) > 0
        for outcome in result.restarts
    )
    for outcome in result.restarts:
        assert outcome.reduced_variables.shape == (2,)
        np.testing.assert_array_equal(
            outcome.reduced_variables,
            np.r_[outcome.alpha_augmented[1:], outcome.beta_augmented[1:]],
        )


def test_product_form_optimizer_is_deterministically_repeatable():
    first = _small_product_optimization(seed=82)
    second = _small_product_optimization(seed=82)

    assert first.objective == second.objective
    np.testing.assert_array_equal(first.alpha_augmented, second.alpha_augmented)
    np.testing.assert_array_equal(first.beta_augmented, second.beta_augmented)
    np.testing.assert_array_equal(first.gamma, second.gamma)
    for left, right in zip(first.restarts, second.restarts):
        assert left.objective_call_counts == right.objective_call_counts
        assert left.final_classification == right.final_classification
        np.testing.assert_array_equal(left.gamma, right.gamma)


def _small_fixed_optimization(seed=91):
    return optimize_stage2_srp_fixed_upstream_multistart(
        1,
        2,
        [0.80],
        0.60,
        [1.0],
        [0.75],
        restart_count=16,
        seed=seed,
        maxiter=40,
        ftol=1e-8,
        additional_beta_initializations=(
            ("supplied feasible beta", [0.25, 0.75]),
        ),
    )


def test_fixed_alpha_optimizer_preserves_alpha_and_optimizes_only_beta():
    result = _small_fixed_optimization()
    supplied = evaluate_fixed_upstream_stage2_srp_exact(
        1, 2, [0.80], 0.60, [1.0], [0.75], [0.75]
    )
    fresh = evaluate_joint_gamma_srp_exact(
        1, 2, [0.80], 0.60, [1.0], result.gamma
    )

    np.testing.assert_array_equal(result.alpha, [0.75])
    np.testing.assert_array_equal(result.alpha_augmented, [0.25, 0.75])
    np.testing.assert_array_equal(
        result.gamma,
        np.outer(result.alpha_augmented, result.beta_augmented),
    )
    assert result.beta_augmented[0] >= 0.0
    assert any(outcome.beta_augmented[0] > 0.0 for outcome in result.restarts)
    assert result.objective <= supplied.objective + 1e-10
    np.testing.assert_allclose(result.objective, fresh.objective, atol=1e-11)
    assert result.reevaluation_residual < 1e-10
    assert result.reduced_inequality_residual == result.beta_augmented[0]
    assert result.real_alpha_sum == float(result.alpha.sum())
    assert result.real_beta_sum == float(result.beta.sum())
    assert result.minimum_gamma_entry >= 0.0
    assert result.exact_law_valid
    for outcome in result.restarts:
        np.testing.assert_array_equal(outcome.alpha_augmented, [0.25, 0.75])
        assert outcome.reduced_variables.shape == (1,)
        np.testing.assert_array_equal(
            outcome.reduced_variables, outcome.beta_augmented[1:]
        )
    for array in (
        result.alpha,
        result.alpha_augmented,
        result.beta,
        result.beta_augmented,
        result.gamma,
    ):
        assert not array.flags.writeable


def test_fixed_alpha_optimizer_is_deterministically_repeatable():
    first = _small_fixed_optimization(seed=92)
    second = _small_fixed_optimization(seed=92)

    assert first.objective == second.objective
    np.testing.assert_array_equal(first.alpha, second.alpha)
    np.testing.assert_array_equal(first.beta_augmented, second.beta_augmented)
    np.testing.assert_array_equal(first.gamma, second.gamma)


def test_literal_joint_alpha_passes_unchanged_to_fixed_upstream_optimizer():
    literal_alpha = RESIDUAL_PARAMETERIZED_N2_GAMMA.sum(axis=1)[1:]
    assert float(literal_alpha.sum()) <= 1.0

    result = optimize_stage2_srp_fixed_upstream_multistart(
        2,
        2,
        [0.80, 0.45],
        0.60,
        [2.0, 1.0],
        literal_alpha,
        restart_count=16,
        seed=94,
        maxiter=5,
        ftol=1e-8,
    )

    np.testing.assert_array_equal(result.alpha, literal_alpha)
    assert result.alpha_dummy_mass == 1.0 - float(literal_alpha.sum())
    assert result.alpha_dummy_mass >= 0.0
    assert result.beta_dummy_mass >= 0.0
    assert result.minimum_gamma_entry >= 0.0
    assert result.exact_law_valid
    fresh = evaluate_joint_gamma_srp_exact(
        2, 2, [0.80, 0.45], 0.60, [2.0, 1.0], result.gamma
    )
    assert result.objective == fresh.objective


def test_residual_parameterization_preserves_previous_n2_exact_values():
    joint = evaluate_joint_gamma_srp_exact(
        2,
        2,
        [0.80, 0.45],
        0.60,
        [2.0, 1.0],
        RESIDUAL_PARAMETERIZED_N2_GAMMA,
    )
    product = evaluate_product_form_srp_exact(
        2,
        2,
        [0.80, 0.45],
        0.60,
        [2.0, 1.0],
        [4.8060632060739783e-01, 5.1939367939260195e-01],
        [5.8117496225987197e-01, 4.1882503774010521e-01],
    )
    literal_alpha = RESIDUAL_PARAMETERIZED_N2_GAMMA.sum(axis=1)[1:]
    fixed = evaluate_fixed_upstream_stage2_srp_exact(
        2,
        2,
        [0.80, 0.45],
        0.60,
        [2.0, 1.0],
        literal_alpha,
        [5.8142865141831734e-01, 4.1857134858167028e-01],
    )

    assert abs(joint.objective - 14.117291748206322) < 1e-9
    assert abs(product.objective - 14.258147559111187) < 1e-9
    assert abs(fixed.objective - 14.258631472441582) < 1e-6


def test_fixed_upstream_path_delegates_to_joint_exact_physics(monkeypatch):
    marker = object()
    calls = []

    def record_joint(N, L, p, mu, w, gamma):
        calls.append(np.asarray(gamma).copy())
        return marker

    monkeypatch.setattr(
        srp_exact_module,
        "evaluate_joint_gamma_srp_exact",
        record_joint,
    )
    result = srp_exact_module.evaluate_fixed_upstream_stage2_srp_exact(
        2,
        2,
        [0.80, 0.45],
        0.60,
        [2.0, 1.0],
        [0.30, 0.50],
        [0.40, 0.35],
    )

    assert result is marker
    alpha = np.array([0.30, 0.50])
    beta = np.array([0.40, 0.35])
    alpha_augmented = np.concatenate(([1.0 - float(alpha.sum())], alpha))
    beta_augmented = np.concatenate(([1.0 - float(beta.sum())], beta))
    np.testing.assert_array_equal(
        calls[0], np.outer(alpha_augmented, beta_augmented)
    )
    optimizer_source = inspect.getsource(
        optimize_stage2_srp_fixed_upstream_multistart
    )
    assert "exogenous" not in optimizer_source
    assert "backlogged" not in optimizer_source


def test_fixed_alpha_starvation_is_infinite_for_every_beta_with_clear_status():
    for beta in ([0.5, 0.5], [1.0, 0.0]):
        exact = evaluate_fixed_upstream_stage2_srp_exact(
            2, 2, [0.80, 0.45], 0.60, [1.0, 1.0], [1.0, 0.0], beta
        )
        assert not exact.finite
        assert np.isinf(exact.objective)
        assert exact.status == "positive-weight source starved"

    optimization = optimize_stage2_srp_fixed_upstream_multistart(
        2,
        2,
        [0.80, 0.45],
        0.60,
        [1.0, 1.0],
        [1.0, 0.0],
        restart_count=16,
        seed=93,
        maxiter=5,
    )
    assert not optimization.finite
    assert np.isinf(optimization.objective)
    assert "infinite for every beta" in optimization.status
    assert any(
        outcome.objective_call_counts.mathematical_infinity > 0
        for outcome in optimization.restarts
    )


def test_product_form_policy_retains_empty_selection_waste():
    result = TandemAoISimulatorV3(
        2, 2, [1.0, 1.0], 1.0, [1.0, 1.0], seed=401
    ).run(
        ProductFormSRPV3(alpha=[1.0, 0.0], beta=[0.0, 1.0]),
        K=20,
        warmup=5,
    )

    np.testing.assert_array_equal(result["realized_es_service_start_counts"], [0, 0])
    np.testing.assert_array_equal(
        result["empty_voq_es_waste_count_by_source"], [0, 15]
    )


def test_product_form_exact_matches_short_simulation():
    alpha = np.array([0.75])
    beta = np.array([0.80])
    exact = evaluate_product_form_srp_exact(
        1, 2, [0.80], 0.60, [1.0], alpha, beta
    )
    values = []
    for seed in range(500, 504):
        result = TandemAoISimulatorV3(
            1, 2, [0.80], 0.60, [1.0], seed=seed
        ).run(
            ProductFormSRPV3(alpha, beta),
            K=50_000,
            warmup=5_000,
        )
        values.append(float(result["weighted_dest_aoi"]))
    values = np.asarray(values)
    standard_error = float(values.std(ddof=1) / np.sqrt(values.size))

    assert abs(float(values.mean()) - exact.objective) <= 4.0 * standard_error
