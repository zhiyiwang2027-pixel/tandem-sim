from __future__ import annotations

import numpy as np
import pytest

import tandem.srp_exact as srp_exact_module
import tandem.srp_optimization as srp_optimization_module
from tandem.policies import JointGammaSRPV3, validate_joint_gamma_law
from tandem.simulator import TandemAoISimulatorV3
from tandem.srp_exact import ExactNumericalError, evaluate_joint_gamma_srp_exact
from tandem.srp_optimization import optimize_joint_gamma_srp_multistart


N1_GAMMA = np.array([[0.10, 0.20], [0.20, 0.50]])
N2_JOINT_GAMMA = np.array(
    [
        [5.077215487040548e-16, 1.679163754790294e-16, 0.0],
        [0.0, 4.271251698967016e-02, 4.338943884982722e-01],
        [2.439926334719989e-16, 5.233930945120578e-01, 0.0],
    ]
)


def _n1_exact():
    return evaluate_joint_gamma_srp_exact(
        N=1,
        L=2,
        p=[0.80],
        mu=0.60,
        w=[1.0],
        gamma=N1_GAMMA,
    )


def test_n1_exact_evaluation_and_stationary_residuals():
    result = _n1_exact()

    assert result.finite
    assert result.status == "finite"
    assert result.objective == result.source_aoi[0]
    np.testing.assert_allclose(
        result.objective, 6.466091249865919, rtol=0.0, atol=1e-12
    )
    assert len(result.recurrent_classes) == 1
    class_result = result.recurrent_classes[0]
    assert class_result.stationary_residual < 1e-12
    assert class_result.stationary_normalization_residual < 1e-12
    assert class_result.service_age_residual < 1e-12
    np.testing.assert_allclose(
        class_result.stationary_distribution.sum(), 1.0, rtol=0.0, atol=1e-12
    )
    assert class_result.stationary_distribution.min() >= -1e-12


def test_deterministic_n1_slot_convention_value_is_four_point_five():
    result = evaluate_joint_gamma_srp_exact(
        1,
        2,
        [1.0],
        1.0,
        [1.0],
        np.array([[0.0, 0.0], [0.0, 1.0]]),
    )

    assert result.finite
    np.testing.assert_allclose(result.objective, 4.5, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(result.source_aoi, [4.5], rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("N,L", [(1, 2), (np.int64(1), np.int64(2))])
def test_exact_evaluator_accepts_only_integer_dimension_types(N, L):
    result = evaluate_joint_gamma_srp_exact(
        N, L, [0.80], 0.60, [1.0], N1_GAMMA
    )

    assert result.finite


@pytest.mark.parametrize(
    "N,L",
    [
        (1.5, 2),
        (1, 2.9),
        (True, 2),
        (1, False),
        ("1", 2),
        (1, "2"),
        (np.float64(1.0), 2),
    ],
)
def test_exact_evaluator_rejects_noninteger_dimensions_without_truncation(N, L):
    with pytest.raises(ValueError):
        evaluate_joint_gamma_srp_exact(
            N, L, [0.80], 0.60, [1.0], N1_GAMMA
        )


def test_stopped_chain_hitting_and_age_system_identities():
    result = _n1_exact()
    source = result.recurrent_classes[0].source_diagnostics[0]

    assert source.stopped_spectral_radius < 1.0
    assert source.stopped_first_residual < 1e-12
    assert source.stopped_second_residual < 1e-12
    np.testing.assert_allclose(
        source.delivery_hitting_identity, 1.0, rtol=0.0, atol=1e-12
    )
    assert source.delivery_hitting_identity_residual < 1e-12
    assert source.voq_age_residual < 1e-12


def test_exact_refresh_rate_matches_closed_form_for_two_sources():
    gamma = np.array(
        [[0.08, 0.03, 0.04], [0.06, 0.24, 0.10], [0.09, 0.11, 0.25]]
    )
    result = evaluate_joint_gamma_srp_exact(
        2, 2, [0.80, 0.45], 0.60, [2.0, 1.0], gamma
    )

    assert result.finite
    np.testing.assert_allclose(
        result.refresh_rates,
        result.closed_form_refresh_rates,
        rtol=0.0,
        atol=2e-13,
    )
    assert result.max_residual < 1e-10


def test_positive_weight_starvation_returns_mathematical_infinity():
    gamma = np.zeros((2, 2))
    gamma[0, 0] = 1.0
    result = evaluate_joint_gamma_srp_exact(
        1, 2, [0.80], 0.60, [1.0], gamma
    )

    assert not result.finite
    assert np.isinf(result.objective)
    assert result.status == "positive-weight source starved"
    assert result.recurrent_classes[0].source_diagnostics[0].starved


def test_zero_weight_starvation_keeps_weighted_objective_finite():
    gamma = np.zeros((3, 3))
    gamma[1, 1] = 1.0
    result = evaluate_joint_gamma_srp_exact(
        2, 2, [0.80, 0.45], 0.60, [1.0, 0.0], gamma
    )

    assert result.finite
    assert np.isfinite(result.objective)
    assert np.isfinite(result.source_aoi[0])
    assert np.isinf(result.source_aoi[1])
    assert result.recurrent_classes[0].source_diagnostics[1].starved


def test_radius_rounding_to_one_does_not_create_mathematical_starvation(
    monkeypatch,
):
    monkeypatch.setattr(srp_exact_module, "_spectral_radius", lambda matrix: 1.0)

    result = _n1_exact()

    assert result.finite
    assert not result.recurrent_classes[0].source_diagnostics[0].starved
    np.testing.assert_allclose(result.objective, 6.466091249865919, atol=1e-12)


def test_material_spectral_radius_overshoot_is_numerical_failure(monkeypatch):
    monkeypatch.setattr(
        srp_exact_module,
        "_spectral_radius",
        lambda matrix: 1.0 + 1e-6,
    )

    with pytest.raises(ExactNumericalError, match="materially greater than one"):
        _n1_exact()


def test_failed_stopped_chain_solve_is_numerical_failure(monkeypatch):
    original_solve = srp_exact_module._solve_checked

    def fail_first_stopped_solve(coefficient, rhs, *, label):
        if "first stopped-chain system" in label:
            raise ExactNumericalError("forced stopped-chain failure")
        return original_solve(coefficient, rhs, label=label)

    monkeypatch.setattr(
        srp_exact_module,
        "_solve_checked",
        fail_first_stopped_solve,
    )

    with pytest.raises(ExactNumericalError, match="forced stopped-chain failure"):
        _n1_exact()


def test_exact_objective_is_deterministic_under_repeated_calls():
    first = _n1_exact()
    second = _n1_exact()

    assert first.objective == second.objective
    assert first.max_residual == second.max_residual
    np.testing.assert_array_equal(first.gamma, second.gamma)
    np.testing.assert_array_equal(first.source_aoi, second.source_aoi)
    np.testing.assert_array_equal(first.refresh_rates, second.refresh_rates)


def test_exact_result_arrays_are_defensive_read_only_copies():
    result = _n1_exact()
    original = _n1_exact()
    class_result = result.recurrent_classes[0]
    arrays = (
        result.gamma,
        result.source_aoi,
        result.refresh_rates,
        result.delivery_rates,
        result.closed_form_refresh_rates,
        result.absorption_probabilities,
        class_result.stationary_distribution,
        class_result.source_aoi,
    )

    for array in arrays:
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flat[0] = 123.0

    fresh = _n1_exact()
    np.testing.assert_array_equal(fresh.gamma, original.gamma)
    np.testing.assert_array_equal(fresh.source_aoi, original.source_aoi)
    np.testing.assert_array_equal(
        fresh.recurrent_classes[0].stationary_distribution,
        original.recurrent_classes[0].stationary_distribution,
    )


def test_optimizer_returns_unchanged_feasible_gamma_and_exact_reevaluation():
    optimization = optimize_joint_gamma_srp_multistart(
        1,
        2,
        [0.80],
        0.60,
        [1.0],
        restart_count=12,
        seed=44,
        maxiter=60,
        ftol=1e-8,
    )
    validated = validate_joint_gamma_law(optimization.gamma, expected_N=1)
    fresh = evaluate_joint_gamma_srp_exact(
        1, 2, [0.80], 0.60, [1.0], optimization.gamma
    )

    np.testing.assert_array_equal(validated, optimization.gamma)
    np.testing.assert_array_equal(fresh.gamma, optimization.gamma)
    assert optimization.gamma.min() >= 0.0
    assert optimization.gamma[0, 0] == optimization.reduced_inequality_residual
    assert optimization.gamma[0, 0] == 1.0 - float(
        optimization.restarts[
            np.argmin([outcome.fresh_objective for outcome in optimization.restarts])
        ].reduced_variables.sum()
    )
    assert optimization.real_alpha_sum <= 1.0
    assert optimization.real_beta_sum <= 1.0
    assert optimization.alpha_dummy_mass >= 0.0
    assert optimization.beta_dummy_mass >= 0.0
    assert optimization.exact_law_valid
    np.testing.assert_allclose(optimization.gamma.sum(), 1.0, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(
        fresh.objective, optimization.objective, rtol=0.0, atol=1e-11
    )
    assert optimization.reevaluation_residual < 1e-10
    assert len(optimization.restarts) == 12
    assert optimization.label == (
        "best feasible joint SRP found by multistart numerical optimization"
    )
    assert "regardless of scipy success" in optimization.selection_rule
    assert not optimization.gamma.flags.writeable
    for outcome in optimization.restarts:
        counts = outcome.objective_call_counts
        assert (
            counts.invalid_candidate
            + counts.mathematical_infinity
            + counts.numerical_failure
            + counts.finite_evaluation
        ) > 0
        assert outcome.final_classification in {
            "invalid_candidate",
            "mathematical_infinity",
            "numerical_failure",
            "finite_evaluation",
        }
        assert not outcome.gamma.flags.writeable
        assert not outcome.reduced_variables.flags.writeable
        assert outcome.gamma[0, 0] == outcome.reduced_inequality_residual
        assert outcome.gamma_mass == float(outcome.gamma.sum())
        assert outcome.feasible == (
            outcome.independently_feasible and outcome.independently_finite
        )


def test_optimizer_is_deterministically_repeatable_with_same_seed():
    arguments = dict(
        N=1,
        L=2,
        p=[0.80],
        mu=0.60,
        w=[1.0],
        restart_count=12,
        seed=45,
        maxiter=40,
        ftol=1e-8,
    )
    first = optimize_joint_gamma_srp_multistart(**arguments)
    second = optimize_joint_gamma_srp_multistart(**arguments)

    assert first.objective == second.objective
    np.testing.assert_array_equal(first.gamma, second.gamma)
    for left, right in zip(first.restarts, second.restarts):
        assert left.objective_call_counts == right.objective_call_counts
        assert left.final_classification == right.final_classification
        assert left.final_failure_message == right.final_failure_message
        assert left.success == right.success
        assert left.feasible == right.feasible
        assert left.fresh_objective == right.fresh_objective
        np.testing.assert_array_equal(left.gamma, right.gamma)


def test_optimizer_candidate_failure_categories_are_distinct(monkeypatch):
    penalty = 1e9
    invalid = srp_optimization_module._evaluate_candidate(
        np.array([0.7, 0.4, 0.0]),
        1,
        2,
        [0.80],
        0.60,
        [1.0],
        penalty=penalty,
    )
    starved = srp_optimization_module._evaluate_candidate(
        np.zeros(3),
        1,
        2,
        [0.80],
        0.60,
        [1.0],
        penalty=penalty,
    )
    finite = srp_optimization_module._evaluate_candidate(
        N1_GAMMA.ravel()[1:],
        1,
        2,
        [0.80],
        0.60,
        [1.0],
        penalty=penalty,
    )

    def fail_numerically(*args, **kwargs):
        raise ExactNumericalError("forced optimizer numerical failure")

    monkeypatch.setattr(
        srp_optimization_module,
        "evaluate_joint_gamma_srp_exact",
        fail_numerically,
    )
    numerical = srp_optimization_module._evaluate_candidate(
        N1_GAMMA.ravel()[1:],
        1,
        2,
        [0.80],
        0.60,
        [1.0],
        penalty=penalty,
    )

    assert invalid.classification == "invalid_candidate"
    assert starved.classification == "mathematical_infinity"
    assert finite.classification == "finite_evaluation"
    assert numerical.classification == "numerical_failure"
    assert numerical.failure_message is not None


def test_joint_reduced_parameterization_uses_exact_dummy_residual():
    reduced = np.array([0.10, 0.20, 0.30, 0.05, 0.10, 0.05, 0.10, 0.05])
    gamma = srp_optimization_module._joint_gamma_from_reduced(reduced, 2)

    assert gamma[0, 0] == 1.0 - float(reduced.sum())
    np.testing.assert_array_equal(gamma.ravel()[1:], reduced)
    assert gamma.sum(axis=1)[1:].sum() <= 1.0
    assert gamma.sum(axis=0)[1:].sum() <= 1.0
    np.testing.assert_array_equal(
        srp_optimization_module._joint_gamma_to_reduced(gamma, 2), reduced
    )


def test_joint_reduced_parameterization_rejects_negative_dummy_residual():
    reduced = np.full(3, 0.4)

    with pytest.raises(ValueError, match="residual"):
        srp_optimization_module._joint_gamma_from_reduced(reduced, 1)
    evaluated = srp_optimization_module._evaluate_candidate(
        reduced,
        1,
        2,
        [0.80],
        0.60,
        [1.0],
        penalty=1e9,
    )
    assert evaluated.classification == "invalid_candidate"


def test_same_marginal_product_form_coupling_regression():
    alpha_augmented = N2_JOINT_GAMMA.sum(axis=1)
    beta_augmented = N2_JOINT_GAMMA.sum(axis=0)
    product_gamma = np.outer(alpha_augmented, beta_augmented)

    joint = evaluate_joint_gamma_srp_exact(
        2, 2, [0.80, 0.45], 0.60, [2.0, 1.0], N2_JOINT_GAMMA
    )
    product = evaluate_joint_gamma_srp_exact(
        2, 2, [0.80, 0.45], 0.60, [2.0, 1.0], product_gamma
    )

    np.testing.assert_allclose(
        joint.objective, 14.117291748206322, rtol=0.0, atol=5e-12
    )
    np.testing.assert_allclose(
        product.objective, 14.261582438517745, rtol=0.0, atol=5e-12
    )
    np.testing.assert_allclose(
        product.objective - joint.objective,
        0.14429069031142383,
        rtol=0.0,
        atol=5e-12,
    )
    np.testing.assert_allclose(joint.refresh_rates, product.refresh_rates, atol=2e-13)


def test_n1_exact_value_lies_in_short_simulation_confidence_interval():
    exact = _n1_exact().objective
    values = []
    for seed in range(1200, 1206):
        result = TandemAoISimulatorV3(
            1, 2, [0.80], 0.60, [1.0], seed=seed
        ).run(
            JointGammaSRPV3(N1_GAMMA),
            K=60_000,
            warmup=6_000,
        )
        values.append(float(result["weighted_dest_aoi"]))

    values = np.asarray(values)
    mean = float(values.mean())
    standard_error = float(values.std(ddof=1) / np.sqrt(values.size))
    lower, upper = mean - 1.96 * standard_error, mean + 1.96 * standard_error

    assert standard_error > 0.0
    assert lower <= exact <= upper
