from __future__ import annotations

import inspect

import numpy as np
import pytest

import tandem.srp_iso_composition as iso_module
import tandem.rate_optimizer as rate_optimizer_module
from experiments.srp_joint_vs_iso1plus2 import (
    CSV_FIELDS,
    iso_gap_metrics,
    refresh_rates_from_alpha,
    select_simulation_settings,
)
from tandem.policies import ProductFormSRPV3
from tandem.rate_optimizer import solve_iso1_srp_rate_kkt
from tandem.simulator import TandemAoISimulatorV3
from tandem.srp_exact import (
    evaluate_fixed_upstream_stage2_srp_exact,
    evaluate_joint_gamma_srp_exact,
)
from tandem.srp_iso_composition import (
    compute_optimal_isolated_stage1_srp,
    optimize_iso1_plus_stage2_srp,
)
from tandem.srp_optimization import optimize_product_form_srp_multistart


BASE = (2, 2, [0.80, 0.45], 0.60, [2.0, 1.0])


def test_existing_isolated_solver_matches_established_result_and_objective():
    N, L, p, _, w = BASE
    direct_rates, direct_info = solve_iso1_srp_rate_kkt(L, p, w)
    result = compute_optimal_isolated_stage1_srp(N, L, p, w)
    kappa = 0.5 * L * (L - 1.0) * sum(w)

    np.testing.assert_array_equal(result.lambda_q_opt, direct_rates)
    assert result.kkt_multiplier == direct_info["nu_iso1_srp"]
    assert result.isolated_stage1_objective == pytest.approx(
        np.sum(np.asarray(w) / direct_rates) + kappa * direct_rates.sum(),
        rel=0.0,
        abs=1e-13,
    )


def test_existing_isolated_solver_matches_frozen_precomposition_kkt_rates():
    """Independent regression for the established pre-Iso1+2 rate solution."""

    result = compute_optimal_isolated_stage1_srp(2, 2, [0.80, 0.45], [2.0, 1.0])
    frozen_midpoint_rates = np.array(
        [0.23928581202558715, 0.14325732091317857]
    )
    np.testing.assert_allclose(
        result.lambda_q_opt,
        frozen_midpoint_rates,
        rtol=0.0,
        atol=5e-13,
    )
    assert result.isolated_stage1_objective == pytest.approx(
        16.486280990690478, rel=0.0, abs=2e-12
    )


def test_strict_iso1_path_never_calls_legacy_repairing_alpha_helper(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("legacy repairing alpha helper was called")

    monkeypatch.setattr(rate_optimizer_module, "rate_to_srp_alpha", forbidden)
    result = compute_optimal_isolated_stage1_srp(2, 2, [0.80, 0.45], [2.0, 1.0])
    assert result.resource_usage <= 1.0
    assert result.alpha_real.sum() <= 1.0


def test_strict_lambda_to_alpha_formula_and_forward_refresh_identity():
    N, L, p, _, w = BASE
    result = compute_optimal_isolated_stage1_srp(N, L, p, w)
    rates = np.asarray(result.lambda_q_opt)
    probabilities = np.asarray(p)
    denominator = 1.0 - (L - 1.0) * float(rates.sum())
    expected = rates / (probabilities * denominator)
    forward = expected * probabilities / (
        1.0 + (L - 1.0) * float(expected @ probabilities)
    )

    np.testing.assert_array_equal(result.alpha_real, expected)
    np.testing.assert_allclose(forward, rates, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(result.inverse_mapping_residuals, 0.0, atol=1e-15)
    np.testing.assert_allclose(result.forward_mapping_residuals, 0.0, atol=1e-15)


def test_dummy_alpha_is_the_literal_residual_and_arrays_are_read_only():
    result = compute_optimal_isolated_stage1_srp(2, 4, [0.8, 0.45], [2.0, 1.0])
    residual = 1.0 - float(np.asarray(result.alpha_real).sum())
    assert result.alpha_dummy == residual
    np.testing.assert_array_equal(
        result.alpha_augmented,
        np.concatenate(([residual], np.asarray(result.alpha_real))),
    )
    for array in (
        result.lambda_q_opt,
        result.alpha_real,
        result.alpha_augmented,
        result.resource_coefficients,
        result.inverse_mapping_residuals,
        result.forward_mapping_residuals,
    ):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flat[0] = 0.0


def test_strict_mapping_rejects_infeasible_law_without_probability_repair():
    rates = np.array([0.60, 0.60])
    original = rates.copy()
    with pytest.raises(ValueError, match="alpha sum"):
        iso_module._strict_refresh_rates_to_alpha(
            rates, np.array([1.0, 1.0]), 1
        )
    np.testing.assert_array_equal(rates, original)
    source = inspect.getsource(iso_module._strict_refresh_rates_to_alpha)
    assert "np.maximum" not in source
    assert "np.clip" not in source
    assert "normalize" not in source


def test_isolated_stage1_kkt_and_resource_residuals():
    result = compute_optimal_isolated_stage1_srp(*BASE[:2], BASE[2], BASE[4])
    assert result.resource_usage <= 1.0
    assert result.resource_slack >= 0.0
    assert result.denominator > 0.0
    assert result.kkt_multiplier >= 0.0
    assert result.kkt_stationarity_residual < 1e-10
    assert result.kkt_complementarity_residual < 1e-10


@pytest.mark.parametrize("L,p", [(1, 0.7), (2, 0.8), (4, 0.45)])
def test_n1_isolated_stage1_sanity(L, p):
    result = compute_optimal_isolated_stage1_srp(1, L, [p], [1.0])
    expected_rate = 1.0 / ((L - 1.0) + 1.0 / p)
    assert result.lambda_q_opt[0] == pytest.approx(expected_rate, abs=2e-12)
    assert result.alpha_real[0] == pytest.approx(1.0, abs=2e-12)
    assert result.alpha_dummy >= 0.0


def _small_composition(seed=31):
    return optimize_iso1_plus_stage2_srp(
        1,
        2,
        [0.8],
        0.6,
        [1.0],
        restart_count=16,
        seed=seed,
        maxiter=20,
        ftol=1e-9,
    )


def test_iso1plus2_equals_direct_fixed_alpha_and_joint_reevaluation():
    result = _small_composition()
    direct_fixed = evaluate_fixed_upstream_stage2_srp_exact(
        1,
        2,
        [0.8],
        0.6,
        [1.0],
        result.alpha_iso1,
        result.beta_iso2,
    )
    direct_joint = evaluate_joint_gamma_srp_exact(
        1, 2, [0.8], 0.6, [1.0], result.gamma_iso1plus2
    )
    assert result.finite
    assert result.exact_tandem_objective == direct_fixed.objective
    assert result.exact_tandem_objective == direct_joint.objective
    assert result.fresh_reevaluation_residual == 0.0
    np.testing.assert_array_equal(
        result.gamma_iso1plus2,
        np.outer(result.alpha_iso1_augmented, result.beta_iso2_augmented),
    )


def test_literal_iso1_alpha_is_passed_unchanged_to_fixed_optimizer(monkeypatch):
    seen = []
    real_optimizer = iso_module.optimize_stage2_srp_fixed_upstream_multistart

    def recording_optimizer(N, L, p, mu, w, alpha, **kwargs):
        seen.append(np.asarray(alpha).copy())
        return real_optimizer(N, L, p, mu, w, alpha, **kwargs)

    monkeypatch.setattr(
        iso_module,
        "optimize_stage2_srp_fixed_upstream_multistart",
        recording_optimizer,
    )
    result = _small_composition(seed=32)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], result.stage1.alpha_real)
    np.testing.assert_array_equal(result.stage2.alpha, result.stage1.alpha_real)


def test_legacy_work_conserving_stage2_is_not_referenced_or_instantiated(monkeypatch):
    import tandem.policies as policies

    class Forbidden:
        def __init__(self, *args, **kwargs):
            raise AssertionError("legacy work-conserving Stage 2 was instantiated")

    monkeypatch.setattr(policies, "WorkConservingBetaSRPESV3", Forbidden)
    result = _small_composition(seed=33)
    assert result.finite
    source = inspect.getsource(iso_module)
    assert "WorkConservingBetaSRPESV3" not in source
    assert "build_srp_iso_policy_v3" not in source


def test_iso1plus2_selective_idling_keeps_empty_selection_waste():
    result = _small_composition(seed=34)
    simulation = TandemAoISimulatorV3(
        1, 2, [0.8], 0.6, [1.0], seed=55
    ).run(
        ProductFormSRPV3(result.alpha_iso1, result.beta_iso2),
        K=3_000,
        warmup=300,
    )
    assert simulation["total_empty_voq_es_waste_count"] > 0
    assert simulation["realized_es_service_start_counts"][0] < (
        simulation["empirical_es_marginal"][1] * 2_700
    )


def test_product_family_is_no_worse_than_iso1plus2_small_instance():
    composition = _small_composition(seed=35)
    product = optimize_product_form_srp_multistart(
        1,
        2,
        [0.8],
        0.6,
        [1.0],
        restart_count=20,
        seed=36,
        maxiter=20,
        ftol=1e-9,
        additional_initializations=(
            (
                "Iso1+2 feasible point",
                composition.alpha_iso1_augmented,
                composition.beta_iso2_augmented,
            ),
        ),
    )
    assert product.objective <= composition.exact_tandem_objective + 1e-9


def test_iso1plus2_is_deterministically_repeatable_and_public_arrays_read_only():
    first = _small_composition(seed=37)
    second = _small_composition(seed=37)
    assert first.exact_tandem_objective == second.exact_tandem_objective
    np.testing.assert_array_equal(first.gamma_iso1plus2, second.gamma_iso1plus2)
    np.testing.assert_array_equal(first.beta_iso2, second.beta_iso2)
    for array in (
        first.lambda_q_iso1,
        first.alpha_iso1,
        first.alpha_iso1_augmented,
        first.beta_iso2,
        first.beta_iso2_augmented,
        first.gamma_iso1plus2,
    ):
        assert not array.flags.writeable


@pytest.mark.parametrize(
    "N,L,p,w",
    [
        (1.5, 2, [0.8], [1.0]),
        (1, 2.5, [0.8], [1.0]),
        (True, 2, [0.8], [1.0]),
        (1, 2, [0.0], [1.0]),
        (1, 2, [0.8], [0.0]),
    ],
)
def test_strict_iso1_input_validation(N, L, p, w):
    with pytest.raises(ValueError):
        compute_optimal_isolated_stage1_srp(N, L, p, w)


def test_comparison_gap_formulas_and_output_schema():
    gaps = iso_gap_metrics(10.0, 11.0, 12.0, 11.5)
    assert gaps == {
        "product_minus_joint": 1.0,
        "iso_minus_product": 1.0,
        "iso_minus_joint": 2.0,
        "same_minus_joint": 1.5,
        "correlation_penalty_pct": pytest.approx(10.0),
        "isolated_upstream_penalty_pct": pytest.approx(100.0 * (12.0 / 11.0 - 1.0)),
        "total_iso_gap_pct": pytest.approx(20.0),
        "same_marginal_penalty_pct": pytest.approx(15.0),
    }
    required = {
        "joint_objective",
        "product_objective",
        "iso1plus2_objective",
        "same_marginal_objective",
        "lambda_iso1_json",
        "alpha_iso1_json",
        "beta_iso2_json",
        "gamma_iso1plus2_json",
        "joint_rates_json",
        "product_rates_json",
        "iso1plus2_rates_json",
        "iso_restart_robustness_json",
        "joint_restart_robustness_json",
        "product_restart_robustness_json",
        "iso_fresh_reevaluation_residual",
        "runtime_seconds",
    }
    assert required <= set(CSV_FIELDS)
    assert len(CSV_FIELDS) == len(set(CSV_FIELDS))


def test_refresh_helper_matches_stage1_result_and_short_simulation():
    composition = _small_composition(seed=38)
    mapped = refresh_rates_from_alpha(composition.alpha_iso1, [0.8], 2)
    np.testing.assert_allclose(mapped, composition.lambda_q_iso1, atol=1e-14)
    simulation = TandemAoISimulatorV3(
        1, 2, [0.8], 0.6, [1.0], seed=101
    ).run(
        ProductFormSRPV3(composition.alpha_iso1, composition.beta_iso2),
        K=80_000,
        warmup=8_000,
    )
    assert simulation["weighted_dest_aoi"] == pytest.approx(
        composition.exact_tandem_objective, abs=0.20
    )
    np.testing.assert_allclose(
        simulation["VOQ_arrival_rate"], composition.lambda_q_iso1, atol=0.01
    )
