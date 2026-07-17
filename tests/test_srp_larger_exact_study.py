from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from experiments import srp_exact_scaling_benchmark as benchmark
from experiments import srp_larger_exact_study as study
from tandem.policies import JointGammaSRPV3
from tandem.simulator import TandemAoISimulatorV3
from tandem.srp_exact import evaluate_joint_gamma_srp_exact
from tandem.srp_iso_composition import (
    compute_optimal_isolated_stage1_srp,
    optimize_iso1_plus_stage2_srp,
)
from tandem.srp_optimization import _initializations, _joint_gamma_from_reduced


def test_n3_setting_definitions_are_exact():
    assert [item.name for item in study.N3_SETTINGS] == [
        "n3_aligned", "n3_conflict", "n3_slow_stage2",
        "n3_very_slow_stage2", "n3_long_stage1",
        "n3_strong_weight_skew",
    ]
    assert study.N3_SETTINGS[0] == study.LargerSetting(
        "n3_aligned", 3, 2, (0.85, 0.55, 0.30), 0.60, (4.0, 2.0, 1.0)
    )
    assert study.N3_SETTINGS[1].p == (0.30, 0.55, 0.85)
    assert study.N3_SETTINGS[2].mu == 0.25
    assert study.N3_SETTINGS[3].mu == 0.15
    assert study.N3_SETTINGS[4].L == 4
    assert study.N3_SETTINGS[5].w == (8.0, 2.0, 1.0)


@pytest.mark.parametrize(
    ("N", "L", "expected"),
    [(3, 2, 128), (3, 3, 224), (3, 4, 320), (4, 2, 400), (4, 3, 720)],
)
def test_structural_state_count_formula(N, L, expected):
    assert study.structural_state_count(N, L) == expected


def test_n3_joint_initializations_are_dimension_general_and_feasible():
    points = _initializations(3, 24, 123)
    assert len(points) == 24
    for _, reduced in points:
        assert reduced.shape == (15,)
        gamma = _joint_gamma_from_reduced(reduced, 3)
        assert gamma.shape == (4, 4)
        assert gamma.sum() == pytest.approx(1.0, abs=2e-15)
        assert np.min(gamma) >= 0.0


def test_conditional_action_matrix():
    gamma = np.array(
        [
            [0.10, 0.00, 0.00, 0.00],
            [0.00, 0.10, 0.20, 0.10],
            [0.00, 0.00, 0.00, 0.00],
            [0.00, 0.05, 0.15, 0.30],
        ]
    )
    conditional = study.conditional_action_matrix(gamma)
    np.testing.assert_allclose(conditional[0], [0.0, 0.25, 0.50, 0.25])
    np.testing.assert_array_equal(conditional[1], np.zeros(4))
    np.testing.assert_allclose(conditional[2], [0.0, 0.10, 0.30, 0.60])


def test_joint_structure_mass_partition_and_dependence_metrics():
    gamma = np.array(
        [
            [0.10, 0.00, 0.00, 0.00],
            [0.00, 0.10, 0.20, 0.00],
            [0.00, 0.15, 0.05, 0.00],
            [0.00, 0.00, 0.00, 0.40],
        ]
    )
    metrics = study.joint_structure_metrics(gamma)
    assert metrics["real_diagonal_mass"] == pytest.approx(0.55)
    assert metrics["real_off_diagonal_mass"] == pytest.approx(0.35)
    assert metrics["dummy_containing_mass"] == pytest.approx(0.10)
    assert metrics["mass_partition_residual"] < 1e-15
    assert metrics["same_source_avoidance_ratio"] == pytest.approx(1 - 0.55 / 0.90)
    assert metrics["mutual_information"] > 0.0
    assert len(metrics["singular_values"]) == 4


def test_objective_gap_formulas():
    gaps = study.objective_gaps(10.0, 11.0, 12.1, 11.5)
    assert gaps["product_minus_joint"] == pytest.approx(1.0)
    assert gaps["iso_minus_product"] == pytest.approx(1.1)
    assert gaps["iso_minus_joint"] == pytest.approx(2.1)
    assert gaps["correlation_penalty_pct"] == pytest.approx(10.0)
    assert gaps["isolated_upstream_penalty_pct"] == pytest.approx(10.0)
    assert gaps["total_iso_gap_pct"] == pytest.approx(21.0)
    assert gaps["same_marginal_penalty_pct"] == pytest.approx(15.0)


def test_output_schema_persists_all_complete_gamma_matrices():
    for field in (
        "joint_gamma_json", "product_gamma_json", "iso1plus2_gamma_json",
        "same_marginal_gamma_json",
    ):
        assert field in study.CSV_FIELDS
    sample = json.dumps(np.arange(16, dtype=float).reshape(4, 4).tolist())
    assert np.asarray(json.loads(sample)).shape == (4, 4)


def test_runtime_gate_decision_logic():
    assert study.decide_n4_runtime_gate(0.20, calls_per_restart=500).passed
    slow_eval = study.decide_n4_runtime_gate(5.01, calls_per_restart=1)
    assert not slow_eval.passed
    slow_search = study.decide_n4_runtime_gate(0.60, calls_per_restart=500)
    assert not slow_search.passed
    assert slow_search.estimated_12_restart_minutes == pytest.approx(60.0)


def _synthetic_summary_inputs():
    records = [
        {
            "setting": "n3_long_stage1",
            "joint_objective": "10.0",
            "product_objective": "10.2",
            "iso1plus2_objective": "10.3",
            "same_marginal_objective": "10.4",
            "correlation_penalty_pct": "2.0",
            "isolated_upstream_penalty_pct": "0.9803921568627451",
            "total_iso_gap_pct": "3.0",
        }
    ]
    simulations = {
        "n3_long_stage1": {
            "summaries": {
                "joint": {
                    "exact": 10.0,
                    "confidence_interval": [9.9, 10.1],
                },
                "product": {
                    "exact": 10.2,
                    "confidence_interval": [10.1, 10.3],
                },
                "iso1plus2": {
                    "exact": 10.3,
                    "confidence_interval": [10.2, 10.4],
                },
            },
            "paired": {
                "iso1plus2_minus_joint": {
                    "exact": 0.3,
                    "mean": 0.4,
                    "confidence_interval": [0.35, 0.45],
                }
            },
        }
    }
    gate = study.decide_n4_runtime_gate(0.60, calls_per_restart=500)
    return records, simulations, gate


def test_markdown_uses_exact_policy_display_labels():
    records, simulations, gate = _synthetic_summary_inputs()
    summary = study._markdown(records, gate, simulations)
    assert "Best Joint SRP Found" in summary
    assert "Best Product-Form Tandem SRP Found" in summary
    assert "Optimal Iso1 + Fixed-Upstream-Optimal Stage2 SRP" in summary


def test_markdown_reports_unresolved_long_stage1_diagnostic_from_stored_data():
    records, simulations, gate = _synthetic_summary_inputs()
    summary = study._markdown(records, gate, simulations)
    assert (
        "Every individual-law exact objective lies inside its own simulation "
        "confidence interval."
    ) in summary
    assert (
        "same-seed Iso1+2-minus-joint difference remains inconsistent"
    ) in summary
    assert "exact difference 0.3" in summary
    assert "paired mean 0.4" in summary
    assert "reported paired 95% confidence interval [0.35, 0.45]" in summary
    assert "not designed as a valid common-random-number coupling" in summary
    assert "unresolved secondary simulation diagnostic" in summary
    assert "not currently an individual-law exact-evaluator failure" in summary


def test_markdown_records_report_only_n4_skip():
    records, simulations, gate = _synthetic_summary_inputs()
    summary = study._markdown(records, gate, simulations)
    assert "report-only N=4 scaling feasibility assessment" in summary
    assert "No N=4 optimization was executed on this branch." in summary
    assert (
        "N=4 exact optimization was skipped because the estimated serial "
        "runtime for twelve joint restarts"
    ) in summary
    assert "exceeded the 45-minute threshold" in summary


def test_benchmark_full_support_law_is_direct_and_stochastic():
    gamma = benchmark.full_support_product_gamma(3)
    assert gamma.shape == (4, 4)
    assert np.all(gamma > 0.0)
    assert gamma.sum() == pytest.approx(1.0, abs=2e-15)
    assert np.linalg.matrix_rank(gamma) == 1


def test_tiny_exact_run_is_deterministic():
    gamma = np.array([[0.10, 0.20], [0.20, 0.50]])
    first = evaluate_joint_gamma_srp_exact(1, 2, [0.8], 0.6, [1.0], gamma)
    second = evaluate_joint_gamma_srp_exact(1, 2, [0.8], 0.6, [1.0], gamma)
    assert first.objective == second.objective
    np.testing.assert_array_equal(first.source_aoi, second.source_aoi)


def test_tiny_reduced_end_to_end_run_is_deterministic():
    setting = study.LargerSetting("tiny", 1, 2, (0.8,), 0.6, (1.0,))
    keyword = dict(
        joint_restarts=12, product_restarts=20, fixed_restarts=16, maxiter=3
    )
    first = study.optimize_study_setting(setting, 99, **keyword)
    second = study.optimize_study_setting(setting, 99, **keyword)
    for field in (
        "joint_objective", "product_objective", "iso1plus2_objective",
        "same_marginal_objective", "joint_gamma_json", "product_gamma_json",
        "iso1plus2_gamma_json",
    ):
        assert first[field] == second[field]


def test_literal_iso1_alpha_is_preserved_by_fixed_stage2_optimization():
    stage1 = compute_optimal_isolated_stage1_srp(1, 2, [0.8], [1.0])
    literal = np.asarray(stage1.alpha_real).copy()
    result = optimize_iso1_plus_stage2_srp(
        1, 2, [0.8], 0.6, [1.0], restart_count=16, seed=314,
        maxiter=5, ftol=1e-9,
    )
    np.testing.assert_array_equal(result.alpha_iso1, literal)
    np.testing.assert_array_equal(result.stage2.alpha, literal)


def test_study_has_no_probability_repair_or_work_conserving_path():
    source = inspect.getsource(study)
    assert "np.clip" not in source
    assert "WorkConservingBetaSRPESV3" not in source
    assert "build_srp_iso_policy_v3" not in source
    assert "rate_to_srp_alpha" not in source
    assert "gamma / gamma.sum" not in source
    assert "gamma /= gamma.sum" not in source


def test_short_exact_vs_simulation_smoke():
    gamma = np.array([[0.0, 0.0], [0.0, 1.0]])
    exact = evaluate_joint_gamma_srp_exact(1, 2, [1.0], 1.0, [1.0], gamma)
    result = TandemAoISimulatorV3(1, 2, [1.0], 1.0, [1.0], seed=9).run(
        JointGammaSRPV3(gamma), K=10_000, warmup=1_000
    )
    assert exact.objective == pytest.approx(4.5, abs=1e-12)
    assert result["weighted_dest_aoi"] == pytest.approx(4.5, abs=1e-12)
