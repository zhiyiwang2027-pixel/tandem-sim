from __future__ import annotations

import copy
import hashlib

import numpy as np
import pytest

from tandem.policies import (
    JointGammaSRPV3,
    ProductFormSRPV3,
    build_fixed_upstream_stage2_srp_policy_v3,
    build_policies_v3,
    build_srp_tandem_lb_policy_v3,
    joint_gamma_mass_tolerance,
)
from tandem.simulator import TandemAoISimulatorV3


class RecordingIntendedPolicy:
    def __init__(self, actions):
        self.actions = tuple(actions)
        self.calls = 0

    def sample_intended_actions(self, sim):
        action = self.actions[self.calls % len(self.actions)]
        self.calls += 1
        return action

    def decide(self, sim):
        raise AssertionError("The legacy decide path must not be called.")


class LegacyEmptyStage2Policy:
    def __init__(self):
        self.calls = 0

    def decide(self, sim):
        self.calls += 1
        return -1, 0


def _sim(*, N=2, L=3, p=None, mu=1.0, seed=0):
    if p is None:
        p = np.ones(N)
    return TandemAoISimulatorV3(N, L, p, mu, np.ones(N), seed=seed)


@pytest.mark.parametrize(
    "gamma",
    [
        1.0,
        [0.5, 0.5],
        np.ones((2, 2, 2)) / 8.0,
        np.ones((2, 3)) / 6.0,
        np.ones((1, 1)),
    ],
)
def test_joint_gamma_rejects_invalid_dimensions_and_shape(gamma):
    with pytest.raises(ValueError, match="square shape"):
        JointGammaSRPV3(gamma)


@pytest.mark.parametrize("bad_value", [-0.1, np.nan, np.inf, -np.inf])
def test_joint_gamma_rejects_negative_or_nonfinite_entries(bad_value):
    gamma = np.array([[0.4, 0.1], [0.2, 0.3]])
    gamma[1, 0] = bad_value
    with pytest.raises(ValueError):
        JointGammaSRPV3(gamma)


@pytest.mark.parametrize("total", [0.9, 1.1])
def test_joint_gamma_rejects_materially_invalid_total_mass(total):
    gamma = np.zeros((2, 2))
    gamma[0, 0] = total
    with pytest.raises(ValueError, match="total mass"):
        JointGammaSRPV3(gamma)


def test_joint_gamma_accepts_machine_scale_mass_error_without_repair():
    gamma = np.array([[0.4, 0.1], [0.2, 0.3]])
    gamma[0, 0] += 0.5 * joint_gamma_mass_tolerance(gamma.size)

    policy = JointGammaSRPV3(gamma)

    np.testing.assert_array_equal(policy.gamma, gamma)
    np.testing.assert_array_equal(policy.alpha_gamma, gamma.sum(axis=1))
    np.testing.assert_array_equal(policy.beta_gamma, gamma.sum(axis=0))
    np.testing.assert_array_equal(policy._sampling_prob, gamma.ravel())


@pytest.mark.parametrize("mass_error", [5e-11, -5e-11])
def test_joint_gamma_rejects_nonstochastic_machine_visible_mass_error(mass_error):
    gamma = np.array([[0.4, 0.1], [0.2, 0.3]])
    gamma[0, 0] += mass_error

    with pytest.raises(ValueError, match="total mass"):
        JointGammaSRPV3(gamma)


def test_joint_gamma_preserves_exact_supplied_law_entry_by_entry():
    gamma = np.array(
        [
            [0.05, 0.10, 0.05],
            [0.15, 0.20, 0.05],
            [0.10, 0.05, 0.25],
        ]
    )

    policy = JointGammaSRPV3(gamma)

    np.testing.assert_array_equal(policy.gamma, gamma)
    np.testing.assert_array_equal(policy.alpha_gamma, gamma.sum(axis=1))
    np.testing.assert_array_equal(policy.beta_gamma, gamma.sum(axis=0))
    np.testing.assert_array_equal(policy._sampling_prob, gamma.ravel())


def test_joint_gamma_dummy_only_and_copy_exposure():
    gamma = np.array([[1.0, 0.0], [0.0, 0.0]])
    policy = JointGammaSRPV3(gamma)
    exposed = policy.gamma
    exposed[0, 0] = 0.0

    np.testing.assert_array_equal(policy.gamma, gamma)
    np.testing.assert_array_equal(policy.alpha_gamma, [1.0, 0.0])
    np.testing.assert_array_equal(policy.beta_gamma, [1.0, 0.0])
    assert policy.sample_intended_actions(_sim(N=1)) == (-1, -1)


def test_joint_gamma_row_and_column_marginals():
    gamma = np.array(
        [
            [0.05, 0.10, 0.05],
            [0.15, 0.20, 0.05],
            [0.10, 0.05, 0.25],
        ]
    )
    policy = JointGammaSRPV3(gamma)

    np.testing.assert_allclose(policy.alpha_gamma, gamma.sum(axis=1))
    np.testing.assert_allclose(policy.beta_gamma, gamma.sum(axis=0))


def test_joint_gamma_rejects_simulator_dimension_mismatch_before_rng_draw():
    policy = JointGammaSRPV3(np.full((3, 3), 1.0 / 9.0))
    sim = _sim(N=1, seed=19)
    joint_rng_before = copy.deepcopy(sim.rng_policy_joint_srp.bit_generator.state)

    with pytest.raises(ValueError, match="gamma describes N=2.*simulator has N=1"):
        policy.sample_intended_actions(sim)

    assert sim.rng_policy_joint_srp.bit_generator.state == joint_rng_before


@pytest.mark.parametrize(
    "alpha,beta",
    [
        ([-0.1, 0.2], [0.2, 0.3]),
        ([np.nan, 0.2], [0.2, 0.3]),
        ([0.8, 0.3], [0.2, 0.3]),
        ([0.2, 0.3], [0.8, 0.3]),
        ([0.2], [0.2, 0.3]),
        ([[0.2, 0.3]], [0.2, 0.3]),
    ],
)
def test_product_form_rejects_invalid_real_source_probabilities(alpha, beta):
    with pytest.raises(ValueError):
        ProductFormSRPV3(alpha, beta)


def test_product_form_rejects_slightly_over_one_inputs_without_rescaling():
    floating_overshoot = np.finfo(float).eps

    with pytest.raises(ValueError, match="alpha probabilities cannot sum above one"):
        ProductFormSRPV3([1.0, floating_overshoot], [0.2, 0.3])
    with pytest.raises(ValueError, match="beta probabilities cannot sum above one"):
        ProductFormSRPV3([0.2, 0.3], [1.0, floating_overshoot])


def test_product_form_constructs_dummy_mass_outer_product_and_marginals():
    alpha = np.array([0.20, 0.30])
    beta = np.array([0.40, 0.10])
    alpha_dummy = 1.0 - float(alpha.sum())
    beta_dummy = 1.0 - float(beta.sum())
    alpha_augmented = np.concatenate(([alpha_dummy], alpha))
    beta_augmented = np.concatenate(([beta_dummy], beta))
    expected_gamma = np.outer(alpha_augmented, beta_augmented)

    policy = ProductFormSRPV3(alpha, beta)

    np.testing.assert_array_equal(policy.alpha, alpha)
    np.testing.assert_array_equal(policy.beta, beta)
    np.testing.assert_array_equal(policy.gamma, expected_gamma)
    np.testing.assert_array_equal(policy._sampling_prob, expected_gamma.ravel())
    assert float(policy.gamma.sum()) == pytest.approx(1.0)
    assert policy.alpha_gamma[0] == pytest.approx(alpha_dummy)
    assert policy.beta_gamma[0] == pytest.approx(beta_dummy)
    np.testing.assert_allclose(policy.alpha_gamma, alpha_augmented)
    np.testing.assert_allclose(policy.beta_gamma, beta_augmented)
    assert "Restricted product-form" in policy.name

    built = build_fixed_upstream_stage2_srp_policy_v3(alpha, beta)
    assert isinstance(built, ProductFormSRPV3)
    np.testing.assert_array_equal(built.gamma, expected_gamma)


def test_product_form_exposed_probability_arrays_are_mutation_safe_copies():
    policy = ProductFormSRPV3([0.20, 0.30], [0.40, 0.10])
    expected_gamma = policy.gamma
    expected_alpha_gamma = policy.alpha_gamma
    expected_beta_gamma = policy.beta_gamma
    expected_alpha = policy.alpha
    expected_beta = policy.beta

    exposed_arrays = (
        policy.gamma,
        policy.alpha_gamma,
        policy.beta_gamma,
        policy.alpha,
        policy.beta,
    )
    for exposed in exposed_arrays:
        exposed[...] = -1.0

    np.testing.assert_array_equal(policy.gamma, expected_gamma)
    np.testing.assert_array_equal(policy.alpha_gamma, expected_alpha_gamma)
    np.testing.assert_array_equal(policy.beta_gamma, expected_beta_gamma)
    np.testing.assert_array_equal(policy.alpha, expected_alpha)
    np.testing.assert_array_equal(policy.beta, expected_beta)


def test_intended_policy_is_called_exactly_once_per_physical_slot():
    K = 37
    policy = RecordingIntendedPolicy([(-1, -1)])
    result = _sim().run(policy, K=K, warmup=0)

    assert policy.calls == K
    assert int(result["intended_joint_pair_counts"].sum()) == K
    assert result["intended_joint_pair_counts"][0, 0] == K


def test_post_warmup_intended_counts_and_frequency_denominator_use_measured_window():
    K, warmup = 53, 11
    gamma = np.array([[0.4, 0.1], [0.2, 0.3]])
    result = _sim(N=1, L=2, p=[0.8], mu=0.6, seed=31).run(
        JointGammaSRPV3(gamma),
        K=K,
        warmup=warmup,
    )
    pair_counts = result["intended_joint_pair_counts"]

    assert int(pair_counts.sum()) == K - warmup
    np.testing.assert_array_equal(
        result["empirical_joint_frequencies"],
        pair_counts / (K - warmup),
    )


def test_intended_pair_is_sampled_when_both_resources_are_busy():
    sim = _sim(N=2, L=4, mu=0.5)
    sim.B, sim.rBS = 0, 3
    sim.J, sim.ZS = 1, float(sim.L)
    sim._service_uniform = lambda: 1.0
    policy = RecordingIntendedPolicy([(1, 0)])

    sim.step(policy)

    assert policy.calls == 1
    assert sim.intended_joint_pair_counts[2, 1] == 1
    assert sim.bs_intended_source_busy_suppression_count == 1
    assert sim.es_intended_source_busy_suppression_count == 1


def test_busy_bs_suppresses_only_bs_and_es_still_starts_service():
    sim = _sim(N=2, L=3, mu=1.0)
    sim.B, sim.rBS = 0, 2
    sim.V[1] = True
    policy = RecordingIntendedPolicy([(0, 1)])

    sim.step(policy)

    assert sim.bs_intended_source_busy_suppression_count == 1
    assert int(sim.total["attempts"].sum()) == 0
    assert sim.total["starts"][1] == 1


def test_busy_es_suppresses_only_es_and_bs_still_attempts_gate():
    sim = _sim(N=2, L=3, p=np.ones(2), mu=0.5)
    sim.J, sim.ZS = 1, float(sim.L)
    sim._service_uniform = lambda: 1.0
    policy = RecordingIntendedPolicy([(0, 1)])

    sim.step(policy)

    assert sim.es_intended_source_busy_suppression_count == 1
    assert sim.total["attempts"][0] == 1
    assert int(sim.total["starts"].sum()) == 0


def test_busy_es_consumes_one_physical_draw_and_services_old_inflight_packet():
    sim = _sim(N=2, L=3, mu=0.5)
    sim.J, sim.ZS = 1, float(sim.L)
    policy = RecordingIntendedPolicy([(-1, 0)])
    service_draw_calls = 0

    def completing_service_draw():
        nonlocal service_draw_calls
        service_draw_calls += 1
        return 0.0

    sim._service_uniform = completing_service_draw
    sim.step(policy)

    assert service_draw_calls == 1
    assert sim.es_intended_source_busy_suppression_count == 1
    assert int(sim.total["starts"].sum()) == 0
    np.testing.assert_array_equal(sim.total["completions"], [0, 1])
    assert sim.J == -1
    assert sim.ZS == 0.0
    assert sim.h[1] == sim.L + 2.0


def test_empty_voq_selection_wastes_slot_without_service_draw_or_resampling():
    sim = _sim(N=2, L=3, mu=0.5)
    sim.V[1] = True
    policy = RecordingIntendedPolicy([(-1, 0)])
    service_rng_before = copy.deepcopy(sim._rng_service.bit_generator.state)

    def forbidden_service_draw():
        raise AssertionError("Empty-VOQ selection consumed service randomness.")

    sim._service_uniform = forbidden_service_draw
    sim.step(policy)

    assert policy.calls == 1
    assert sim.J == -1
    assert sim.ZS == 0.0
    assert int(sim.total["starts"].sum()) == 0
    assert bool(sim.V[1])
    np.testing.assert_array_equal(sim.empty_voq_es_waste_count_by_source, [1, 0])
    assert sim._rng_service.bit_generator.state == service_rng_before


def test_legacy_decide_empty_voq_selection_uses_physical_waste_semantics():
    sim = _sim(N=2, L=3, mu=0.5)
    sim.V[1] = True
    policy = LegacyEmptyStage2Policy()
    service_rng_before = copy.deepcopy(sim._rng_service.bit_generator.state)

    def forbidden_service_draw():
        raise AssertionError("Legacy empty-VOQ selection consumed service randomness.")

    sim._service_uniform = forbidden_service_draw
    sim.step(policy)

    assert policy.calls == 1
    assert sim.J == -1
    assert sim.ZS == 0.0
    assert int(sim.total["starts"].sum()) == 0
    assert bool(sim.V[1])
    np.testing.assert_array_equal(sim.empty_voq_es_waste_count_by_source, [1, 0])
    assert sim._rng_service.bit_generator.state == service_rng_before


def test_empty_voq_waste_diagnostics_are_post_warmup_and_not_service_starts():
    gamma = np.zeros((2, 2))
    gamma[0, 1] = 1.0
    result = _sim(N=1).run(JointGammaSRPV3(gamma), K=9, warmup=2)

    np.testing.assert_array_equal(result["empty_voq_es_waste_count_by_source"], [7])
    assert result["total_empty_voq_es_waste_count"] == 7
    np.testing.assert_array_equal(result["realized_es_service_start_counts"], [0])


@pytest.mark.parametrize(
    "intended,expected_attempts,expected_starts",
    [
        ((-1, -1), 0, 0),
        ((-1, 0), 0, 1),
        ((0, -1), 1, 0),
    ],
)
def test_dummy_action_combinations(intended, expected_attempts, expected_starts):
    gamma = np.zeros((2, 2))
    gamma[intended[0] + 1, intended[1] + 1] = 1.0
    sim = _sim(N=1, L=1, p=[1.0], mu=1.0)
    if intended[1] == 0:
        sim.V[0] = True

    sim.step(JointGammaSRPV3(gamma))

    assert int(sim.total["attempts"].sum()) == expected_attempts
    assert int(sim.total["starts"].sum()) == expected_starts
    assert sim.intended_joint_pair_counts[intended[0] + 1, intended[1] + 1] == 1


def test_empirical_intended_joint_law_and_marginals_converge_to_gamma():
    gamma = np.array(
        [
            [0.08, 0.04, 0.03],
            [0.05, 0.25, 0.10],
            [0.02, 0.13, 0.30],
        ]
    )
    result = _sim(N=2, L=2, p=[0.8, 0.5], mu=0.4, seed=123).run(
        JointGammaSRPV3(gamma),
        K=50_000,
        warmup=0,
    )

    assert int(result["intended_joint_pair_counts"].sum()) == 50_000
    np.testing.assert_allclose(result["empirical_joint_frequencies"], gamma, atol=0.008)
    np.testing.assert_allclose(result["empirical_bs_marginal"], gamma.sum(axis=1), atol=0.008)
    np.testing.assert_allclose(result["empirical_es_marginal"], gamma.sum(axis=0), atol=0.008)
    assert result["intended_bs_dummy_count"] == int(
        result["intended_joint_pair_counts"][0, :].sum()
    )
    assert result["intended_es_dummy_count"] == int(
        result["intended_joint_pair_counts"][:, 0].sum()
    )


def test_joint_srp_rng_resets_reproducibly_without_consuming_legacy_policy_rngs():
    gamma = np.full((3, 3), 1.0 / 9.0)
    policy = JointGammaSRPV3(gamma)
    sim = _sim(N=2, seed=91)
    bs_before = copy.deepcopy(sim.rng_policy_bs.bit_generator.state)
    es_before = copy.deepcopy(sim.rng_policy_es.bit_generator.state)
    first = [policy.sample_intended_actions(sim) for _ in range(25)]

    assert sim.rng_policy_bs.bit_generator.state == bs_before
    assert sim.rng_policy_es.bit_generator.state == es_before
    sim.reset()
    second = [policy.sample_intended_actions(sim) for _ in range(25)]
    assert first == second


def test_empirical_stage1_voq_refresh_rates_match_joint_gamma_formula():
    L = 3
    p = np.array([0.85, 0.45])
    gamma = np.array(
        [
            [0.03, 0.04, 0.03],
            [0.08, 0.22, 0.10],
            [0.09, 0.14, 0.27],
        ]
    )
    policy = JointGammaSRPV3(gamma)
    result = _sim(N=2, L=L, p=p, mu=0.4, seed=777).run(
        policy,
        K=120_000,
        warmup=5_000,
    )
    alpha_real = policy.alpha_gamma[1:]
    predicted = alpha_real * p / (1.0 + (L - 1.0) * float(alpha_real @ p))

    np.testing.assert_allclose(result["VOQ_arrival_rate"], predicted, atol=0.002)


LEGACY_TRAJECTORY_HASHES_AT_818D2D0 = {
    "Greedy": "dba28a143704f64a593d71e83a388f84aa17522b1e29a336fdbf38c0707222e1",
    "Joint FGMW": "939569dfe6eccb211e02efbd61388e700bb7510a782caef6f253e6e2c1d35964",
    "Downstream-Aware MW": "4ce8da1f82d0333f955a6d7887afccef4ca6b1073709e20fbdfb2cb3b13553ed",
    "SRP-tandem-LB": "b669125eaea0ae109d46f49e46a124be5b031047137b15e277407faf4bfa6fac",
}


def _legacy_trajectory_hash(policy, *, N, L, p, mu, w, seed, K):
    sim = TandemAoISimulatorV3(N, L, p, mu, w, seed=seed)
    sim.reset(horizon=K)
    if hasattr(policy, "reset"):
        policy.reset()
    digest = hashlib.sha256()
    for _ in range(K):
        sim.step(policy)
        for array in (sim.h, sim.Aq, sim.V):
            digest.update(np.ascontiguousarray(array).tobytes())
        digest.update(np.asarray([sim.B, sim.rBS, sim.J], dtype=np.int64).tobytes())
        digest.update(np.asarray([sim.ZS], dtype=np.float64).tobytes())
        for event_name in sim._EVENT_NAMES:
            digest.update(np.ascontiguousarray(sim.total[event_name]).tobytes())
    return digest.hexdigest()


def test_legacy_policy_trajectories_match_prechange_main_references():
    N, L, mu = 4, 3, 0.37
    p = np.array([0.91, 0.68, 0.43, 0.22])
    w = np.array([1.0, 1.7, 3.2, 5.1])
    policies, params = build_policies_v3(N, L, p, mu, w)
    policies["SRP-tandem-LB"] = build_srp_tandem_lb_policy_v3(
        N, L, p, mu, w, params["joint"]
    )

    observed = {
        name: _legacy_trajectory_hash(
            policies[name],
            N=N,
            L=L,
            p=p,
            mu=mu,
            w=w,
            seed=24680,
            K=600,
        )
        for name in LEGACY_TRAJECTORY_HASHES_AT_818D2D0
    }

    assert observed == LEGACY_TRAJECTORY_HASHES_AT_818D2D0
