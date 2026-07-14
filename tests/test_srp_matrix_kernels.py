from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy import sparse

import tandem.srp_matrix as srp_matrix
from tandem.policies import JointGammaSRPV3, joint_gamma_mass_tolerance
from tandem.simulator import TandemAoISimulatorV3
from tandem.srp_matrix import (
    BackgroundState,
    EventKernels,
    TransitionBranch,
    build_action_conditioned_event_kernels,
    build_action_kernel_cache,
    clear_srp_matrix_caches,
    decompose_reachable_graph,
    enumerate_background_states,
    is_valid_background_state,
    iter_action_conditioned_branches,
    mix_gamma_event_kernels,
    validate_event_kernels,
    validate_gamma_exact,
)


class FixedIntendedPolicy:
    def __init__(self, intended_bs: int, intended_es: int):
        self.action = (
            -1 if intended_bs == 0 else intended_bs - 1,
            -1 if intended_es == 0 else intended_es - 1,
        )
        self.calls = 0

    def sample_intended_actions(self, sim):
        self.calls += 1
        return self.action


def _matrix_max_abs(matrix: sparse.spmatrix) -> float:
    matrix = matrix.tocsr()
    return float(np.max(np.abs(matrix.data))) if matrix.nnz else 0.0


def _assert_sparse_allclose(left, right, *, atol=1e-13):
    assert left.shape == right.shape
    assert _matrix_max_abs(left - right) <= atol


def _event_matrix_map(events: EventKernels):
    matrices = {"P": events.P, "C": events.C}
    for name in (
        "refresh",
        "no_refresh",
        "delivery",
        "no_delivery",
        "G",
        "D_old",
        "D_new",
        "empty_waste",
    ):
        for source, matrix in enumerate(getattr(events, name)):
            matrices[f"{name}[{source}]"] = matrix
    return matrices


def _branch_event_matrix(cache, action, predicate):
    entries = []
    for row, branches in enumerate(action.branches_by_state):
        for branch in branches:
            if predicate(branch):
                entries.append(
                    (row, cache.state_space.index_of(branch.next_state), branch.probability)
                )
    shape = (len(cache.state_space), len(cache.state_space))
    if not entries:
        return sparse.csr_matrix(shape, dtype=float)
    rows, columns, values = zip(*entries)
    result = sparse.coo_matrix((values, (rows, columns)), shape=shape).tocsr()
    result.sum_duplicates()
    result.eliminate_zeros()
    return result


def _branch_key(branch: TransitionBranch):
    return (
        branch.next_state,
        branch.refresh_source,
        branch.delivery_source,
        branch.service_start_source,
        branch.removed_source,
        branch.empty_selection_source,
        branch.old_service_survival,
        branch.new_service_survival_source,
        branch.old_delivery_source,
        branch.new_delivery_source,
    )


def _single_event_source(counter: np.ndarray) -> int | None:
    sources = np.flatnonzero(counter)
    assert len(sources) <= 1
    return None if not len(sources) else int(sources[0])


def _set_background_state(sim: TandemAoISimulatorV3, state: BackgroundState) -> None:
    sim.B, sim.rBS = state.B, state.rBS
    sim.V[:] = [bool(state.V_mask & (1 << source)) for source in range(sim.N)]
    sim.J = state.J
    sim.ZS = 0.0 if state.J == -1 else float(sim.L)
    sim.Aq[:] = float(sim.L)
    sim.h[:] = float(sim.L + 1)


def _forced_outcomes(state, intended_bs, intended_es, p, mu):
    gate_active = state.B == -1 and intended_bs != 0
    if not gate_active:
        gate_outcomes = ((None, 1.0),)
    else:
        gate_probability = float(p[intended_bs - 1])
        gate_outcomes = [(0.0, gate_probability)]
        if gate_probability < 1.0:
            gate_outcomes.append((1.0, 1.0 - gate_probability))

    service_active = state.J != -1 or (
        state.J == -1
        and intended_es != 0
        and bool(state.V_mask & (1 << (intended_es - 1)))
    )
    if not service_active:
        service_outcomes = ((None, 1.0),)
    else:
        service_outcomes = [(0.0, float(mu))]
        if mu < 1.0:
            service_outcomes.append((1.0, 1.0 - float(mu)))
    return gate_active, service_active, product(gate_outcomes, service_outcomes)


def _simulator_branch_distribution(state, intended_bs, intended_es, *, N, L, p, mu):
    gate_active, service_active, outcomes = _forced_outcomes(
        state, intended_bs, intended_es, p, mu
    )
    observed = defaultdict(float)
    for (gate_value, gate_probability), (service_value, service_probability) in outcomes:
        sim = TandemAoISimulatorV3(N, L, p, mu, np.ones(N), seed=987)
        _set_background_state(sim, state)
        sim.assert_state_invariants()
        gate_calls: list[int] = []
        service_calls = 0

        def forced_gate(source):
            gate_calls.append(source)
            assert gate_value is not None
            return gate_value

        def forced_service():
            nonlocal service_calls
            service_calls += 1
            assert service_value is not None
            return service_value

        sim._gate_uniform = forced_gate
        sim._service_uniform = forced_service
        policy = FixedIntendedPolicy(intended_bs, intended_es)
        sim.step(policy)
        sim.assert_state_invariants()

        assert policy.calls == 1
        assert len(gate_calls) == int(gate_active)
        if gate_active:
            assert gate_calls == [intended_bs - 1]
        assert service_calls == int(service_active)

        refresh = _single_event_source(sim.total["arrivals"])
        delivery = _single_event_source(sim.total["completions"])
        service_start = _single_event_source(sim.total["starts"])
        empty_selection = _single_event_source(sim.empty_voq_es_waste_count_by_source)
        next_mask = sum(int(occupied) << source for source, occupied in enumerate(sim.V))
        next_state = BackgroundState(sim.B, sim.rBS, next_mask, sim.J)
        old_survival = state.J != -1 and delivery is None
        new_survival = (
            service_start if state.J == -1 and service_start is not None and delivery is None else None
        )
        old_delivery = delivery if state.J != -1 else None
        new_delivery = delivery if state.J == -1 and service_start is not None else None
        key = (
            next_state,
            refresh,
            delivery,
            service_start,
            service_start,
            empty_selection,
            old_survival,
            new_survival,
            old_delivery,
            new_delivery,
        )
        observed[key] += gate_probability * service_probability
    return dict(observed)


@pytest.mark.parametrize(
    "N,L,expected",
    [
        (1, 1, 4),
        (1, 2, 8),
        (1, 3, 12),
        (1, 5, 20),
        (2, 1, 12),
        (2, 2, 36),
        (2, 3, 60),
        (2, 5, 108),
        (3, 1, 32),
        (3, 2, 128),
        (3, 3, 224),
        (3, 5, 416),
        (4, 1, 80),
        (4, 2, 400),
        (4, 3, 720),
        (4, 5, 1360),
    ],
)
def test_structural_state_count_formula(N, L, expected):
    state_space = enumerate_background_states(N, L)

    assert len(state_space) == expected
    assert len(state_space) == (1 + N * (L - 1)) * (2**N) * (N + 1)


@pytest.mark.parametrize("N,L", [(1, 1), (2, 3), (3, 2)])
def test_state_order_is_deterministic_and_index_roundtrip_is_exact(N, L):
    first = enumerate_background_states(N, L)
    second = enumerate_background_states(N, L)

    assert first.states == second.states
    assert first is second
    assert len(set(first.states)) == len(first)
    for index, state in enumerate(first.states):
        assert first.index_of(state) == index
        assert is_valid_background_state(state, N=N, L=L)


def test_structural_state_consistency_rules_and_simultaneous_copies():
    state_space = enumerate_background_states(2, 3)
    triple_copy = BackgroundState(B=0, rBS=2, V_mask=0b01, J=0)

    assert triple_copy in state_space.state_to_index
    assert is_valid_background_state(triple_copy, N=2, L=3)
    assert not is_valid_background_state(BackgroundState(-1, 1, 0, -1), N=2, L=3)
    assert not is_valid_background_state(BackgroundState(0, 0, 0, -1), N=2, L=3)
    assert not is_valid_background_state(BackgroundState(0, 3, 0, -1), N=2, L=3)
    assert not is_valid_background_state(BackgroundState(-1, 0, 4, -1), N=2, L=3)
    assert not is_valid_background_state(BackgroundState(-1, 0, 0, 2), N=2, L=3)
    assert not is_valid_background_state(BackgroundState(0.0, 1, 0, -1), N=2, L=3)
    assert not is_valid_background_state(BackgroundState(-1, 0, False, -1), N=2, L=3)
    assert all(state.B == -1 for state in enumerate_background_states(2, 1).states)


def _assert_branch_consistency(branch, state, N, L):
    assert branch.probability >= 0.0
    assert is_valid_background_state(branch.next_state, N=N, L=L)
    assert branch.service_start_source == branch.removed_source
    assert not (branch.old_delivery_source is not None and branch.new_delivery_source is not None)
    classified_delivery = (
        branch.old_delivery_source
        if branch.old_delivery_source is not None
        else branch.new_delivery_source
    )
    assert branch.delivery_source == classified_delivery
    assert not (
        branch.old_service_survival
        and branch.new_service_survival_source is not None
    )
    if branch.empty_selection_source is not None:
        assert branch.service_start_source is None
        assert branch.delivery_source is None or state.J != -1
    if branch.old_service_survival:
        assert state.J != -1
        assert branch.next_state.J == state.J
        assert branch.delivery_source is None
    if branch.new_service_survival_source is not None:
        assert state.J == -1
        assert branch.service_start_source == branch.new_service_survival_source
        assert branch.next_state.J == branch.new_service_survival_source
        assert branch.delivery_source is None
    if branch.old_delivery_source is not None:
        assert state.J == branch.old_delivery_source
        assert branch.service_start_source is None
        assert branch.next_state.J == -1
    if branch.new_delivery_source is not None:
        assert state.J == -1
        assert branch.service_start_source == branch.new_delivery_source
        assert branch.next_state.J == -1
    if branch.refresh_source is not None:
        assert branch.next_state.V_mask & (1 << branch.refresh_source)
    if branch.removed_source is not None and branch.removed_source != branch.refresh_source:
        assert not branch.next_state.V_mask & (1 << branch.removed_source)


@pytest.mark.parametrize(
    "N,L,p,mu",
    [
        (1, 1, [0.4], 0.6),
        (1, 2, [0.4], 0.6),
        (1, 3, [0.4], 0.6),
        (2, 1, [0.35, 0.8], 0.6),
        (2, 2, [0.35, 0.8], 0.6),
        (2, 3, [0.35, 0.8], 0.6),
    ],
)
def test_all_small_action_conditioned_branch_distributions(N, L, p, mu):
    for state in enumerate_background_states(N, L).states:
        for intended_bs in range(N + 1):
            for intended_es in range(N + 1):
                branches = tuple(
                    iter_action_conditioned_branches(
                        state,
                        intended_bs,
                        intended_es,
                        N=N,
                        L=L,
                        p=p,
                        mu=mu,
                    )
                )
                assert branches
                assert sum(branch.probability for branch in branches) == pytest.approx(
                    1.0, abs=2e-15
                )
                assert len({_branch_key(branch) for branch in branches}) == len(branches)
                for branch in branches:
                    srp_matrix._validate_transition_branch(
                        branch,
                        state,
                        intended_bs,
                        intended_es,
                        N=N,
                        L=L,
                        p=p,
                        mu=mu,
                    )
                    _assert_branch_consistency(branch, state, N, L)


def test_transition_branch_validator_rejects_inconsistent_event_labels():
    state = BackgroundState(B=-1, rBS=0, V_mask=1, J=-1)
    branch = tuple(
        iter_action_conditioned_branches(
            state, 0, 1, N=1, L=2, p=[0.7], mu=0.4
        )
    )[0]
    corruptions = (
        replace(branch, removed_source=None),
        replace(branch, service_start_source=0.5, removed_source=0.5),
        replace(branch, empty_selection_source=0),
        replace(branch, old_delivery_source=0),
        replace(branch, new_delivery_source=None, delivery_source=None),
        replace(branch, next_state=replace(branch.next_state, V_mask=1)),
    )

    for corrupted in corruptions:
        with pytest.raises(AssertionError):
            srp_matrix._validate_transition_branch(
                corrupted,
                state,
                0,
                1,
                N=1,
                L=2,
                p=[0.7],
                mu=0.4,
            )


@pytest.mark.parametrize(
    "N,L,p,mu",
    [
        (1, 1, [0.4], 0.6),
        (1, 2, [0.4], 0.6),
        (1, 3, [0.4], 0.6),
        (2, 1, [0.35, 0.8], 0.6),
        (2, 2, [0.35, 0.8], 0.6),
        (2, 3, [0.35, 0.8], 0.6),
        (2, 2, [1.0, 0.45], 1.0),
    ],
)
def test_exhaustive_forced_simulator_parity(N, L, p, mu):
    """Compare every positive physical outcome, including RNG call counts."""

    for state in enumerate_background_states(N, L).states:
        for intended_bs in range(N + 1):
            for intended_es in range(N + 1):
                generated = {
                    _branch_key(branch): branch.probability
                    for branch in iter_action_conditioned_branches(
                        state,
                        intended_bs,
                        intended_es,
                        N=N,
                        L=L,
                        p=p,
                        mu=mu,
                    )
                }
                observed = _simulator_branch_distribution(
                    state,
                    intended_bs,
                    intended_es,
                    N=N,
                    L=L,
                    p=p,
                    mu=mu,
                )
                assert generated.keys() == observed.keys()
                for key in generated:
                    assert generated[key] == pytest.approx(observed[key], abs=2e-15)


def test_l1_immediate_refresh_same_source_drain_refill_and_empty_then_refresh():
    occupied = BackgroundState(B=-1, rBS=0, V_mask=1, J=-1)
    occupied_branches = tuple(
        iter_action_conditioned_branches(
            occupied, 1, 1, N=1, L=1, p=[1.0], mu=1.0
        )
    )
    assert len(occupied_branches) == 1
    drain_refill = occupied_branches[0]
    assert drain_refill.refresh_source == 0
    assert drain_refill.removed_source == 0
    assert drain_refill.service_start_source == 0
    assert drain_refill.new_delivery_source == 0
    assert drain_refill.next_state.V_mask == 1

    empty = BackgroundState(B=-1, rBS=0, V_mask=0, J=-1)
    empty_branch = tuple(
        iter_action_conditioned_branches(
            empty, 1, 1, N=1, L=1, p=[1.0], mu=1.0
        )
    )[0]
    assert empty_branch.empty_selection_source == 0
    assert empty_branch.service_start_source is None
    assert empty_branch.delivery_source is None
    assert empty_branch.refresh_source == 0
    assert empty_branch.next_state.V_mask == 1


def test_locked_refresh_overwrites_occupied_voq_and_busy_service_ignores_es_action():
    state = BackgroundState(B=0, rBS=1, V_mask=1, J=0)
    dummy_es = tuple(
        iter_action_conditioned_branches(
            state, 0, 0, N=1, L=2, p=[0.7], mu=0.4
        )
    )
    source_es = tuple(
        iter_action_conditioned_branches(
            state, 1, 1, N=1, L=2, p=[0.7], mu=0.4
        )
    )

    assert dummy_es == source_es
    assert all(branch.refresh_source == 0 for branch in dummy_es)
    assert all(branch.next_state.V_mask == 1 for branch in dummy_es)
    assert any(branch.old_service_survival for branch in dummy_es)
    assert any(branch.old_delivery_source == 0 for branch in dummy_es)


@pytest.mark.parametrize(
    "N,L,p,mu",
    [
        (1, 1, [0.4], 0.6),
        (1, 3, [0.4], 0.6),
        (2, 1, [0.35, 0.8], 0.6),
        (2, 3, [0.35, 0.8], 0.6),
    ],
)
def test_action_conditioned_event_kernels_and_partitions(N, L, p, mu):
    cache = build_action_kernel_cache(N, L, p, mu)
    expected_pairs = (N + 1) ** 2

    assert cache.number_of_intended_pairs == expected_pairs
    assert len(cache.action_branches) == expected_pairs
    assert build_action_kernel_cache(N, L, p, mu) is cache
    for action in cache.action_branches:
        events = build_action_conditioned_event_kernels(
            cache, action.intended_bs, action.intended_es
        )
        diagnostics = validate_event_kernels(events)
        assert diagnostics.row_sum_residual <= 2e-15
        assert diagnostics.refresh_partition_residual <= 2e-15
        assert diagnostics.delivery_partition_residual <= 2e-15
        assert diagnostics.delivery_split_residual <= 2e-15
        assert diagnostics.minimum_entry >= -2e-15
        assert diagnostics.maximum_event_excess <= 2e-15


def test_mixed_event_kernels_and_partitions():
    cache = build_action_kernel_cache(2, 3, [0.7, 0.4], 0.55)
    gamma = np.array(
        [
            [0.08, 0.03, 0.04],
            [0.06, 0.24, 0.10],
            [0.09, 0.11, 0.25],
        ]
    )
    mixed = mix_gamma_event_kernels(cache, gamma)
    diagnostics = validate_event_kernels(mixed.events)

    np.testing.assert_array_equal(mixed.gamma, gamma)
    assert diagnostics.row_sum_residual <= 5e-15
    assert diagnostics.refresh_partition_residual <= 5e-15
    assert diagnostics.delivery_partition_residual <= 5e-15
    assert diagnostics.delivery_split_residual <= 5e-15
    assert diagnostics.minimum_entry >= -5e-15
    assert diagnostics.maximum_event_excess <= 5e-15


def test_action_conditioned_matrices_are_fresh_and_cannot_corrupt_cache():
    clear_srp_matrix_caches()
    cache = build_action_kernel_cache(1, 2, [0.7], 0.4)
    first = build_action_conditioned_event_kernels(cache, 1, 1)
    expected = first.P.copy()
    first.P.data[:] = -123.0

    second = build_action_conditioned_event_kernels(cache, 1, 1)

    _assert_sparse_allclose(second.P, expected, atol=0.0)
    assert first.P is not second.P


def test_gamma_mixed_matrices_are_fresh_and_cannot_corrupt_cache():
    clear_srp_matrix_caches()
    cache = build_action_kernel_cache(1, 2, [0.7], 0.4)
    gamma = np.array([[0.4, 0.1], [0.2, 0.3]])
    first = mix_gamma_event_kernels(cache, gamma)
    expected = first.events.P.copy()
    first.events.P.data[:] = -123.0

    second = mix_gamma_event_kernels(cache, gamma)

    _assert_sparse_allclose(second.events.P, expected, atol=0.0)
    assert first.events.P is not second.events.P


def test_physical_branch_cache_reuse_distinct_keys_and_public_clear():
    clear_srp_matrix_caches()
    original = build_action_kernel_cache(1, 2, [0.7], 0.4)

    assert build_action_kernel_cache(1, 2, np.array([0.7]), 0.4) is original
    assert build_action_kernel_cache(1, 2, [0.6], 0.4) is not original
    assert build_action_kernel_cache(1, 2, [0.7], 0.5) is not original
    assert all(
        isinstance(branch, TransitionBranch)
        for action in original.action_branches
        for branches in action.branches_by_state
        for branch in branches
    )
    assert not any(
        sparse.issparse(value)
        for action in original.action_branches
        for value in vars(action).values()
    )

    clear_srp_matrix_caches()
    rebuilt = build_action_kernel_cache(1, 2, [0.7], 0.4)
    assert rebuilt is not original
    assert rebuilt.action_branches == original.action_branches


def test_direct_event_matrices_match_their_branch_labels():
    cache = build_action_kernel_cache(2, 2, [0.65, 0.45], 0.5)
    for action in cache.action_branches:
        events = build_action_conditioned_event_kernels(
            cache, action.intended_bs, action.intended_es
        )
        _assert_sparse_allclose(
            events.C,
            _branch_event_matrix(cache, action, lambda branch: branch.old_service_survival),
            atol=0.0,
        )
        for source in range(cache.N):
            _assert_sparse_allclose(
                events.G[source],
                _branch_event_matrix(
                    cache,
                    action,
                    lambda branch, source=source: (
                        branch.new_service_survival_source == source
                    ),
                ),
                atol=0.0,
            )
            _assert_sparse_allclose(
                events.D_old[source],
                _branch_event_matrix(
                    cache,
                    action,
                    lambda branch, source=source: branch.old_delivery_source == source,
                ),
                atol=0.0,
            )
            _assert_sparse_allclose(
                events.D_new[source],
                _branch_event_matrix(
                    cache,
                    action,
                    lambda branch, source=source: branch.new_delivery_source == source,
                ),
                atol=0.0,
            )
            _assert_sparse_allclose(
                events.empty_waste[source],
                _branch_event_matrix(
                    cache,
                    action,
                    lambda branch, source=source: branch.empty_selection_source == source,
                ),
                atol=0.0,
            )
            _assert_sparse_allclose(
                events.D_old[source] + events.D_new[source],
                events.delivery[source],
                atol=0.0,
            )


def test_all_event_kernels_are_nonnegative_and_contained_in_P():
    cache = build_action_kernel_cache(2, 3, [0.7, 0.4], 0.55)
    gamma = np.array(
        [[0.08, 0.03, 0.04], [0.06, 0.24, 0.10], [0.09, 0.11, 0.25]]
    )
    event_sets = [mix_gamma_event_kernels(cache, gamma).events]
    event_sets.extend(
        build_action_conditioned_event_kernels(
            cache, action.intended_bs, action.intended_es
        )
        for action in cache.action_branches
    )

    for events in event_sets:
        for name, matrix in _event_matrix_map(events).items():
            assert not matrix.nnz or float(matrix.data.min()) >= 0.0, name
            if name != "P":
                excess = (matrix - events.P).tocsr()
                assert (
                    not excess.nnz
                    or float(excess.data.max()) <= 8.0 * np.finfo(float).eps
                ), name


@pytest.mark.parametrize(
    "gamma",
    [
        np.ones((2, 3)) / 6.0,
        np.array([[0.5, -0.1], [0.2, 0.4]]),
        np.array([[np.nan, 0.0], [0.0, 1.0]]),
        np.array([[np.inf, 0.0], [0.0, 0.0]]),
        np.array([[0.8, 0.0], [0.0, 0.0]]),
        np.array([[1.2, 0.0], [0.0, 0.0]]),
    ],
)
def test_invalid_gamma_is_rejected_without_probability_repair(gamma):
    with pytest.raises(ValueError):
        validate_gamma_exact(gamma, N=1)


def test_gamma_with_machine_scale_mass_error_is_preserved_not_normalized():
    gamma = np.array([[0.4, 0.1], [0.2, 0.3]])
    gamma[0, 0] += 0.5 * joint_gamma_mass_tolerance(gamma.size)
    validated = validate_gamma_exact(gamma, N=1)
    mixed = mix_gamma_event_kernels(
        build_action_kernel_cache(1, 2, [0.7], 0.4), gamma
    )

    np.testing.assert_array_equal(validated, gamma)
    np.testing.assert_array_equal(mixed.gamma, gamma)
    row_sums = np.asarray(mixed.events.P.sum(axis=1)).ravel()
    np.testing.assert_allclose(
        row_sums,
        float(gamma.sum()),
        rtol=0.0,
        atol=2e-15,
    )
    assert float(np.max(np.abs(row_sums - 1.0))) <= joint_gamma_mass_tolerance(
        gamma.size
    )


@pytest.mark.parametrize("mass_error", [5e-11, -5e-11])
def test_policy_and_kernel_evaluator_both_reject_nonstochastic_mass(mass_error):
    gamma = np.array([[0.4, 0.1], [0.2, 0.3]])
    gamma[0, 0] += mass_error

    with pytest.raises(ValueError, match="total mass"):
        JointGammaSRPV3(gamma)
    with pytest.raises(ValueError, match="total mass"):
        validate_gamma_exact(gamma, N=1)


@pytest.mark.parametrize(
    "gamma",
    [
        np.array([[0.4, 0.1], [0.2, 0.3]]),
        np.array([[0.4, 0.1], [0.2, 0.3]])
        + np.array([[0.5 * joint_gamma_mass_tolerance(4), 0.0], [0.0, 0.0]]),
    ],
)
def test_policy_and_kernel_evaluator_share_acceptance_and_exact_entries(gamma):
    policy = JointGammaSRPV3(gamma)
    validated = validate_gamma_exact(gamma, N=1)

    np.testing.assert_array_equal(policy.gamma, gamma)
    np.testing.assert_array_equal(validated, gamma)


def test_invalid_gamma_is_rejected_before_kernel_construction(monkeypatch):
    cache = build_action_kernel_cache(1, 2, [0.7], 0.4)
    gamma = np.array([[0.4 + 5e-11, 0.1], [0.2, 0.3]])
    called = False

    def forbidden_kernel_construction(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("kernel construction must not be reached")

    monkeypatch.setattr(srp_matrix, "_build_event_kernels", forbidden_kernel_construction)
    with pytest.raises(ValueError, match="total mass"):
        mix_gamma_event_kernels(cache, gamma)
    assert not called


def test_gamma_mixture_is_exactly_affine_and_product_form_is_not_special_cased():
    cache = build_action_kernel_cache(2, 2, [0.65, 0.45], 0.5)
    gamma_a = np.zeros((3, 3))
    gamma_a[0, 0] = 1.0
    gamma_b = np.zeros((3, 3))
    gamma_b[1, 2] = 0.35
    gamma_b[2, 1] = 0.65
    theta = 0.37
    gamma_mix = theta * gamma_a + (1.0 - theta) * gamma_b
    mixed_a = mix_gamma_event_kernels(cache, gamma_a).events
    mixed_b = mix_gamma_event_kernels(cache, gamma_b).events
    mixed = mix_gamma_event_kernels(cache, gamma_mix).events

    matrices_a = _event_matrix_map(mixed_a)
    matrices_b = _event_matrix_map(mixed_b)
    matrices = _event_matrix_map(mixed)
    assert matrices.keys() == matrices_a.keys() == matrices_b.keys()
    for name in matrices:
        _assert_sparse_allclose(
            matrices[name],
            theta * matrices_a[name] + (1.0 - theta) * matrices_b[name],
            atol=4.0 * np.finfo(float).eps,
        )

    alpha_augmented = np.array([0.2, 0.5, 0.3])
    beta_augmented = np.array([0.1, 0.6, 0.3])
    product_gamma = np.outer(alpha_augmented, beta_augmented)
    product_mixed = mix_gamma_event_kernels(cache, product_gamma)
    np.testing.assert_array_equal(product_mixed.gamma, product_gamma)


def test_full_support_interior_gamma_reaches_full_structural_space():
    cache = build_action_kernel_cache(2, 3, [0.7, 0.4], 0.55)
    mixed = mix_gamma_event_kernels(cache, np.full((3, 3), 1.0 / 9.0))
    graph = decompose_reachable_graph(cache.state_space, mixed)

    assert len(graph.reachable_state_indices) == len(cache.state_space)
    assert graph.excluded_structural_state_indices == ()
    assert graph.transient_state_indices == ()
    assert len(graph.closed_recurrent_classes) == 1
    assert len(graph.closed_recurrent_classes[0]) == len(cache.state_space)


def test_mu_one_excludes_busy_stage2_states_from_canonical_reachability():
    cache = build_action_kernel_cache(2, 3, [0.7, 0.4], 1.0)
    mixed = mix_gamma_event_kernels(cache, np.full((3, 3), 1.0 / 9.0))
    graph = decompose_reachable_graph(cache.state_space, mixed)

    assert graph.reachable_state_indices
    assert all(cache.state_space.states[index].J == -1 for index in graph.reachable_state_indices)
    assert any(cache.state_space.states[index].J != -1 for index in graph.excluded_structural_state_indices)


def test_dummy_only_gamma_has_one_state_closed_class():
    cache = build_action_kernel_cache(2, 3, [0.7, 0.4], 0.55)
    gamma = np.zeros((3, 3))
    gamma[0, 0] = 1.0
    graph = decompose_reachable_graph(
        cache.state_space, mix_gamma_event_kernels(cache, gamma)
    )

    assert graph.reachable_state_indices == (cache.state_space.canonical_index,)
    assert graph.closed_recurrent_classes == ((cache.state_space.canonical_index,),)
    assert graph.transient_state_indices == ()
    assert len(graph.excluded_structural_state_indices) == len(cache.state_space) - 1


def test_boundary_source_starving_support_reduces_reachable_states():
    cache = build_action_kernel_cache(2, 3, [0.7, 0.4], 0.55)
    gamma = np.zeros((3, 3))
    gamma[1, 1] = 1.0
    graph = decompose_reachable_graph(
        cache.state_space, mix_gamma_event_kernels(cache, gamma)
    )

    assert len(graph.reachable_state_indices) < len(cache.state_space)
    for index in graph.reachable_state_indices:
        state = cache.state_space.states[index]
        assert state.B != 1
        assert state.J != 1
        assert not state.V_mask & 0b10


def test_transient_initial_state_and_closed_scc_are_identified():
    cache = build_action_kernel_cache(1, 2, [1.0], 1.0)
    gamma = np.zeros((2, 2))
    gamma[1, 1] = 1.0
    graph = decompose_reachable_graph(
        cache.state_space, mix_gamma_event_kernels(cache, gamma)
    )

    assert cache.state_space.canonical_index in graph.transient_state_indices
    assert len(graph.closed_recurrent_classes) == 1
    assert len(graph.closed_recurrent_classes[0]) == 2
    assert set(graph.reachable_state_indices) == set(graph.transient_state_indices).union(
        *map(set, graph.closed_recurrent_classes)
    )


def test_exactly_tiny_positive_gamma_entry_remains_in_graph_support():
    cache = build_action_kernel_cache(1, 2, [1.0], 1.0)
    tiny = 1e-300
    gamma = np.zeros((2, 2))
    gamma[0, 0] = 1.0
    gamma[1, 0] = tiny
    mixed = mix_gamma_event_kernels(cache, gamma)
    graph = decompose_reachable_graph(cache.state_space, mixed)
    locked = BackgroundState(B=0, rBS=1, V_mask=0, J=-1)

    np.testing.assert_array_equal(mixed.gamma, gamma)
    assert mixed.events.P[
        cache.state_space.canonical_index, cache.state_space.index_of(locked)
    ] > 0.0
    assert cache.state_space.index_of(locked) in graph.reachable_state_indices
    assert len(graph.reachable_state_indices) > 1


def test_noncanonical_initial_state_is_honored():
    cache = build_action_kernel_cache(1, 2, [1.0], 1.0)
    gamma = np.zeros((2, 2))
    gamma[0, 0] = 1.0
    initial = BackgroundState(B=0, rBS=1, V_mask=0, J=-1)
    graph = decompose_reachable_graph(
        cache.state_space,
        mix_gamma_event_kernels(cache, gamma),
        initial_state=initial,
    )

    assert graph.reachable_state_indices == (
        cache.state_space.index_of(BackgroundState(-1, 0, 1, -1)),
        cache.state_space.index_of(initial),
    )
    assert graph.transient_state_indices == (cache.state_space.index_of(initial),)


def test_cache_clear_reproduces_graph_and_scc_order_deterministically():
    clear_srp_matrix_caches()
    gamma = np.full((3, 3), 1.0 / 9.0)
    first_cache = build_action_kernel_cache(2, 3, [0.7, 0.4], 0.55)
    first = decompose_reachable_graph(
        first_cache.state_space, mix_gamma_event_kernels(first_cache, gamma)
    )

    clear_srp_matrix_caches()
    second_cache = build_action_kernel_cache(2, 3, [0.7, 0.4], 0.55)
    second = decompose_reachable_graph(
        second_cache.state_space, mix_gamma_event_kernels(second_cache, gamma)
    )

    assert second_cache is not first_cache
    assert second == first
    assert second.closed_recurrent_classes == tuple(
        sorted(
            (tuple(sorted(component)) for component in second.closed_recurrent_classes),
            key=lambda component: component[0],
        )
    )


def test_synthetic_graph_handles_multiple_reachable_closed_classes():
    """Exercise generic SCC logic; this P is not claimed to arise from gamma."""

    state_space = enumerate_background_states(1, 1)
    P = sparse.csr_matrix(
        np.array(
            [
                [0.0, 0.5, 0.5, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    )
    zero = sparse.csr_matrix(P.shape, dtype=float)
    events = EventKernels(
        P=P,
        refresh=(zero.copy(),),
        no_refresh=(P.copy(),),
        delivery=(zero.copy(),),
        no_delivery=(P.copy(),),
        C=zero.copy(),
        G=(zero.copy(),),
        D_old=(zero.copy(),),
        D_new=(zero.copy(),),
        empty_waste=(zero.copy(),),
    )
    validate_event_kernels(events)
    graph = decompose_reachable_graph(state_space, events)

    assert graph.reachable_state_indices == (0, 1, 2)
    assert graph.transient_state_indices == (0,)
    assert graph.closed_recurrent_classes == ((1,), (2,))
    assert graph.excluded_structural_state_indices == (3,)
