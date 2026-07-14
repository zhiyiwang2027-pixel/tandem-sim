"""Exact finite-background transition and event kernels for joint SRP.

This module intentionally stops at finite-state kernel construction and graph
decomposition.  Stationary distributions, moment systems, AoI evaluation, and
policy optimization belong to later phases.

Intended actions use the mathematical convention throughout this module:
``0`` is dummy and ``1, ..., N`` are real sources.  Simulator background-state
coordinates retain the simulator convention: ``B == -1`` and ``J == -1`` mean
idle, while real sources are zero based.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Iterator, Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .policies import validate_joint_gamma_law


KERNEL_TOL = 64.0 * np.finfo(float).eps


@dataclass(frozen=True, order=True)
class BackgroundState:
    """Beginning-of-slot finite background state."""

    B: int
    rBS: int
    V_mask: int
    J: int


@dataclass(frozen=True)
class TransitionBranch:
    """One physical outcome branch for a state and intended action pair."""

    next_state: BackgroundState
    probability: float
    refresh_source: int | None
    delivery_source: int | None
    service_start_source: int | None
    removed_source: int | None
    empty_selection_source: int | None
    old_service_survival: bool
    new_service_survival_source: int | None
    old_delivery_source: int | None
    new_delivery_source: int | None


@dataclass(frozen=True)
class StructuralStateSpace:
    """Deterministically ordered structural state superset."""

    N: int
    L: int
    states: tuple[BackgroundState, ...]
    state_to_index: Mapping[BackgroundState, int]

    def index_of(self, state: BackgroundState) -> int:
        return self.state_to_index[state]

    @property
    def canonical_state(self) -> BackgroundState:
        return BackgroundState(B=-1, rBS=0, V_mask=0, J=-1)

    @property
    def canonical_index(self) -> int:
        return self.state_to_index[self.canonical_state]

    def __len__(self) -> int:
        return len(self.states)


@dataclass(frozen=True)
class EventKernels:
    """Sparse transition kernels for the sure event and named subevents."""

    P: sparse.csr_matrix
    refresh: tuple[sparse.csr_matrix, ...]
    no_refresh: tuple[sparse.csr_matrix, ...]
    delivery: tuple[sparse.csr_matrix, ...]
    no_delivery: tuple[sparse.csr_matrix, ...]
    C: sparse.csr_matrix
    G: tuple[sparse.csr_matrix, ...]
    D_old: tuple[sparse.csr_matrix, ...]
    D_new: tuple[sparse.csr_matrix, ...]
    empty_waste: tuple[sparse.csr_matrix, ...]


@dataclass(frozen=True)
class ActionConditionedBranches:
    """Immutable physical branches for one intended action pair."""

    intended_bs: int
    intended_es: int
    branches_by_state: tuple[tuple[TransitionBranch, ...], ...]


@dataclass(frozen=True)
class ActionKernelCache:
    """Reusable immutable physical branches depending only on physical inputs."""

    N: int
    L: int
    p: tuple[float, ...]
    mu: float
    state_space: StructuralStateSpace
    action_branches: tuple[ActionConditionedBranches, ...]

    def for_action(self, intended_bs: int, intended_es: int) -> ActionConditionedBranches:
        _validate_intended_action(intended_bs, self.N, "intended_bs")
        _validate_intended_action(intended_es, self.N, "intended_es")
        return self.action_branches[intended_bs * (self.N + 1) + intended_es]

    @property
    def number_of_intended_pairs(self) -> int:
        return (self.N + 1) ** 2

    @property
    def action_conditioned_branch_count(self) -> int:
        return sum(
            len(branches)
            for action in self.action_branches
            for branches in action.branches_by_state
        )


@dataclass(frozen=True)
class GammaMixedKernels:
    """Exact supplied gamma and its affine mixture of event kernels."""

    gamma: np.ndarray
    events: EventKernels


@dataclass(frozen=True)
class KernelValidationDiagnostics:
    """Maximum residuals and lower/upper probability violations."""

    row_sum_residual: float
    refresh_partition_residual: float
    delivery_partition_residual: float
    delivery_split_residual: float
    minimum_entry: float
    maximum_event_excess: float


@dataclass(frozen=True)
class GraphDecomposition:
    """Canonical-state reachability and recurrent-class graph diagnostics.

    Phase 2C must evaluate every positively reached closed class separately,
    weight finite class objectives by absorption probabilities, and return an
    infinite final objective if a positively reached class starves a source
    having positive weight.  This Phase-2B record deliberately contains no
    absorption or stationary-distribution calculation.
    """

    reachable_state_indices: tuple[int, ...]
    transient_state_indices: tuple[int, ...]
    closed_recurrent_classes: tuple[tuple[int, ...], ...]
    excluded_structural_state_indices: tuple[int, ...]


def _as_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _validate_dimensions(N: int, L: int) -> tuple[int, int]:
    N = _as_int(N, "N")
    L = _as_int(L, "L")
    if N < 1:
        raise ValueError("N must be at least one")
    if L < 1:
        raise ValueError("L must be at least one")
    return N, L


def _validate_physical_parameters(
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
) -> tuple[int, int, tuple[float, ...], float]:
    N, L = _validate_dimensions(N, L)
    p_array = np.asarray(p, dtype=float)
    if p_array.shape != (N,):
        raise ValueError(f"p must have shape ({N},)")
    if not np.all(np.isfinite(p_array)):
        raise ValueError("p must contain only finite values")
    if np.any(p_array <= 0.0) or np.any(p_array > 1.0):
        raise ValueError("p entries must lie in (0, 1]")
    mu = float(mu)
    if not np.isfinite(mu) or mu <= 0.0 or mu > 1.0:
        raise ValueError("mu must lie in (0, 1]")
    return N, L, tuple(float(value) for value in p_array), mu


def is_valid_background_state(state: BackgroundState, *, N: int, L: int) -> bool:
    """Return whether ``state`` belongs to the structural state superset."""

    try:
        N, L = _validate_dimensions(N, L)
    except ValueError:
        return False
    if not isinstance(state, BackgroundState):
        return False
    coordinates = (state.B, state.rBS, state.V_mask, state.J)
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        for value in coordinates
    ):
        return False
    if state.V_mask < 0 or state.V_mask >= (1 << N):
        return False
    if state.J < -1 or state.J >= N:
        return False
    if state.B == -1:
        return state.rBS == 0
    return 0 <= state.B < N and 1 <= state.rBS <= L - 1


@lru_cache(maxsize=None)
def enumerate_background_states(N: int, L: int) -> StructuralStateSpace:
    """Enumerate ``(1 + N(L-1)) 2^N (N+1)`` states deterministically."""

    N, L = _validate_dimensions(N, L)
    stage1_phases = ((-1, 0),) + tuple(
        (source, countdown)
        for source in range(N)
        for countdown in range(1, L)
    )
    stage2_phases = (-1,) + tuple(range(N))
    states = tuple(
        BackgroundState(B=B, rBS=rBS, V_mask=V_mask, J=J)
        for B, rBS in stage1_phases
        for V_mask in range(1 << N)
        for J in stage2_phases
    )
    expected = (1 + N * (L - 1)) * (1 << N) * (N + 1)
    if len(states) != expected:
        raise RuntimeError("internal structural-state enumeration error")
    index = MappingProxyType({state: position for position, state in enumerate(states)})
    return StructuralStateSpace(N=N, L=L, states=states, state_to_index=index)


def _validate_intended_action(action: int, N: int, name: str) -> int:
    action = _as_int(action, name)
    if action < 0 or action > N:
        raise ValueError(f"{name} must lie in {{0, ..., N}}")
    return action


def _append_positive_branch(branches: list[tuple], probability: float, *fields: object) -> None:
    if probability > 0.0:
        branches.append((float(probability), *fields))


def _validate_transition_branch(
    branch: TransitionBranch,
    state: BackgroundState,
    intended_bs: int,
    intended_es: int,
    *,
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
) -> None:
    """Assert that a generated branch and all event labels are self-consistent."""

    N, L, p_tuple, mu = _validate_physical_parameters(N, L, p, mu)
    intended_bs = _validate_intended_action(intended_bs, N, "intended_bs")
    intended_es = _validate_intended_action(intended_es, N, "intended_es")
    if not is_valid_background_state(state, N=N, L=L):
        raise AssertionError("invalid beginning state")
    if not is_valid_background_state(branch.next_state, N=N, L=L):
        raise AssertionError("invalid next state")
    if not np.isfinite(branch.probability) or not (0.0 < branch.probability <= 1.0):
        raise AssertionError("branch probability must lie in (0, 1]")

    source_labels = (
        branch.refresh_source,
        branch.delivery_source,
        branch.service_start_source,
        branch.removed_source,
        branch.empty_selection_source,
        branch.new_service_survival_source,
        branch.old_delivery_source,
        branch.new_delivery_source,
    )
    if any(
        label is not None
        and (
            isinstance(label, (bool, np.bool_))
            or not isinstance(label, (int, np.integer))
            or not (0 <= label < N)
        )
        for label in source_labels
    ):
        raise AssertionError("branch source label is outside [0, N)")

    # Stage-1 next phase and refresh label.
    if state.B == -1:
        if intended_bs == 0:
            allowed_stage1 = {(-1, 0, None)}
        else:
            source = intended_bs - 1
            success = (-1, 0, source) if L == 1 else (source, L - 1, None)
            allowed_stage1 = {success}
            if p_tuple[source] < 1.0:
                allowed_stage1.add((-1, 0, None))
    elif state.rBS == 1:
        allowed_stage1 = {(-1, 0, state.B)}
    else:
        allowed_stage1 = {(state.B, state.rBS - 1, None)}
    observed_stage1 = (
        branch.next_state.B,
        branch.next_state.rBS,
        branch.refresh_source,
    )
    if observed_stage1 not in allowed_stage1:
        raise AssertionError("refresh label or Stage-1 next phase is inconsistent")

    if branch.service_start_source != branch.removed_source:
        raise AssertionError("a service start must remove the same source")

    old_outcome = branch.old_service_survival or branch.old_delivery_source is not None
    new_outcome = (
        branch.new_service_survival_source is not None
        or branch.new_delivery_source is not None
    )
    if old_outcome and new_outcome:
        raise AssertionError("old and new service outcomes cannot coexist")

    classified_deliveries = tuple(
        source
        for source in (branch.old_delivery_source, branch.new_delivery_source)
        if source is not None
    )
    if branch.delivery_source is None:
        if classified_deliveries:
            raise AssertionError("classified delivery is missing delivery_source")
    elif classified_deliveries != (branch.delivery_source,):
        raise AssertionError("delivery_source must equal exactly one old/new delivery")

    if state.J == -1:
        if branch.old_service_survival or branch.old_delivery_source is not None:
            raise AssertionError("an old-service outcome requires a busy beginning state")
        if branch.empty_selection_source is not None:
            source = branch.empty_selection_source
            if intended_es != source + 1 or state.V_mask & (1 << source):
                raise AssertionError("empty-selection label is inconsistent")
            if any(
                value is not None
                for value in (
                    branch.service_start_source,
                    branch.removed_source,
                    branch.delivery_source,
                    branch.new_delivery_source,
                    branch.new_service_survival_source,
                )
            ):
                raise AssertionError("empty selection cannot have a service outcome")
            expected_J = -1
        elif branch.service_start_source is not None:
            source = branch.service_start_source
            if intended_es != source + 1 or not state.V_mask & (1 << source):
                raise AssertionError("service start is inconsistent with intended action/VOQ")
            new_delivery = branch.new_delivery_source == source
            new_survival = branch.new_service_survival_source == source
            if new_delivery == new_survival:
                raise AssertionError("a new start needs exactly one completion/survival outcome")
            if mu == 1.0 and new_survival:
                raise AssertionError("new service cannot survive when mu=1")
            expected_J = source if new_survival else -1
        else:
            if intended_es != 0:
                raise AssertionError("real idle-Stage-2 action needs start or empty waste")
            if new_outcome or branch.removed_source is not None:
                raise AssertionError("new-service outcome without a service start")
            expected_J = -1
    else:
        if any(
            value is not None
            for value in (
                branch.service_start_source,
                branch.removed_source,
                branch.empty_selection_source,
                branch.new_delivery_source,
                branch.new_service_survival_source,
            )
        ):
            raise AssertionError("busy Stage 2 suppresses all new-service outcomes")
        old_delivery = branch.old_delivery_source == state.J
        old_survival = branch.old_service_survival
        if old_delivery == old_survival:
            raise AssertionError("old service needs exactly one completion/survival outcome")
        if mu == 1.0 and old_survival:
            raise AssertionError("old service cannot survive when mu=1")
        expected_J = state.J if old_survival else -1

    if branch.next_state.J != expected_J:
        raise AssertionError("next-state J is inconsistent with the service outcome")

    expected_mask = state.V_mask
    if branch.removed_source is not None:
        expected_mask &= ~(1 << branch.removed_source)
    if branch.refresh_source is not None:
        expected_mask |= 1 << branch.refresh_source
    if branch.next_state.V_mask != expected_mask:
        raise AssertionError("next V_mask must apply removal before refresh")


def iter_action_conditioned_branches(
    state: BackgroundState,
    intended_bs: int,
    intended_es: int,
    *,
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
) -> Iterator[TransitionBranch]:
    """Yield exact physical branches for one beginning state and intended pair.

    Active gate and physical-service outcomes are conditionally independent.
    The packet removed for a new Stage-2 service is cleared before a same-slot
    Stage-1 completion refreshes (and therefore possibly refills) its VOQ.
    """

    N, L, p_tuple, mu = _validate_physical_parameters(N, L, p, mu)
    intended_bs = _validate_intended_action(intended_bs, N, "intended_bs")
    intended_es = _validate_intended_action(intended_es, N, "intended_es")
    if not is_valid_background_state(state, N=N, L=L):
        raise ValueError("state is not in the requested structural state space")

    # Entries: probability, next B, next rBS, refresh source.
    stage1: list[tuple] = []
    if state.B == -1:
        if intended_bs == 0:
            stage1.append((1.0, -1, 0, None))
        else:
            source = intended_bs - 1
            gate_probability = p_tuple[source]
            _append_positive_branch(stage1, 1.0 - gate_probability, -1, 0, None)
            if L == 1:
                _append_positive_branch(stage1, gate_probability, -1, 0, source)
            else:
                _append_positive_branch(
                    stage1, gate_probability, source, L - 1, None
                )
    elif state.rBS == 1:
        stage1.append((1.0, -1, 0, state.B))
    else:
        stage1.append((1.0, state.B, state.rBS - 1, None))

    # Entries: probability, next J, start, removed, empty waste, delivery,
    # old survival, new survival, old delivery, new delivery.
    stage2: list[tuple] = []
    if state.J == -1:
        if intended_es == 0:
            stage2.append((1.0, -1, None, None, None, None, False, None, None, None))
        else:
            source = intended_es - 1
            occupied = bool(state.V_mask & (1 << source))
            if not occupied:
                stage2.append(
                    (1.0, -1, None, None, source, None, False, None, None, None)
                )
            else:
                _append_positive_branch(
                    stage2,
                    mu,
                    -1,
                    source,
                    source,
                    None,
                    source,
                    False,
                    None,
                    None,
                    source,
                )
                _append_positive_branch(
                    stage2,
                    1.0 - mu,
                    source,
                    source,
                    source,
                    None,
                    None,
                    False,
                    source,
                    None,
                    None,
                )
    else:
        source = state.J
        _append_positive_branch(
            stage2,
            mu,
            -1,
            None,
            None,
            None,
            source,
            False,
            None,
            source,
            None,
        )
        _append_positive_branch(
            stage2,
            1.0 - mu,
            source,
            None,
            None,
            None,
            None,
            True,
            None,
            None,
            None,
        )

    aggregated: dict[tuple, float] = {}
    for probability1, next_B, next_rBS, refresh_source in stage1:
        for (
            probability2,
            next_J,
            service_start_source,
            removed_source,
            empty_selection_source,
            delivery_source,
            old_service_survival,
            new_service_survival_source,
            old_delivery_source,
            new_delivery_source,
        ) in stage2:
            next_mask = state.V_mask
            if removed_source is not None:
                next_mask &= ~(1 << removed_source)
            if refresh_source is not None:
                next_mask |= 1 << refresh_source
            next_state = BackgroundState(
                B=next_B,
                rBS=next_rBS,
                V_mask=next_mask,
                J=next_J,
            )
            key = (
                next_state,
                refresh_source,
                delivery_source,
                service_start_source,
                removed_source,
                empty_selection_source,
                old_service_survival,
                new_service_survival_source,
                old_delivery_source,
                new_delivery_source,
            )
            aggregated[key] = aggregated.get(key, 0.0) + probability1 * probability2

    def sort_key(item: tuple[tuple, float]) -> tuple:
        key, _ = item
        state_key = key[0]
        labels = tuple(-1 if value is None else int(value) for value in key[1:])
        return (state_key.B, state_key.rBS, state_key.V_mask, state_key.J, *labels)

    for key, probability in sorted(aggregated.items(), key=sort_key):
        (
            next_state,
            refresh_source,
            delivery_source,
            service_start_source,
            removed_source,
            empty_selection_source,
            old_service_survival,
            new_service_survival_source,
            old_delivery_source,
            new_delivery_source,
        ) = key
        branch = TransitionBranch(
            next_state=next_state,
            probability=float(probability),
            refresh_source=refresh_source,
            delivery_source=delivery_source,
            service_start_source=service_start_source,
            removed_source=removed_source,
            empty_selection_source=empty_selection_source,
            old_service_survival=bool(old_service_survival),
            new_service_survival_source=new_service_survival_source,
            old_delivery_source=old_delivery_source,
            new_delivery_source=new_delivery_source,
        )
        _validate_transition_branch(
            branch,
            state,
            intended_bs,
            intended_es,
            N=N,
            L=L,
            p=p_tuple,
            mu=mu,
        )
        yield branch


def _empty_entries(N: int) -> list[list[tuple[int, int, float]]]:
    return [[] for _ in range(N)]


def _csr_from_entries(
    entries: list[tuple[int, int, float]], shape: tuple[int, int]
) -> sparse.csr_matrix:
    if not entries:
        return sparse.csr_matrix(shape, dtype=float)
    rows, columns, values = zip(*entries)
    matrix = sparse.coo_matrix((values, (rows, columns)), shape=shape, dtype=float).tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return matrix


def _build_event_kernels(
    state_space: StructuralStateSpace,
    weighted_branch_families: Sequence[
        tuple[float, tuple[tuple[TransitionBranch, ...], ...]]
    ],
) -> EventKernels:
    N = state_space.N
    size = len(state_space)
    shape = (size, size)
    sure: list[tuple[int, int, float]] = []
    refresh = _empty_entries(N)
    no_refresh = _empty_entries(N)
    delivery = _empty_entries(N)
    no_delivery = _empty_entries(N)
    old_survival: list[tuple[int, int, float]] = []
    new_survival = _empty_entries(N)
    old_delivery = _empty_entries(N)
    new_delivery = _empty_entries(N)
    empty_waste = _empty_entries(N)

    for weight, branches_by_state in weighted_branch_families:
        if weight <= 0.0:
            continue
        for row, branches in enumerate(branches_by_state):
            for branch in branches:
                column = state_space.index_of(branch.next_state)
                entry = (row, column, float(weight) * branch.probability)
                sure.append(entry)
                for source in range(N):
                    if branch.refresh_source == source:
                        refresh[source].append(entry)
                    else:
                        no_refresh[source].append(entry)
                    if branch.delivery_source == source:
                        delivery[source].append(entry)
                    else:
                        no_delivery[source].append(entry)
                if branch.old_service_survival:
                    old_survival.append(entry)
                if branch.new_service_survival_source is not None:
                    new_survival[branch.new_service_survival_source].append(entry)
                if branch.old_delivery_source is not None:
                    old_delivery[branch.old_delivery_source].append(entry)
                if branch.new_delivery_source is not None:
                    new_delivery[branch.new_delivery_source].append(entry)
                if branch.empty_selection_source is not None:
                    empty_waste[branch.empty_selection_source].append(entry)

    P = _csr_from_entries(sure, shape)
    refresh_matrices = tuple(_csr_from_entries(entries, shape) for entries in refresh)
    delivery_matrices = tuple(_csr_from_entries(entries, shape) for entries in delivery)
    return EventKernels(
        P=P,
        refresh=refresh_matrices,
        no_refresh=tuple(_csr_from_entries(entries, shape) for entries in no_refresh),
        delivery=delivery_matrices,
        no_delivery=tuple(_csr_from_entries(entries, shape) for entries in no_delivery),
        C=_csr_from_entries(old_survival, shape),
        G=tuple(_csr_from_entries(entries, shape) for entries in new_survival),
        D_old=tuple(_csr_from_entries(entries, shape) for entries in old_delivery),
        D_new=tuple(_csr_from_entries(entries, shape) for entries in new_delivery),
        empty_waste=tuple(_csr_from_entries(entries, shape) for entries in empty_waste),
    )


@lru_cache(maxsize=32)
def _build_action_kernel_cache_cached(
    N: int,
    L: int,
    p: tuple[float, ...],
    mu: float,
) -> ActionKernelCache:
    state_space = enumerate_background_states(N, L)
    action_branches: list[ActionConditionedBranches] = []
    for intended_bs in range(N + 1):
        for intended_es in range(N + 1):
            branches_by_state = tuple(
                tuple(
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
                for state in state_space.states
            )
            action_branches.append(
                ActionConditionedBranches(
                    intended_bs=intended_bs,
                    intended_es=intended_es,
                    branches_by_state=branches_by_state,
                )
            )
    return ActionKernelCache(
        N=N,
        L=L,
        p=p,
        mu=mu,
        state_space=state_space,
        action_branches=tuple(action_branches),
    )


def build_action_kernel_cache(
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
) -> ActionKernelCache:
    """Build or reuse all ``(N+1)^2`` action-conditioned kernel families."""

    N, L, p_tuple, mu = _validate_physical_parameters(N, L, p, mu)
    return _build_action_kernel_cache_cached(N, L, p_tuple, mu)


def build_action_conditioned_event_kernels(
    cache: ActionKernelCache,
    intended_bs: int,
    intended_es: int,
) -> EventKernels:
    """Build fresh sparse event kernels for one cached intended action pair."""

    action = cache.for_action(intended_bs, intended_es)
    events = _build_event_kernels(
        cache.state_space,
        ((1.0, action.branches_by_state),),
    )
    validate_event_kernels(events)
    return events


def clear_srp_matrix_caches() -> None:
    """Clear all finite-background caches for deterministic tests."""

    _build_action_kernel_cache_cached.cache_clear()
    enumerate_background_states.cache_clear()


def validate_gamma_exact(gamma: np.ndarray, N: int) -> np.ndarray:
    """Validate and copy gamma without normalization, clipping, or repair."""

    N, _ = _validate_dimensions(N, 1)
    return validate_joint_gamma_law(gamma, expected_N=N)


def mix_gamma_event_kernels(
    cache: ActionKernelCache,
    gamma: np.ndarray,
) -> GammaMixedKernels:
    """Mix cached event kernels affinely using the supplied gamma entries."""

    gamma_copy = validate_gamma_exact(gamma, cache.N)
    weights = gamma_copy.ravel()
    weighted_branch_families = tuple(
        (float(weight), action.branches_by_state)
        for weight, action in zip(weights, cache.action_branches)
        if weight > 0.0
    )
    events = _build_event_kernels(cache.state_space, weighted_branch_families)
    validate_event_kernels(events)
    return GammaMixedKernels(gamma=gamma_copy, events=events)


def _max_abs(matrix: sparse.spmatrix) -> float:
    matrix = matrix.tocsr()
    return float(np.max(np.abs(matrix.data))) if matrix.nnz else 0.0


def _minimum_entry(matrices: Sequence[sparse.spmatrix]) -> float:
    minimum = 0.0
    for matrix in matrices:
        if matrix.nnz:
            minimum = min(minimum, float(np.min(matrix.data)))
    return minimum


def _maximum_event_excess(P: sparse.csr_matrix, events: Sequence[sparse.spmatrix]) -> float:
    maximum = 0.0
    for event in events:
        difference = (event - P).tocsr()
        if difference.nnz:
            maximum = max(maximum, float(np.max(difference.data)))
    return maximum


def validate_event_kernels(
    kernels: EventKernels,
    *,
    tolerance: float | None = None,
) -> KernelValidationDiagnostics:
    """Check stochastic rows, event partitions, nonnegativity, and containment."""

    N = len(kernels.refresh)
    if tolerance is None:
        tolerance = KERNEL_TOL * max(1, (N + 1) ** 2)
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    tuple_fields = (
        kernels.refresh,
        kernels.no_refresh,
        kernels.delivery,
        kernels.no_delivery,
        kernels.G,
        kernels.D_old,
        kernels.D_new,
        kernels.empty_waste,
    )
    if any(len(field) != N for field in tuple_fields):
        raise ValueError("all per-source event-kernel tuples must have equal length")
    if kernels.P.shape[0] != kernels.P.shape[1]:
        raise ValueError("P must be square")
    if any(
        matrix.shape != kernels.P.shape
        for field in tuple_fields
        for matrix in field
    ) or kernels.C.shape != kernels.P.shape:
        raise ValueError("all event kernels must have the same shape as P")

    row_sums = np.asarray(kernels.P.sum(axis=1)).ravel()
    row_residual = float(np.max(np.abs(row_sums - 1.0))) if row_sums.size else 0.0
    refresh_residual = max(
        (_max_abs(kernels.no_refresh[j] + kernels.refresh[j] - kernels.P) for j in range(N)),
        default=0.0,
    )
    delivery_residual = max(
        (_max_abs(kernels.no_delivery[i] + kernels.delivery[i] - kernels.P) for i in range(N)),
        default=0.0,
    )
    split_residual = max(
        (_max_abs(kernels.D_old[i] + kernels.D_new[i] - kernels.delivery[i]) for i in range(N)),
        default=0.0,
    )
    all_matrices = [kernels.P, kernels.C] + [
        matrix for field in tuple_fields for matrix in field
    ]
    minimum = _minimum_entry(all_matrices)
    subevents = [kernels.C] + [
        matrix
        for field in (
            kernels.refresh,
            kernels.no_refresh,
            kernels.delivery,
            kernels.no_delivery,
            kernels.G,
            kernels.D_old,
            kernels.D_new,
            kernels.empty_waste,
        )
        for matrix in field
    ]
    excess = _maximum_event_excess(kernels.P, subevents)
    diagnostics = KernelValidationDiagnostics(
        row_sum_residual=row_residual,
        refresh_partition_residual=refresh_residual,
        delivery_partition_residual=delivery_residual,
        delivery_split_residual=split_residual,
        minimum_entry=minimum,
        maximum_event_excess=excess,
    )
    if row_residual > tolerance:
        raise ValueError(f"P row-sum residual {row_residual:g} exceeds {tolerance:g}")
    if max(refresh_residual, delivery_residual, split_residual) > tolerance:
        raise ValueError("event-kernel partition identity failed")
    if minimum < -tolerance:
        raise ValueError(f"event kernel has negative entry {minimum:g}")
    if excess > tolerance:
        raise ValueError(f"event-kernel mass exceeds P by {excess:g}")
    return diagnostics


def decompose_reachable_graph(
    state_space: StructuralStateSpace,
    kernels: GammaMixedKernels | EventKernels,
    *,
    initial_state: BackgroundState | None = None,
) -> GraphDecomposition:
    """Find canonical reachability, transient states, and closed SCCs.

    Every exactly positive entry of the mixed transition kernel is an edge;
    no numerical support cutoff is applied.
    """

    events = kernels.events if isinstance(kernels, GammaMixedKernels) else kernels
    P = events.P.tocsr()
    if P.shape != (len(state_space), len(state_space)):
        raise ValueError("kernel dimension does not match state space")
    if initial_state is None:
        initial_state = state_space.canonical_state
    if initial_state not in state_space.state_to_index:
        raise ValueError("initial_state is not in the structural state space")

    start = state_space.index_of(initial_state)
    visited = {start}
    queue = deque([start])
    while queue:
        row = queue.popleft()
        for position in range(P.indptr[row], P.indptr[row + 1]):
            if P.data[position] <= 0.0:
                continue
            neighbor = int(P.indices[position])
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    reachable = tuple(sorted(visited))
    reachable_array = np.asarray(reachable, dtype=int)
    restricted = P[reachable_array][:, reachable_array].tocsr()
    adjacency = restricted.copy()
    adjacency.data = (adjacency.data > 0.0).astype(np.int8)
    adjacency.eliminate_zeros()
    component_count, labels = csgraph.connected_components(
        adjacency,
        directed=True,
        connection="strong",
        return_labels=True,
    )

    components: list[tuple[int, ...]] = []
    for component in range(component_count):
        local_members = np.flatnonzero(labels == component)
        components.append(tuple(int(reachable_array[index]) for index in local_members))

    closed: list[tuple[int, ...]] = []
    reachable_position = {global_index: local for local, global_index in enumerate(reachable)}
    for component, members in enumerate(components):
        is_closed = True
        for global_row in members:
            for position in range(P.indptr[global_row], P.indptr[global_row + 1]):
                if P.data[position] <= 0.0:
                    continue
                global_column = int(P.indices[position])
                local_column = reachable_position[global_column]
                if labels[local_column] != component:
                    is_closed = False
                    break
            if not is_closed:
                break
        if is_closed:
            closed.append(tuple(sorted(members)))
    closed.sort(key=lambda members: members[0])

    recurrent = {index for members in closed for index in members}
    transient = tuple(index for index in reachable if index not in recurrent)
    excluded = tuple(index for index in range(len(state_space)) if index not in visited)
    return GraphDecomposition(
        reachable_state_indices=reachable,
        transient_state_indices=transient,
        closed_recurrent_classes=tuple(closed),
        excluded_structural_state_indices=excluded,
    )


__all__ = [
    "ActionConditionedBranches",
    "ActionKernelCache",
    "BackgroundState",
    "EventKernels",
    "GammaMixedKernels",
    "GraphDecomposition",
    "KERNEL_TOL",
    "KernelValidationDiagnostics",
    "StructuralStateSpace",
    "TransitionBranch",
    "build_action_conditioned_event_kernels",
    "build_action_kernel_cache",
    "clear_srp_matrix_caches",
    "decompose_reachable_graph",
    "enumerate_background_states",
    "is_valid_background_state",
    "iter_action_conditioned_branches",
    "mix_gamma_event_kernels",
    "validate_event_kernels",
    "validate_gamma_exact",
]
