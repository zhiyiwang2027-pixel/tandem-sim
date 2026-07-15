"""Pilot exact Palm/matrix evaluation for a supplied joint-SRP law.

This module consumes the finite-background kernels from :mod:`tandem.srp_matrix`.
It does not optimize gamma; numerical optimization lives in
``tandem.srp_optimization``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .srp_matrix import (
    GammaMixedKernels,
    GraphDecomposition,
    build_action_kernel_cache,
    decompose_reachable_graph,
    mix_gamma_event_kernels,
)


RESIDUAL_TOL = 1e-9
CONDITION_LIMIT = 1e14
SPECTRAL_RADIUS_OVERSHOOT_TOL = 1e-9


class ExactNumericalError(RuntimeError):
    """Raised when a finite exact system cannot be resolved numerically."""


@dataclass(frozen=True)
class LinearSolveDiagnostics:
    condition_number: float
    absolute_residual: float


@dataclass(frozen=True)
class SourceClassDiagnostics:
    source: int
    weight: float
    refresh_rate: float
    delivery_rate: float
    aoi: float
    stopped_spectral_radius: float
    stopped_first_residual: float
    stopped_second_residual: float
    delivery_hitting_identity: float
    delivery_hitting_identity_residual: float
    voq_age_residual: float
    stopped_condition_number: float
    voq_age_condition_number: float
    starved: bool


@dataclass(frozen=True)
class RecurrentClassDiagnostics:
    state_indices: tuple[int, ...]
    absorption_probability: float
    stationary_distribution: np.ndarray
    stationary_residual: float
    stationary_normalization_residual: float
    stationary_condition_number: float
    service_age_residual: float
    service_age_condition_number: float
    source_diagnostics: tuple[SourceClassDiagnostics, ...]
    source_aoi: np.ndarray
    objective: float


@dataclass(frozen=True)
class ExactJointSRPEvaluation:
    gamma: np.ndarray
    objective: float
    source_aoi: np.ndarray
    refresh_rates: np.ndarray
    delivery_rates: np.ndarray
    closed_form_refresh_rates: np.ndarray
    absorption_probabilities: np.ndarray
    absorption_residual: float
    graph: GraphDecomposition
    recurrent_classes: tuple[RecurrentClassDiagnostics, ...]
    max_residual: float
    finite: bool
    status: str


def _validated_real_source_probabilities(
    probabilities,
    N: int,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate real-source probabilities and construct exact dummy mass."""

    try:
        real = np.asarray(probabilities, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite nonnegative vector") from exc
    if real.shape != (N,):
        raise ValueError(f"{name} must have shape ({N},)")
    if np.any(~np.isfinite(real)):
        raise ValueError(f"{name} entries must be finite")
    if np.any(real < 0.0):
        raise ValueError(f"{name} entries must be nonnegative")
    total = float(real.sum())
    if total > 1.0:
        raise ValueError(f"{name} probabilities cannot sum above one")
    augmented = np.concatenate(([1.0 - total], real))
    return real.copy(), augmented


def _readonly_array_copy(array) -> np.ndarray:
    """Return a defensive NumPy copy that callers cannot mutate."""

    copied = np.array(array, copy=True)
    copied.flags.writeable = False
    return copied


def _dense(matrix, indices: np.ndarray) -> np.ndarray:
    return np.asarray(matrix[indices][:, indices].toarray(), dtype=float)


def _solve_checked(
    coefficient: np.ndarray,
    rhs: np.ndarray,
    *,
    label: str,
) -> tuple[np.ndarray, LinearSolveDiagnostics]:
    condition = float(np.linalg.cond(coefficient))
    if not np.isfinite(condition) or condition > CONDITION_LIMIT:
        raise ExactNumericalError(
            f"{label} is singular or ill-conditioned (condition={condition:.6g})"
        )
    try:
        solution = np.linalg.solve(coefficient, rhs)
    except np.linalg.LinAlgError as exc:
        raise ExactNumericalError(f"{label} solve failed") from exc
    residual = float(np.max(np.abs(coefficient @ solution - rhs)))
    scale = 1.0 + float(np.max(np.abs(rhs)))
    if not np.all(np.isfinite(solution)) or residual > RESIDUAL_TOL * scale:
        raise ExactNumericalError(
            f"{label} residual {residual:.6g} exceeds tolerance"
        )
    return solution, LinearSolveDiagnostics(condition, residual)


def _stationary_distribution(P: np.ndarray) -> tuple[np.ndarray, LinearSolveDiagnostics, float]:
    size = P.shape[0]
    coefficient = P.T - np.eye(size)
    rhs = np.zeros(size)
    coefficient[-1, :] = 1.0
    rhs[-1] = 1.0
    pi, solve_diagnostics = _solve_checked(
        coefficient,
        rhs,
        label="stationary system",
    )
    stationary_residual = float(np.max(np.abs(pi @ P - pi)))
    normalization_residual = abs(float(pi.sum()) - 1.0)
    if float(pi.min()) < -RESIDUAL_TOL:
        raise ExactNumericalError("stationary distribution contains negative mass")
    if max(stationary_residual, normalization_residual) > RESIDUAL_TOL:
        raise ExactNumericalError("stationary distribution residual is too large")
    return pi, solve_diagnostics, stationary_residual


def _absorption_probabilities(
    mixed: GammaMixedKernels,
    graph: GraphDecomposition,
    initial_index: int,
) -> tuple[np.ndarray, float]:
    classes = graph.closed_recurrent_classes
    probabilities = np.zeros(len(classes), dtype=float)
    for class_index, members in enumerate(classes):
        if initial_index in members:
            probabilities[class_index] = 1.0
            return probabilities, 0.0

    transient = np.asarray(graph.transient_state_indices, dtype=int)
    if transient.size == 0:
        raise ExactNumericalError("initial state is not assigned to a recurrent class")
    transient_position = {
        global_index: position for position, global_index in enumerate(transient)
    }
    if initial_index not in transient_position:
        raise ExactNumericalError("initial state is absent from the reachable decomposition")

    P = mixed.events.P
    P_tt = np.asarray(P[transient][:, transient].toarray(), dtype=float)
    direct = np.empty((transient.size, len(classes)), dtype=float)
    for class_index, members in enumerate(classes):
        member_array = np.asarray(members, dtype=int)
        direct[:, class_index] = np.asarray(
            P[transient][:, member_array].sum(axis=1)
        ).ravel()
    absorption, diagnostics = _solve_checked(
        np.eye(transient.size) - P_tt,
        direct,
        label="recurrent-class absorption system",
    )
    probabilities = absorption[transient_position[initial_index], :]
    if np.any(probabilities <= 0.0):
        raise ExactNumericalError(
            "a graph-reachable closed class has nonpositive computed absorption probability"
        )
    sum_residual = abs(float(probabilities.sum()) - 1.0)
    residual = max(diagnostics.absolute_residual, sum_residual)
    if np.any(probabilities > 1.0 + RESIDUAL_TOL) or residual > RESIDUAL_TOL:
        raise ExactNumericalError("invalid recurrent-class absorption probabilities")
    return probabilities, residual


def _spectral_radius(matrix: np.ndarray) -> float:
    if matrix.size == 0:
        return 0.0
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def _evaluate_recurrent_class(
    *,
    N: int,
    L: int,
    w: np.ndarray,
    mixed: GammaMixedKernels,
    state_indices: tuple[int, ...],
    absorption_probability: float,
) -> RecurrentClassDiagnostics:
    indices = np.asarray(state_indices, dtype=int)
    P = _dense(mixed.events.P, indices)
    pi, stationary_solve, stationary_residual = _stationary_distribution(P)
    normalization_residual = abs(float(pi.sum()) - 1.0)
    ones = np.ones(indices.size)

    refresh = [_dense(matrix, indices) for matrix in mixed.events.refresh]
    no_refresh = [_dense(matrix, indices) for matrix in mixed.events.no_refresh]
    delivery = [_dense(matrix, indices) for matrix in mixed.events.delivery]
    no_delivery = [_dense(matrix, indices) for matrix in mixed.events.no_delivery]
    C = _dense(mixed.events.C, indices)
    G = [_dense(matrix, indices) for matrix in mixed.events.G]
    D_old = [_dense(matrix, indices) for matrix in mixed.events.D_old]
    D_new = [_dense(matrix, indices) for matrix in mixed.events.D_new]

    refresh_rates = np.asarray([float(pi @ matrix @ ones) for matrix in refresh])
    delivery_rates = np.asarray([float(pi @ matrix @ ones) for matrix in delivery])
    has_delivery_structure = np.asarray(
        [
            bool(np.any(delivery[source] > 0.0))
            for source in range(N)
        ]
    )
    positive_weight_starved = (w > 0.0) & ~has_delivery_structure

    a_vectors: list[np.ndarray] = []
    a_solve_diagnostics: list[LinearSolveDiagnostics] = []
    a_residuals: list[float] = []
    for source in range(N):
        if np.count_nonzero(refresh[source]) == 0:
            if np.count_nonzero(G[source]) != 0:
                raise ExactNumericalError("new-service kernel has mass without refreshes")
            a_vectors.append(np.zeros(indices.size))
            a_solve_diagnostics.append(LinearSolveDiagnostics(np.inf, 0.0))
            a_residuals.append(0.0)
            continue
        coefficient = np.eye(indices.size) - no_refresh[source]
        rhs = pi @ no_refresh[source] + float(L) * (pi @ refresh[source])
        a_column, diagnostics = _solve_checked(
            coefficient.T,
            rhs,
            label=f"source-{source} VOQ-age system",
        )
        a_vector = np.asarray(a_column, dtype=float)
        residual = float(np.max(np.abs(a_vector @ coefficient - rhs)))
        a_vectors.append(a_vector)
        a_solve_diagnostics.append(diagnostics)
        a_residuals.append(residual)

    service_coefficient = np.eye(indices.size) - C
    service_rhs = pi @ C
    for source in range(N):
        service_rhs = service_rhs + (a_vectors[source] + pi) @ G[source]
    z_column, z_solve = _solve_checked(
        service_coefficient.T,
        service_rhs,
        label="in-service-age system",
    )
    z = np.asarray(z_column, dtype=float)
    service_residual = float(
        np.max(np.abs(z @ service_coefficient - service_rhs))
    )

    source_aoi = np.full(N, np.inf)
    source_diagnostics: list[SourceClassDiagnostics] = []
    for source in range(N):
        if not has_delivery_structure[source]:
            source_diagnostics.append(
                SourceClassDiagnostics(
                    source=source,
                    weight=float(w[source]),
                    refresh_rate=float(refresh_rates[source]),
                    delivery_rate=float(delivery_rates[source]),
                    aoi=np.inf,
                    stopped_spectral_radius=1.0,
                    stopped_first_residual=np.inf,
                    stopped_second_residual=np.inf,
                    delivery_hitting_identity=0.0,
                    delivery_hitting_identity_residual=1.0,
                    voq_age_residual=float(a_residuals[source]),
                    stopped_condition_number=np.inf,
                    voq_age_condition_number=float(
                        a_solve_diagnostics[source].condition_number
                    ),
                    starved=True,
                )
            )
            continue

        if delivery_rates[source] <= 0.0:
            raise ExactNumericalError(
                f"source-{source} has positive delivery structure but "
                f"nonpositive stationary delivery rate {delivery_rates[source]:.6g}"
            )

        Q = no_delivery[source]
        spectral_radius = _spectral_radius(Q)
        if not np.isfinite(spectral_radius):
            raise ExactNumericalError(
                f"source-{source} stopped-chain spectral radius is nonfinite"
            )
        if spectral_radius > 1.0 + SPECTRAL_RADIUS_OVERSHOOT_TOL:
            raise ExactNumericalError(
                f"source-{source} stopped-chain spectral radius "
                f"{spectral_radius:.17g} is materially greater than one"
            )

        stopped_coefficient = np.eye(indices.size) - Q
        m, m_solve = _solve_checked(
            stopped_coefficient,
            ones,
            label=f"source-{source} first stopped-chain system",
        )
        t, t_solve = _solve_checked(
            stopped_coefficient,
            m,
            label=f"source-{source} second stopped-chain system",
        )
        n = 2.0 * t - m
        first_residual = float(
            np.max(np.abs(stopped_coefficient @ m - ones))
        )
        second_residual = float(
            np.max(np.abs(stopped_coefficient @ t - m))
        )
        hitting_identity = float(pi @ delivery[source] @ m)
        hitting_residual = abs(hitting_identity - 1.0)
        if hitting_residual > RESIDUAL_TOL:
            raise ExactNumericalError(
                f"source-{source} delivery hitting identity failed"
            )

        h_value = (
            0.5 * float(pi @ delivery[source] @ n)
            + float((z + pi) @ D_old[source] @ m)
            + float((a_vectors[source] + pi) @ D_new[source] @ m)
            + 0.5
        )
        if not np.isfinite(h_value) or h_value < 0.0:
            raise ExactNumericalError(f"source-{source} AoI is invalid")
        source_aoi[source] = h_value
        source_diagnostics.append(
            SourceClassDiagnostics(
                source=source,
                weight=float(w[source]),
                refresh_rate=float(refresh_rates[source]),
                delivery_rate=float(delivery_rates[source]),
                aoi=h_value,
                stopped_spectral_radius=spectral_radius,
                stopped_first_residual=first_residual,
                stopped_second_residual=second_residual,
                delivery_hitting_identity=hitting_identity,
                delivery_hitting_identity_residual=hitting_residual,
                voq_age_residual=float(a_residuals[source]),
                stopped_condition_number=max(
                    m_solve.condition_number, t_solve.condition_number
                ),
                voq_age_condition_number=float(
                    a_solve_diagnostics[source].condition_number
                ),
                starved=False,
            )
        )

    if np.any(positive_weight_starved):
        objective = np.inf
    else:
        objective = float(
            sum(w[i] * source_aoi[i] for i in range(N) if w[i] > 0.0) / N
        )
    return RecurrentClassDiagnostics(
        state_indices=state_indices,
        absorption_probability=float(absorption_probability),
        stationary_distribution=_readonly_array_copy(pi),
        stationary_residual=stationary_residual,
        stationary_normalization_residual=normalization_residual,
        stationary_condition_number=stationary_solve.condition_number,
        service_age_residual=service_residual,
        service_age_condition_number=z_solve.condition_number,
        source_diagnostics=tuple(source_diagnostics),
        source_aoi=_readonly_array_copy(source_aoi),
        objective=objective,
    )


def evaluate_joint_gamma_srp_exact(
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
    w: Sequence[float],
    gamma: np.ndarray,
) -> ExactJointSRPEvaluation:
    """Evaluate the exact long-run weighted AoI for a supplied joint gamma."""

    cache = build_action_kernel_cache(N, L, p, mu)
    N = cache.N
    L = cache.L
    weights = np.asarray(w, dtype=float)
    if weights.shape != (N,) or np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("w must be a finite nonnegative vector with shape (N,)")

    mixed = mix_gamma_event_kernels(cache, gamma)
    graph = decompose_reachable_graph(cache.state_space, mixed)
    absorption, absorption_residual = _absorption_probabilities(
        mixed,
        graph,
        cache.state_space.canonical_index,
    )
    class_diagnostics = tuple(
        _evaluate_recurrent_class(
            N=N,
            L=L,
            w=weights,
            mixed=mixed,
            state_indices=members,
            absorption_probability=float(absorption[class_index]),
        )
        for class_index, members in enumerate(graph.closed_recurrent_classes)
        if absorption[class_index] > 0.0
    )
    if len(class_diagnostics) != len(graph.closed_recurrent_classes):
        raise ExactNumericalError("a reachable recurrent class was silently excluded")

    objective = 0.0
    finite = True
    source_aoi = np.zeros(N)
    refresh_rates = np.zeros(N)
    delivery_rates = np.zeros(N)
    for class_result in class_diagnostics:
        probability = class_result.absorption_probability
        refresh_rates += probability * np.asarray(
            [item.refresh_rate for item in class_result.source_diagnostics]
        )
        delivery_rates += probability * np.asarray(
            [item.delivery_rate for item in class_result.source_diagnostics]
        )
        for source in range(N):
            class_aoi = class_result.source_aoi[source]
            if np.isfinite(class_aoi):
                source_aoi[source] += probability * class_aoi
            else:
                source_aoi[source] = np.inf
        if np.isfinite(class_result.objective):
            objective += probability * class_result.objective
        else:
            finite = False
            objective = np.inf

    alpha_real = mixed.gamma.sum(axis=1)[1:]
    closed_form_refresh = alpha_real * np.asarray(p, dtype=float) / (
        1.0 + (L - 1.0) * float(alpha_real @ np.asarray(p, dtype=float))
    )
    residuals = [absorption_residual]
    for class_result in class_diagnostics:
        residuals.extend(
            [
                class_result.stationary_residual,
                class_result.stationary_normalization_residual,
                class_result.service_age_residual,
            ]
        )
        for source_result in class_result.source_diagnostics:
            if not source_result.starved:
                residuals.extend(
                    [
                        source_result.stopped_first_residual,
                        source_result.stopped_second_residual,
                        source_result.delivery_hitting_identity_residual,
                        source_result.voq_age_residual,
                    ]
                )
    max_residual = float(max(residuals, default=0.0))
    return ExactJointSRPEvaluation(
        gamma=_readonly_array_copy(mixed.gamma),
        objective=float(objective),
        source_aoi=_readonly_array_copy(source_aoi),
        refresh_rates=_readonly_array_copy(refresh_rates),
        delivery_rates=_readonly_array_copy(delivery_rates),
        closed_form_refresh_rates=_readonly_array_copy(closed_form_refresh),
        absorption_probabilities=_readonly_array_copy(absorption),
        absorption_residual=float(absorption_residual),
        graph=graph,
        recurrent_classes=class_diagnostics,
        max_residual=max_residual,
        finite=finite,
        status="finite" if finite else "positive-weight source starved",
    )


def evaluate_product_form_srp_exact(
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
    w: Sequence[float],
    alpha,
    beta,
) -> ExactJointSRPEvaluation:
    """Evaluate restricted product-form SRP under the original tandem dynamics."""

    cache = build_action_kernel_cache(N, L, p, mu)
    N = cache.N
    _, alpha_augmented = _validated_real_source_probabilities(alpha, N, "alpha")
    _, beta_augmented = _validated_real_source_probabilities(beta, N, "beta")
    gamma = np.outer(alpha_augmented, beta_augmented)
    return evaluate_joint_gamma_srp_exact(N, cache.L, p, mu, w, gamma)


def evaluate_fixed_upstream_stage2_srp_exact(
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
    w: Sequence[float],
    alpha,
    beta,
) -> ExactJointSRPEvaluation:
    """Evaluate supplied beta with alpha fixed, using product-form tandem SRP."""

    return evaluate_product_form_srp_exact(N, L, p, mu, w, alpha, beta)


__all__ = [
    "ExactJointSRPEvaluation",
    "ExactNumericalError",
    "LinearSolveDiagnostics",
    "RecurrentClassDiagnostics",
    "SourceClassDiagnostics",
    "evaluate_fixed_upstream_stage2_srp_exact",
    "evaluate_joint_gamma_srp_exact",
    "evaluate_product_form_srp_exact",
]
