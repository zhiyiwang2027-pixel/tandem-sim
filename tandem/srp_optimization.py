"""Deterministic multistart pilot optimization over the joint-gamma simplex."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .policies import joint_gamma_mass_tolerance, validate_joint_gamma_law
from .srp_exact import (
    ExactNumericalError,
    _readonly_array_copy,
    evaluate_joint_gamma_srp_exact,
)
from .srp_matrix import build_action_kernel_cache


EVALUATION_CATEGORIES = (
    "invalid_candidate",
    "mathematical_infinity",
    "numerical_failure",
    "finite_evaluation",
)


@dataclass(frozen=True)
class EvaluationCallCounts:
    invalid_candidate: int
    mathematical_infinity: int
    numerical_failure: int
    finite_evaluation: int


@dataclass(frozen=True)
class RestartOutcome:
    index: int
    label: str
    success: bool
    feasible: bool
    message: str
    iterations: int
    function_evaluations: int
    initial_objective: float
    optimizer_objective: float
    fresh_objective: float
    reevaluation_residual: float
    gamma: np.ndarray
    objective_call_counts: EvaluationCallCounts
    final_classification: str
    final_failure_message: str | None
    independently_feasible: bool
    independently_finite: bool


@dataclass(frozen=True)
class JointGammaOptimizationResult:
    gamma: np.ndarray
    objective: float
    optimizer_recorded_objective: float
    reevaluation_residual: float
    restarts: tuple[RestartOutcome, ...]
    seed: int
    label: str = "best feasible joint SRP found by multistart numerical optimization"
    selection_rule: str = (
        "minimum fresh exact objective among independently feasible and finite "
        "final candidates, regardless of scipy success"
    )


@dataclass(frozen=True)
class _CandidateEvaluation:
    classification: str
    objective: float
    failure_message: str | None


def _is_feasible_gamma_vector(vector: np.ndarray, N: int) -> bool:
    if vector.shape != ((N + 1) ** 2,) or np.any(~np.isfinite(vector)):
        return False
    if np.any(vector < 0.0) or np.any(vector > 1.0):
        return False
    tolerance = joint_gamma_mass_tolerance(vector.size)
    return abs(float(vector.sum()) - 1.0) <= tolerance


def _invalid_candidate_reason(vector: np.ndarray, N: int) -> str | None:
    if vector.shape != ((N + 1) ** 2,):
        return f"candidate must have shape ({(N + 1) ** 2},)"
    if np.any(~np.isfinite(vector)):
        return "candidate contains nonfinite entries"
    if np.any(vector < 0.0):
        return "candidate contains negative entries"
    if np.any(vector > 1.0):
        return "candidate contains entries above one"
    tolerance = joint_gamma_mass_tolerance(vector.size)
    residual = abs(float(vector.sum()) - 1.0)
    if residual > tolerance:
        return (
            f"candidate simplex residual {residual:.17g} exceeds "
            f"{tolerance:.17g}"
        )
    return None


def _evaluate_candidate(
    vector: np.ndarray,
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
    w: Sequence[float],
    *,
    penalty: float,
) -> _CandidateEvaluation:
    try:
        vector = np.asarray(vector, dtype=float)
    except (TypeError, ValueError) as exc:
        return _CandidateEvaluation(
            "invalid_candidate",
            penalty,
            f"{type(exc).__name__}: {exc}",
        )
    invalid_reason = _invalid_candidate_reason(vector, N)
    if invalid_reason is not None:
        return _CandidateEvaluation("invalid_candidate", penalty, invalid_reason)

    gamma = vector.reshape((N + 1, N + 1))
    try:
        evaluation = evaluate_joint_gamma_srp_exact(N, L, p, mu, w, gamma)
    except ValueError as exc:
        return _CandidateEvaluation(
            "invalid_candidate",
            penalty,
            f"ValueError: {exc}",
        )
    except (ExactNumericalError, np.linalg.LinAlgError) as exc:
        return _CandidateEvaluation(
            "numerical_failure",
            penalty,
            f"{type(exc).__name__}: {exc}",
        )
    if not evaluation.finite:
        return _CandidateEvaluation(
            "mathematical_infinity",
            penalty,
            evaluation.status,
        )
    if not np.isfinite(evaluation.objective):
        return _CandidateEvaluation(
            "numerical_failure",
            penalty,
            "finite evaluation returned a nonfinite objective",
        )
    return _CandidateEvaluation(
        "finite_evaluation",
        float(evaluation.objective),
        None,
    )


def _feasible_difference_gradient(
    vector: np.ndarray,
    objective,
) -> np.ndarray:
    """Finite differences along directions that preserve total gamma mass."""

    vector = np.asarray(vector, dtype=float)
    dimension = vector.size
    base_value = objective(vector)
    gradient = np.zeros(dimension)
    pivot = int(np.argmax(vector))
    nominal_step = 1e-5
    for coordinate in range(dimension):
        if coordinate == pivot:
            continue
        forward_step = min(
            nominal_step,
            float(vector[pivot]),
            float(1.0 - vector[coordinate]),
        )
        backward_step = min(
            nominal_step,
            float(vector[coordinate]),
            float(1.0 - vector[pivot]),
        )
        forward_value = backward_value = None
        if forward_step > 0.0:
            forward = vector.copy()
            forward[coordinate] += forward_step
            forward[pivot] -= forward_step
            forward_value = objective(forward)
        if backward_step > 0.0:
            backward = vector.copy()
            backward[coordinate] -= backward_step
            backward[pivot] += backward_step
            backward_value = objective(backward)
        if forward_value is not None and backward_value is not None:
            gradient[coordinate] = (
                forward_value - backward_value
            ) / (forward_step + backward_step)
        elif forward_value is not None:
            gradient[coordinate] = (forward_value - base_value) / forward_step
        elif backward_value is not None:
            gradient[coordinate] = (base_value - backward_value) / backward_step
    return gradient


def _source_biased_point(dimension: int, selected_index: int) -> np.ndarray:
    floor = 0.005
    point = np.full(dimension, floor)
    point[selected_index] = 1.0 - floor * (dimension - 1)
    return point


def _initializations(N: int, restart_count: int, seed: int):
    dimension = (N + 1) ** 2
    side = N + 1
    points: list[tuple[str, np.ndarray]] = []
    points.append(("uniform", np.full(dimension, 1.0 / dimension)))

    if N == 2:
        alpha_augmented = np.array([0.05, 0.475, 0.475])
        beta_augmented = np.array([0.05, 0.475, 0.475])
        points.append(
            (
                "dummy-light product form",
                np.outer(alpha_augmented, beta_augmented).ravel(),
            )
        )
        diagonal = np.zeros((side, side))
        diagonal[0, 0] = 0.02
        diagonal[1, 1] = 0.49
        diagonal[2, 2] = 0.49
        points.append(("source diagonal", diagonal.ravel()))
        for row, column in ((1, 1), (2, 2), (1, 2), (2, 1)):
            points.append(
                (
                    f"source-biased ({row},{column})",
                    _source_biased_point(dimension, row * side + column),
                )
            )
    else:
        product = np.outer(
            np.array([0.1, 0.9]),
            np.array([0.1, 0.9]),
        )
        points.append(("dummy-light product form", product.ravel()))
        points.append(("source-biased (1,1)", _source_biased_point(dimension, 3)))

    rng = np.random.default_rng(seed)
    while len(points) < restart_count:
        points.append(
            (
                f"Dirichlet {len(points)}",
                rng.dirichlet(np.ones(dimension)),
            )
        )
    return tuple(points[:restart_count])


def optimize_joint_gamma_srp_multistart(
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
    w: Sequence[float],
    *,
    restart_count: int = 16,
    seed: int = 202707,
    maxiter: int = 250,
    ftol: float = 1e-10,
) -> JointGammaOptimizationResult:
    """Return the best feasible joint SRP found by deterministic multistart SLSQP."""

    if restart_count < 12:
        raise ValueError("restart_count must be at least 12 for the pilot")
    cache = build_action_kernel_cache(N, L, p, mu)
    N = cache.N
    L = cache.L
    dimension = (N + 1) ** 2
    penalty = 1e9

    constraint = {
        "type": "eq",
        "fun": lambda vector: float(np.sum(vector) - 1.0),
        "jac": lambda vector: np.ones(dimension),
    }
    bounds = tuple((0.0, 1.0) for _ in range(dimension))
    outcomes: list[RestartOutcome] = []
    for index, (label, initial) in enumerate(_initializations(N, restart_count, seed)):
        validate_joint_gamma_law(initial.reshape((N + 1, N + 1)), expected_N=N)
        call_counts = {category: 0 for category in EVALUATION_CATEGORIES}

        def exact_objective(vector: np.ndarray) -> float:
            evaluated = _evaluate_candidate(
                vector,
                N,
                L,
                p,
                mu,
                w,
                penalty=penalty,
            )
            call_counts[evaluated.classification] += 1
            return evaluated.objective

        initial_objective = exact_objective(initial)
        result = minimize(
            exact_objective,
            initial,
            method="SLSQP",
            jac=lambda vector: _feasible_difference_gradient(
                vector,
                exact_objective,
            ),
            bounds=bounds,
            constraints=(constraint,),
            options={"maxiter": int(maxiter), "ftol": float(ftol), "disp": False},
        )
        candidate = np.asarray(result.x, dtype=float).copy()
        independently_feasible = _is_feasible_gamma_vector(candidate, N)
        final_evaluation = _evaluate_candidate(
            candidate,
            N,
            L,
            p,
            mu,
            w,
            penalty=penalty,
        )
        independently_finite = final_evaluation.classification == "finite_evaluation"
        fresh_objective = (
            final_evaluation.objective if independently_finite else np.inf
        )
        optimizer_objective = float(result.fun)
        reevaluation_residual = (
            abs(optimizer_objective - fresh_objective)
            if np.isfinite(fresh_objective) and np.isfinite(optimizer_objective)
            else np.inf
        )
        outcomes.append(
            RestartOutcome(
                index=index,
                label=label,
                success=bool(result.success),
                feasible=bool(independently_feasible and independently_finite),
                message=str(result.message),
                iterations=int(result.nit),
                function_evaluations=int(result.nfev),
                initial_objective=float(initial_objective),
                optimizer_objective=optimizer_objective,
                fresh_objective=float(fresh_objective),
                reevaluation_residual=float(reevaluation_residual),
                gamma=_readonly_array_copy(
                    candidate.reshape((N + 1, N + 1))
                ),
                objective_call_counts=EvaluationCallCounts(**call_counts),
                final_classification=final_evaluation.classification,
                final_failure_message=final_evaluation.failure_message,
                independently_feasible=bool(independently_feasible),
                independently_finite=bool(independently_finite),
            )
        )

    feasible_outcomes = [outcome for outcome in outcomes if outcome.feasible]
    if not feasible_outcomes:
        raise ExactNumericalError("no multistart restart returned a feasible finite gamma")
    best = min(feasible_outcomes, key=lambda outcome: outcome.fresh_objective)
    best_gamma = validate_joint_gamma_law(best.gamma, expected_N=N)
    fresh_best = evaluate_joint_gamma_srp_exact(N, L, p, mu, w, best_gamma)
    return JointGammaOptimizationResult(
        gamma=_readonly_array_copy(best_gamma),
        objective=float(fresh_best.objective),
        optimizer_recorded_objective=float(best.optimizer_objective),
        reevaluation_residual=abs(
            float(best.optimizer_objective) - float(fresh_best.objective)
        ),
        restarts=tuple(outcomes),
        seed=int(seed),
    )


__all__ = [
    "EvaluationCallCounts",
    "JointGammaOptimizationResult",
    "RestartOutcome",
    "optimize_joint_gamma_srp_multistart",
]
