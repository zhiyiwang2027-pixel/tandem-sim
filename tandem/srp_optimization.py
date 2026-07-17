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
    _validated_real_source_probabilities,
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
    reduced_variables: np.ndarray
    reduced_inequality_residual: float
    gamma_dummy_dummy: float
    alpha_dummy_mass: float
    beta_dummy_mass: float
    gamma_mass: float
    real_alpha_sum: float
    real_beta_sum: float
    minimum_gamma_entry: float
    exact_law_valid: bool


@dataclass(frozen=True)
class JointGammaOptimizationResult:
    gamma: np.ndarray
    alpha: np.ndarray
    alpha_augmented: np.ndarray
    beta: np.ndarray
    beta_augmented: np.ndarray
    objective: float
    optimizer_recorded_objective: float
    reevaluation_residual: float
    restarts: tuple[RestartOutcome, ...]
    seed: int
    reduced_inequality_residual: float
    gamma_dummy_dummy: float
    alpha_dummy_mass: float
    beta_dummy_mass: float
    gamma_mass: float
    real_alpha_sum: float
    real_beta_sum: float
    minimum_gamma_entry: float
    exact_law_valid: bool
    label: str = "best feasible joint SRP found by multistart numerical optimization"
    selection_rule: str = (
        "minimum fresh exact objective among independently feasible and finite "
        "final candidates, regardless of scipy success"
    )


@dataclass(frozen=True)
class ProductFormRestartOutcome:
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
    alpha_augmented: np.ndarray
    beta_augmented: np.ndarray
    gamma: np.ndarray
    objective_call_counts: EvaluationCallCounts
    final_classification: str
    final_failure_message: str | None
    independently_feasible: bool
    independently_finite: bool
    reduced_variables: np.ndarray
    reduced_inequality_residuals: tuple[float, float]
    alpha_dummy_mass: float
    beta_dummy_mass: float
    gamma_mass: float
    real_alpha_sum: float
    real_beta_sum: float
    minimum_gamma_entry: float
    exact_law_valid: bool


@dataclass(frozen=True)
class ProductFormOptimizationResult:
    alpha: np.ndarray
    alpha_augmented: np.ndarray
    beta: np.ndarray
    beta_augmented: np.ndarray
    gamma: np.ndarray
    objective: float
    optimizer_recorded_objective: float
    reevaluation_residual: float
    alpha_dummy_mass: float
    beta_dummy_mass: float
    alpha_simplex_residual: float
    beta_simplex_residual: float
    reduced_inequality_residuals: tuple[float, float]
    gamma_mass: float
    real_alpha_sum: float
    real_beta_sum: float
    minimum_gamma_entry: float
    exact_law_valid: bool
    restarts: tuple[ProductFormRestartOutcome, ...]
    seed: int
    selected_candidate_label: str
    finite: bool
    status: str
    label: str = (
        "best feasible product-form tandem SRP found by multistart numerical "
        "optimization"
    )
    selection_rule: str = (
        "minimum fresh exact objective among independently feasible and finite "
        "restart endpoints, regardless of scipy success"
    )


@dataclass(frozen=True)
class FixedUpstreamStage2OptimizationResult:
    alpha: np.ndarray
    alpha_augmented: np.ndarray
    beta: np.ndarray
    beta_augmented: np.ndarray
    gamma: np.ndarray
    objective: float
    optimizer_recorded_objective: float
    reevaluation_residual: float
    alpha_dummy_mass: float
    beta_dummy_mass: float
    beta_simplex_residual: float
    reduced_inequality_residual: float
    gamma_mass: float
    real_alpha_sum: float
    real_beta_sum: float
    minimum_gamma_entry: float
    exact_law_valid: bool
    restarts: tuple[ProductFormRestartOutcome, ...]
    seed: int
    selected_candidate_label: str
    finite: bool
    status: str
    label: str = "best feasible Stage-2 SRP found under fixed upstream alpha"
    selection_rule: str = (
        "minimum fresh exact objective among independently feasible and finite "
        "restart endpoints, regardless of scipy success"
    )


@dataclass(frozen=True)
class _CandidateEvaluation:
    classification: str
    objective: float
    failure_message: str | None


@dataclass(frozen=True)
class _GammaDiagnostics:
    gamma_dummy_dummy: float
    alpha_dummy_mass: float
    beta_dummy_mass: float
    gamma_mass: float
    real_alpha_sum: float
    real_beta_sum: float
    minimum_gamma_entry: float
    exact_law_valid: bool


def _invalid_reduced_reason(
    vector: np.ndarray,
    expected_size: int,
    name: str,
) -> str | None:
    if vector.shape != (expected_size,):
        return f"{name} must have shape ({expected_size},)"
    if np.any(~np.isfinite(vector)):
        return f"{name} contains nonfinite entries"
    if np.any(vector < 0.0):
        return f"{name} contains negative entries"
    if np.any(vector > 1.0):
        return f"{name} contains entries above one"
    residual = 1.0 - float(vector.sum())
    tolerance = joint_gamma_mass_tolerance(expected_size + 1)
    if residual < -tolerance:
        return (
            f"{name} residual {residual:.17g} is below -{tolerance:.17g}"
        )
    if residual < 0.0:
        return f"{name} residual {residual:.17g} is negative and cannot be repaired"
    return None


def _invalid_simplex_reason(probabilities: np.ndarray, name: str) -> str | None:
    if probabilities.ndim != 1 or probabilities.size < 2:
        return f"{name} must be a one-dimensional augmented simplex vector"
    if np.any(~np.isfinite(probabilities)):
        return f"{name} contains nonfinite entries"
    if np.any(probabilities < 0.0):
        return f"{name} contains negative entries"
    if np.any(probabilities > 1.0):
        return f"{name} contains entries above one"
    tolerance = joint_gamma_mass_tolerance(probabilities.size)
    residual = abs(float(probabilities.sum()) - 1.0)
    if residual > tolerance:
        return (
            f"{name} simplex residual {residual:.17g} exceeds "
            f"{tolerance:.17g}"
        )
    return None


def _joint_gamma_from_reduced(vector: np.ndarray, N: int) -> np.ndarray:
    """Insert the dummy/dummy residual without normalizing or repairing it."""

    vector = np.asarray(vector, dtype=float)
    expected_size = (N + 1) ** 2 - 1
    reason = _invalid_reduced_reason(vector, expected_size, "joint reduced candidate")
    if reason is not None:
        raise ValueError(reason)
    flat = np.empty(expected_size + 1, dtype=float)
    flat[0] = 1.0 - float(vector.sum())
    flat[1:] = vector
    gamma = flat.reshape((N + 1, N + 1))
    validate_joint_gamma_law(gamma, expected_N=N)
    alpha_augmented = gamma.sum(axis=1)
    beta_augmented = gamma.sum(axis=0)
    if float(alpha_augmented[1:].sum()) > 1.0:
        raise ValueError("joint candidate real BS marginal sums above one")
    if float(beta_augmented[1:].sum()) > 1.0:
        raise ValueError("joint candidate real ES marginal sums above one")
    return gamma


def _joint_gamma_to_reduced(gamma: np.ndarray, N: int) -> np.ndarray:
    """Drop gamma[0,0]; the inverse reconstruction makes it the residual."""

    validated = validate_joint_gamma_law(gamma, expected_N=N)
    reduced = validated.ravel()[1:].copy()
    _joint_gamma_from_reduced(reduced, N)
    return reduced


def _probabilities_from_reduced(
    probabilities: np.ndarray,
    N: int,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a dummy residual followed by unchanged real probabilities."""

    real = np.asarray(probabilities, dtype=float)
    reason = _invalid_reduced_reason(real, N, name)
    if reason is not None:
        raise ValueError(reason)
    augmented = np.concatenate(([1.0 - float(real.sum())], real))
    return real.copy(), augmented


def _product_law_from_reduced(
    vector: np.ndarray,
    N: int,
    fixed_alpha: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vector = np.asarray(vector, dtype=float)
    if fixed_alpha is None:
        if vector.shape != (2 * N,):
            raise ValueError(f"product reduced candidate must have shape ({2 * N},)")
        alpha, alpha_augmented = _probabilities_from_reduced(
            vector[:N], N, "alpha reduced candidate"
        )
        beta, beta_augmented = _probabilities_from_reduced(
            vector[N:], N, "beta reduced candidate"
        )
    else:
        alpha, alpha_augmented = _probabilities_from_reduced(
            fixed_alpha, N, "fixed alpha"
        )
        beta, beta_augmented = _probabilities_from_reduced(
            vector, N, "beta reduced candidate"
        )
    gamma = np.outer(alpha_augmented, beta_augmented)
    validate_joint_gamma_law(gamma, expected_N=N)
    return alpha, alpha_augmented, beta, beta_augmented, gamma


def _gamma_diagnostics(gamma: np.ndarray, N: int) -> _GammaDiagnostics:
    gamma = np.asarray(gamma, dtype=float)
    alpha_augmented = gamma.sum(axis=1)
    beta_augmented = gamma.sum(axis=0)
    try:
        validate_joint_gamma_law(gamma, expected_N=N)
    except ValueError:
        exact_law_valid = False
    else:
        exact_law_valid = True
    return _GammaDiagnostics(
        gamma_dummy_dummy=float(gamma[0, 0]),
        alpha_dummy_mass=float(alpha_augmented[0]),
        beta_dummy_mass=float(beta_augmented[0]),
        gamma_mass=float(gamma.sum()),
        real_alpha_sum=float(alpha_augmented[1:].sum()),
        real_beta_sum=float(beta_augmented[1:].sum()),
        minimum_gamma_entry=float(gamma.min()),
        exact_law_valid=exact_law_valid,
    )


def _evaluate_supplied_gamma(
    gamma: np.ndarray,
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
    w: Sequence[float],
    *,
    penalty: float,
) -> _CandidateEvaluation:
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
    try:
        gamma = _joint_gamma_from_reduced(vector, N)
    except ValueError as exc:
        return _CandidateEvaluation(
            "invalid_candidate",
            penalty,
            f"ValueError: {exc}",
        )
    return _evaluate_supplied_gamma(
        gamma,
        N,
        L,
        p,
        mu,
        w,
        penalty=penalty,
    )


def _evaluate_product_candidate(
    vector: np.ndarray,
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
    w: Sequence[float],
    *,
    penalty: float,
    fixed_alpha: np.ndarray | None = None,
) -> _CandidateEvaluation:
    try:
        vector = np.asarray(vector, dtype=float)
    except (TypeError, ValueError) as exc:
        return _CandidateEvaluation(
            "invalid_candidate",
            penalty,
            f"{type(exc).__name__}: {exc}",
        )
    try:
        _, _, _, _, gamma = _product_law_from_reduced(
            vector,
            N,
            fixed_alpha=fixed_alpha,
        )
    except ValueError as exc:
        return _CandidateEvaluation(
            "invalid_candidate",
            penalty,
            f"ValueError: {exc}",
        )
    return _evaluate_supplied_gamma(
        gamma,
        N,
        L,
        p,
        mu,
        w,
        penalty=penalty,
    )


def _inequality_feasible_difference_gradient(
    vector: np.ndarray,
    objective,
    blocks: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Finite differences that stay inside each real-probability inequality."""

    vector = np.asarray(vector, dtype=float)
    base_value = objective(vector)
    gradient = np.zeros(vector.size)
    nominal_step = 1e-5
    for start, stop in blocks:
        block = vector[start:stop]
        slack = max(0.0, 1.0 - float(block.sum()))
        for coordinate in range(start, stop):
            forward_step = min(
                nominal_step,
                slack,
                float(1.0 - vector[coordinate]),
            )
            backward_step = min(nominal_step, float(vector[coordinate]))
            forward_value = backward_value = None
            if forward_step > 0.0:
                forward = vector.copy()
                forward[coordinate] += forward_step
                forward_value = objective(forward)
            if backward_step > 0.0:
                backward = vector.copy()
                backward[coordinate] -= backward_step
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
        dummy_light = _equal_augmented_point(N, 0.1)
        product = np.outer(dummy_light, dummy_light)
        points.append(("dummy-light product form", product.ravel()))
        points.append(
            (
                "source-biased (1,1)",
                _source_biased_point(dimension, side + 1),
            )
        )

    rng = np.random.default_rng(seed)
    while len(points) < restart_count:
        points.append(
            (
                f"Dirichlet {len(points)}",
                rng.dirichlet(np.ones(dimension)),
            )
        )
    return tuple(
        (
            label,
            _joint_gamma_to_reduced(
                np.asarray(gamma_flat, dtype=float).reshape((side, side)),
                N,
            ),
        )
        for label, gamma_flat in points[:restart_count]
    )


def _equal_augmented_point(N: int, dummy_mass: float) -> np.ndarray:
    return np.concatenate(
        ([float(dummy_mass)], np.full(N, (1.0 - float(dummy_mass)) / N))
    )


def _biased_augmented_point(N: int, selected_source: int) -> np.ndarray:
    floor = 0.005
    point = np.full(N + 1, floor)
    point[selected_source + 1] = 1.0 - floor * N
    return point


def _validate_augmented_initialization(
    probabilities,
    N: int,
    name: str,
) -> np.ndarray:
    array = np.asarray(probabilities, dtype=float)
    if array.shape != (N + 1,):
        raise ValueError(f"{name} must have shape ({N + 1},)")
    reason = _invalid_simplex_reason(array, name)
    if reason is not None:
        raise ValueError(reason)
    return array.copy()


def _product_initializations(
    N: int,
    restart_count: int,
    seed: int,
    additional_initializations,
) -> tuple[tuple[str, np.ndarray], ...]:
    side = N + 1
    uniform = np.full(side, 1.0 / side)
    no_dummy = _equal_augmented_point(N, 0.0)
    points: list[tuple[str, np.ndarray]] = [
        ("uniform augmented", np.concatenate((uniform[1:], uniform[1:]))),
        ("no-dummy equal-source", np.concatenate((no_dummy[1:], no_dummy[1:]))),
    ]
    for label, alpha_augmented, beta_augmented in additional_initializations:
        alpha_array = _validate_augmented_initialization(
            alpha_augmented, N, f"{label} alpha_augmented"
        )
        beta_array = _validate_augmented_initialization(
            beta_augmented, N, f"{label} beta_augmented"
        )
        _probabilities_from_reduced(
            alpha_array[1:], N, f"{label} alpha reduced initialization"
        )
        _probabilities_from_reduced(
            beta_array[1:], N, f"{label} beta reduced initialization"
        )
        points.append(
            (str(label), np.concatenate((alpha_array[1:], beta_array[1:])))
        )
    for dummy_alpha, dummy_beta in (
        (0.05, 0.05),
        (0.20, 0.20),
        (0.50, 0.10),
        (0.10, 0.50),
    ):
        points.append(
            (
                f"dummy-positive ({dummy_alpha:g},{dummy_beta:g})",
                np.concatenate(
                    (
                        _equal_augmented_point(N, dummy_alpha)[1:],
                        _equal_augmented_point(N, dummy_beta)[1:],
                    )
                ),
            )
        )
    for source in range(N):
        biased = _biased_augmented_point(N, source)
        points.extend(
            [
                (
                    f"alpha source-{source} biased",
                    np.concatenate((biased[1:], no_dummy[1:])),
                ),
                (
                    f"beta source-{source} biased",
                    np.concatenate((no_dummy[1:], biased[1:])),
                ),
                (
                    f"both source-{source} biased",
                    np.concatenate((biased[1:], biased[1:])),
                ),
            ]
        )

    rng = np.random.default_rng(seed)
    while len(points) < restart_count:
        points.append(
            (
                f"Dirichlet product {len(points)}",
                np.concatenate(
                    (
                        rng.dirichlet(np.ones(side))[1:],
                        rng.dirichlet(np.ones(side))[1:],
                    )
                ),
            )
        )
    return tuple(points[:restart_count])


def _fixed_beta_initializations(
    N: int,
    restart_count: int,
    seed: int,
    additional_initializations,
) -> tuple[tuple[str, np.ndarray], ...]:
    side = N + 1
    points: list[tuple[str, np.ndarray]] = [
        ("uniform beta", np.full(side, 1.0 / side)[1:]),
        ("no-dummy equal-source beta", _equal_augmented_point(N, 0.0)[1:]),
    ]
    for label, beta_augmented in additional_initializations:
        points.append(
            (
                str(label),
                _validate_augmented_initialization(
                    beta_augmented, N, f"{label} beta_augmented"
                )[1:],
            )
        )
    points.extend(
        [
            ("dummy-positive beta 0.05", _equal_augmented_point(N, 0.05)[1:]),
            ("dummy-positive beta 0.25", _equal_augmented_point(N, 0.25)[1:]),
            ("dummy-positive beta 0.50", _equal_augmented_point(N, 0.50)[1:]),
        ]
    )
    points.extend(
        (f"source-{source} biased beta", _biased_augmented_point(N, source)[1:])
        for source in range(N)
    )
    rng = np.random.default_rng(seed)
    while len(points) < restart_count:
        points.append(
            (
                f"Dirichlet beta {len(points)}",
                rng.dirichlet(np.ones(side))[1:],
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
    full_dimension = (N + 1) ** 2
    dimension = full_dimension - 1
    penalty = 1e9

    constraint = {
        "type": "ineq",
        "fun": lambda vector: float(1.0 - np.sum(vector)),
        "jac": lambda vector: -np.ones(dimension),
    }
    bounds = tuple((0.0, 1.0) for _ in range(dimension))
    outcomes: list[RestartOutcome] = []
    for index, (label, initial) in enumerate(_initializations(N, restart_count, seed)):
        _joint_gamma_from_reduced(initial, N)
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
            jac=lambda vector: _inequality_feasible_difference_gradient(
                vector,
                exact_objective,
                ((0, dimension),),
            ),
            bounds=bounds,
            constraints=(constraint,),
            options={"maxiter": int(maxiter), "ftol": float(ftol), "disp": False},
        )
        candidate = np.asarray(result.x, dtype=float).copy()
        flat = np.empty(full_dimension, dtype=float)
        flat[0] = 1.0 - float(candidate.sum())
        flat[1:] = candidate
        candidate_gamma = flat.reshape((N + 1, N + 1))
        diagnostics = _gamma_diagnostics(candidate_gamma, N)
        try:
            reconstructed = _joint_gamma_from_reduced(candidate, N)
        except ValueError:
            independently_feasible = False
        else:
            independently_feasible = bool(
                diagnostics.exact_law_valid
                and diagnostics.real_alpha_sum <= 1.0
                and diagnostics.real_beta_sum <= 1.0
                and np.array_equal(reconstructed, candidate_gamma)
            )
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
                gamma=_readonly_array_copy(candidate_gamma),
                objective_call_counts=EvaluationCallCounts(**call_counts),
                final_classification=final_evaluation.classification,
                final_failure_message=final_evaluation.failure_message,
                independently_feasible=bool(independently_feasible),
                independently_finite=bool(independently_finite),
                reduced_variables=_readonly_array_copy(candidate),
                reduced_inequality_residual=float(candidate_gamma[0, 0]),
                gamma_dummy_dummy=diagnostics.gamma_dummy_dummy,
                alpha_dummy_mass=diagnostics.alpha_dummy_mass,
                beta_dummy_mass=diagnostics.beta_dummy_mass,
                gamma_mass=diagnostics.gamma_mass,
                real_alpha_sum=diagnostics.real_alpha_sum,
                real_beta_sum=diagnostics.real_beta_sum,
                minimum_gamma_entry=diagnostics.minimum_gamma_entry,
                exact_law_valid=diagnostics.exact_law_valid,
            )
        )

    feasible_outcomes = [outcome for outcome in outcomes if outcome.feasible]
    if not feasible_outcomes:
        raise ExactNumericalError("no multistart restart returned a feasible finite gamma")
    best = min(feasible_outcomes, key=lambda outcome: outcome.fresh_objective)
    best_gamma = validate_joint_gamma_law(best.gamma, expected_N=N)
    fresh_best = evaluate_joint_gamma_srp_exact(N, L, p, mu, w, best_gamma)
    alpha_augmented = best_gamma.sum(axis=1)
    beta_augmented = best_gamma.sum(axis=0)
    diagnostics = _gamma_diagnostics(best_gamma, N)
    return JointGammaOptimizationResult(
        gamma=_readonly_array_copy(best_gamma),
        alpha=_readonly_array_copy(alpha_augmented[1:]),
        alpha_augmented=_readonly_array_copy(alpha_augmented),
        beta=_readonly_array_copy(beta_augmented[1:]),
        beta_augmented=_readonly_array_copy(beta_augmented),
        objective=float(fresh_best.objective),
        optimizer_recorded_objective=float(best.optimizer_objective),
        reevaluation_residual=abs(
            float(best.optimizer_objective) - float(fresh_best.objective)
        ),
        restarts=tuple(outcomes),
        seed=int(seed),
        reduced_inequality_residual=float(best_gamma[0, 0]),
        gamma_dummy_dummy=diagnostics.gamma_dummy_dummy,
        alpha_dummy_mass=diagnostics.alpha_dummy_mass,
        beta_dummy_mass=diagnostics.beta_dummy_mass,
        gamma_mass=diagnostics.gamma_mass,
        real_alpha_sum=diagnostics.real_alpha_sum,
        real_beta_sum=diagnostics.real_beta_sum,
        minimum_gamma_entry=diagnostics.minimum_gamma_entry,
        exact_law_valid=diagnostics.exact_law_valid,
    )


def _run_product_form_restarts(
    *,
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
    w: Sequence[float],
    initializations: Sequence[tuple[str, np.ndarray]],
    maxiter: int,
    ftol: float,
    fixed_alpha: np.ndarray | None,
) -> tuple[
    tuple[ProductFormRestartOutcome, ...],
    tuple[tuple[str, np.ndarray, _CandidateEvaluation], ...],
]:
    penalty = 1e9
    if fixed_alpha is None:
        dimension = 2 * N
        blocks = ((0, N), (N, 2 * N))
        constraints = (
            {
                "type": "ineq",
                "fun": lambda vector: float(1.0 - np.sum(vector[:N])),
                "jac": lambda vector: np.concatenate(
                    (-np.ones(N), np.zeros(N))
                ),
            },
            {
                "type": "ineq",
                "fun": lambda vector: float(1.0 - np.sum(vector[N:])),
                "jac": lambda vector: np.concatenate(
                    (np.zeros(N), -np.ones(N))
                ),
            },
        )
    else:
        dimension = N
        blocks = ((0, N),)
        constraints = (
            {
                "type": "ineq",
                "fun": lambda vector: float(1.0 - np.sum(vector)),
                "jac": lambda vector: -np.ones(N),
            },
        )

    bounds = tuple((0.0, 1.0) for _ in range(dimension))
    outcomes: list[ProductFormRestartOutcome] = []
    initial_records: list[tuple[str, np.ndarray, _CandidateEvaluation]] = []
    for index, (label, initial) in enumerate(initializations):
        initial = np.asarray(initial, dtype=float).copy()
        initial_evaluation = _evaluate_product_candidate(
            initial,
            N,
            L,
            p,
            mu,
            w,
            penalty=penalty,
            fixed_alpha=fixed_alpha,
        )
        initial_records.append((label, initial.copy(), initial_evaluation))
        call_counts = {category: 0 for category in EVALUATION_CATEGORIES}

        def exact_objective(vector: np.ndarray) -> float:
            evaluated = _evaluate_product_candidate(
                vector,
                N,
                L,
                p,
                mu,
                w,
                penalty=penalty,
                fixed_alpha=fixed_alpha,
            )
            call_counts[evaluated.classification] += 1
            return evaluated.objective

        initial_objective = exact_objective(initial)
        result = minimize(
            exact_objective,
            initial,
            method="SLSQP",
            jac=lambda vector: _inequality_feasible_difference_gradient(
                vector,
                exact_objective,
                blocks,
            ),
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": int(maxiter), "ftol": float(ftol), "disp": False},
        )
        candidate = np.asarray(result.x, dtype=float).copy()
        final_evaluation = _evaluate_product_candidate(
            candidate,
            N,
            L,
            p,
            mu,
            w,
            penalty=penalty,
            fixed_alpha=fixed_alpha,
        )
        if fixed_alpha is None:
            alpha = candidate[:N]
            beta = candidate[N:]
        else:
            alpha = np.asarray(fixed_alpha, dtype=float)
            beta = candidate
        alpha_augmented = np.concatenate(
            ([1.0 - float(alpha.sum())], alpha)
        )
        beta_augmented = np.concatenate(
            ([1.0 - float(beta.sum())], beta)
        )
        gamma = np.outer(alpha_augmented, beta_augmented)
        diagnostics = _gamma_diagnostics(gamma, N)
        try:
            reconstructed = _product_law_from_reduced(
                candidate,
                N,
                fixed_alpha=fixed_alpha,
            )
        except ValueError:
            independently_feasible = False
        else:
            independently_feasible = bool(
                diagnostics.exact_law_valid
                and diagnostics.real_alpha_sum <= 1.0
                and diagnostics.real_beta_sum <= 1.0
                and np.array_equal(reconstructed[4], gamma)
            )
        independently_finite = final_evaluation.classification == "finite_evaluation"
        fresh_objective = (
            final_evaluation.objective if independently_finite else np.inf
        )
        optimizer_objective = float(result.fun)
        reevaluation_residual = (
            abs(optimizer_objective - fresh_objective)
            if np.isfinite(optimizer_objective) and np.isfinite(fresh_objective)
            else np.inf
        )
        outcomes.append(
            ProductFormRestartOutcome(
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
                alpha_augmented=_readonly_array_copy(alpha_augmented),
                beta_augmented=_readonly_array_copy(beta_augmented),
                gamma=_readonly_array_copy(gamma),
                objective_call_counts=EvaluationCallCounts(**call_counts),
                final_classification=final_evaluation.classification,
                final_failure_message=final_evaluation.failure_message,
                independently_feasible=bool(independently_feasible),
                independently_finite=bool(independently_finite),
                reduced_variables=_readonly_array_copy(candidate),
                reduced_inequality_residuals=(
                    float(alpha_augmented[0]),
                    float(beta_augmented[0]),
                ),
                alpha_dummy_mass=float(alpha_augmented[0]),
                beta_dummy_mass=float(beta_augmented[0]),
                gamma_mass=diagnostics.gamma_mass,
                real_alpha_sum=float(alpha.sum()),
                real_beta_sum=float(beta.sum()),
                minimum_gamma_entry=diagnostics.minimum_gamma_entry,
                exact_law_valid=diagnostics.exact_law_valid,
            )
        )
    return tuple(outcomes), tuple(initial_records)


def _select_product_candidate(
    outcomes: Sequence[ProductFormRestartOutcome],
):
    candidates = []
    for outcome in outcomes:
        if outcome.feasible:
            candidates.append(
                (
                    outcome.fresh_objective,
                    f"restart endpoint: {outcome.label}",
                    np.asarray(outcome.alpha_augmented),
                    np.asarray(outcome.beta_augmented),
                    outcome.optimizer_objective,
                    outcome.reevaluation_residual,
                )
            )
    if not candidates:
        return None
    return min(candidates, key=lambda candidate: candidate[0])


def optimize_product_form_srp_multistart(
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
    w: Sequence[float],
    *,
    restart_count: int = 20,
    seed: int = 202708,
    maxiter: int = 250,
    ftol: float = 1e-10,
    additional_initializations: Sequence[
        tuple[str, Sequence[float], Sequence[float]]
    ] = (),
) -> ProductFormOptimizationResult:
    """Find the best feasible product-form tandem SRP in deterministic restarts."""

    if restart_count < 20:
        raise ValueError("restart_count must be at least 20")
    cache = build_action_kernel_cache(N, L, p, mu)
    N = cache.N
    L = cache.L
    initializations = _product_initializations(
        N,
        restart_count,
        seed,
        additional_initializations,
    )
    outcomes, initial_records = _run_product_form_restarts(
        N=N,
        L=L,
        p=p,
        mu=mu,
        w=w,
        initializations=initializations,
        maxiter=maxiter,
        ftol=ftol,
        fixed_alpha=None,
    )
    selected = _select_product_candidate(outcomes)
    if selected is None:
        raise ExactNumericalError(
            "no product-form restart or initial point returned a feasible finite law"
        )
    (
        _,
        selected_label,
        alpha_augmented,
        beta_augmented,
        optimizer_objective,
        _,
    ) = selected
    gamma = np.outer(alpha_augmented, beta_augmented)
    fresh = evaluate_joint_gamma_srp_exact(N, L, p, mu, w, gamma)
    diagnostics = _gamma_diagnostics(gamma, N)
    return ProductFormOptimizationResult(
        alpha=_readonly_array_copy(alpha_augmented[1:]),
        alpha_augmented=_readonly_array_copy(alpha_augmented),
        beta=_readonly_array_copy(beta_augmented[1:]),
        beta_augmented=_readonly_array_copy(beta_augmented),
        gamma=_readonly_array_copy(gamma),
        objective=float(fresh.objective),
        optimizer_recorded_objective=float(optimizer_objective),
        reevaluation_residual=abs(float(optimizer_objective) - fresh.objective),
        alpha_dummy_mass=float(alpha_augmented[0]),
        beta_dummy_mass=float(beta_augmented[0]),
        alpha_simplex_residual=abs(float(np.sum(alpha_augmented)) - 1.0),
        beta_simplex_residual=abs(float(np.sum(beta_augmented)) - 1.0),
        reduced_inequality_residuals=(
            float(alpha_augmented[0]),
            float(beta_augmented[0]),
        ),
        gamma_mass=diagnostics.gamma_mass,
        real_alpha_sum=float(alpha_augmented[1:].sum()),
        real_beta_sum=float(beta_augmented[1:].sum()),
        minimum_gamma_entry=diagnostics.minimum_gamma_entry,
        exact_law_valid=diagnostics.exact_law_valid,
        restarts=outcomes,
        seed=int(seed),
        selected_candidate_label=selected_label,
        finite=True,
        status="finite",
    )


def optimize_stage2_srp_fixed_upstream_multistart(
    N: int,
    L: int,
    p: Sequence[float],
    mu: float,
    w: Sequence[float],
    alpha,
    *,
    restart_count: int = 16,
    seed: int = 202709,
    maxiter: int = 250,
    ftol: float = 1e-10,
    additional_beta_initializations: Sequence[
        tuple[str, Sequence[float]]
    ] = (),
) -> FixedUpstreamStage2OptimizationResult:
    """Optimize beta only while preserving the supplied upstream alpha exactly."""

    if restart_count < 16:
        raise ValueError("restart_count must be at least 16")
    cache = build_action_kernel_cache(N, L, p, mu)
    N = cache.N
    L = cache.L
    alpha_real, alpha_augmented = _validated_real_source_probabilities(
        alpha, N, "alpha"
    )
    weights = np.asarray(w, dtype=float)
    if (
        weights.shape != (N,)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
    ):
        raise ValueError("w must be a finite nonnegative vector with shape (N,)")
    fixed_alpha_structurally_starves = bool(
        np.any((weights > 0.0) & (alpha_real == 0.0))
    )
    initializations = _fixed_beta_initializations(
        N,
        restart_count,
        seed,
        additional_beta_initializations,
    )
    outcomes, initial_records = _run_product_form_restarts(
        N=N,
        L=L,
        p=p,
        mu=mu,
        w=w,
        initializations=initializations,
        maxiter=maxiter,
        ftol=ftol,
        fixed_alpha=alpha_real,
    )
    selected = _select_product_candidate(outcomes)
    if selected is None:
        mathematical = [
            record
            for record in initial_records
            if record[2].classification == "mathematical_infinity"
        ]
        if not fixed_alpha_structurally_starves or not mathematical:
            raise ExactNumericalError(
                "no fixed-upstream beta restart or initial point returned a "
                "feasible finite law"
            )
        label, beta, _ = mathematical[0]
        _, beta_augmented = _probabilities_from_reduced(
            beta, N, "mathematically infinite beta"
        )
        gamma = np.outer(alpha_augmented, beta_augmented)
        diagnostics = _gamma_diagnostics(gamma, N)
        return FixedUpstreamStage2OptimizationResult(
            alpha=_readonly_array_copy(alpha_real),
            alpha_augmented=_readonly_array_copy(alpha_augmented),
            beta=_readonly_array_copy(beta_augmented[1:]),
            beta_augmented=_readonly_array_copy(beta_augmented),
            gamma=_readonly_array_copy(gamma),
            objective=np.inf,
            optimizer_recorded_objective=np.inf,
            reevaluation_residual=np.inf,
            alpha_dummy_mass=float(alpha_augmented[0]),
            beta_dummy_mass=float(beta_augmented[0]),
            beta_simplex_residual=abs(float(np.sum(beta_augmented)) - 1.0),
            reduced_inequality_residual=float(beta_augmented[0]),
            gamma_mass=diagnostics.gamma_mass,
            real_alpha_sum=float(alpha_real.sum()),
            real_beta_sum=float(beta_augmented[1:].sum()),
            minimum_gamma_entry=diagnostics.minimum_gamma_entry,
            exact_law_valid=diagnostics.exact_law_valid,
            restarts=outcomes,
            seed=int(seed),
            selected_candidate_label=f"mathematically infinite initial point: {label}",
            finite=False,
            status=(
                "fixed upstream alpha starves a positive-weight source; "
                "objective is infinite for every beta"
            ),
        )

    (
        _,
        selected_label,
        _,
        beta_augmented,
        optimizer_objective,
        _,
    ) = selected
    gamma = np.outer(alpha_augmented, beta_augmented)
    fresh = evaluate_joint_gamma_srp_exact(N, L, p, mu, w, gamma)
    diagnostics = _gamma_diagnostics(gamma, N)
    return FixedUpstreamStage2OptimizationResult(
        alpha=_readonly_array_copy(alpha_real),
        alpha_augmented=_readonly_array_copy(alpha_augmented),
        beta=_readonly_array_copy(beta_augmented[1:]),
        beta_augmented=_readonly_array_copy(beta_augmented),
        gamma=_readonly_array_copy(gamma),
        objective=float(fresh.objective),
        optimizer_recorded_objective=float(optimizer_objective),
        reevaluation_residual=abs(float(optimizer_objective) - fresh.objective),
        alpha_dummy_mass=float(alpha_augmented[0]),
        beta_dummy_mass=float(beta_augmented[0]),
        beta_simplex_residual=abs(float(np.sum(beta_augmented)) - 1.0),
        reduced_inequality_residual=float(beta_augmented[0]),
        gamma_mass=diagnostics.gamma_mass,
        real_alpha_sum=float(alpha_real.sum()),
        real_beta_sum=float(beta_augmented[1:].sum()),
        minimum_gamma_entry=diagnostics.minimum_gamma_entry,
        exact_law_valid=diagnostics.exact_law_valid,
        restarts=outcomes,
        seed=int(seed),
        selected_candidate_label=selected_label,
        finite=True,
        status="finite",
    )


__all__ = [
    "EvaluationCallCounts",
    "FixedUpstreamStage2OptimizationResult",
    "JointGammaOptimizationResult",
    "ProductFormOptimizationResult",
    "ProductFormRestartOutcome",
    "RestartOutcome",
    "optimize_joint_gamma_srp_multistart",
    "optimize_product_form_srp_multistart",
    "optimize_stage2_srp_fixed_upstream_multistart",
]
