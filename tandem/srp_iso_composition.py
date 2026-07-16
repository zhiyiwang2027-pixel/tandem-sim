"""Exact isolated-Stage-1 plus fixed-upstream Stage-2 SRP composition.

The first stage solves the established isolated Stage-1 SRP refresh-rate
program.  Its refresh rates are mapped to intended real-source probabilities
by the exact inverse formula, without normalization or probability repair.
The second stage then optimizes only its intended-action marginal while the
upstream marginal is held fixed under the original tandem dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .rate_optimizer import solve_iso1_srp_rate_kkt
from .srp_exact import (
    ExactJointSRPEvaluation,
    _readonly_array_copy,
    evaluate_joint_gamma_srp_exact,
)
from .srp_optimization import (
    FixedUpstreamStage2OptimizationResult,
    optimize_stage2_srp_fixed_upstream_multistart,
)


MAPPING_TOL = 1e-11


@dataclass(frozen=True)
class IsolatedStage1SRPResult:
    """Strict representation of the established isolated Stage-1 optimum."""

    lambda_q_opt: np.ndarray
    alpha_real: np.ndarray
    alpha_augmented: np.ndarray
    alpha_dummy: float
    isolated_stage1_objective: float
    resource_coefficients: np.ndarray
    resource_usage: float
    resource_slack: float
    denominator: float
    kappa: float
    kkt_multiplier: float
    kkt_stationarity_residual: float
    kkt_complementarity_residual: float
    inverse_mapping_residuals: np.ndarray
    forward_mapping_residuals: np.ndarray
    label: str = "optimal isolated Stage-1 SRP"


@dataclass(frozen=True)
class Iso1PlusStage2SRPResult:
    """Sequential Iso1 plus exact fixed-upstream Stage-2 optimization result."""

    lambda_q_iso1: np.ndarray
    alpha_iso1: np.ndarray
    alpha_iso1_augmented: np.ndarray
    beta_iso2: np.ndarray
    beta_iso2_augmented: np.ndarray
    gamma_iso1plus2: np.ndarray
    isolated_stage1_objective: float
    exact_tandem_objective: float
    fresh_reevaluation_residual: float
    stage1: IsolatedStage1SRPResult
    stage2: FixedUpstreamStage2OptimizationResult
    exact_evaluation: ExactJointSRPEvaluation
    finite: bool
    status: str
    label: str = "Optimal Iso1 + Fixed-Upstream-Optimal Stage2 SRP"


def _strict_positive_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an integer")
    integer = int(value)
    if integer < 1:
        raise ValueError(f"{name} must be at least one")
    return integer


def _validated_stage1_inputs(
    N,
    L,
    p: Sequence[float],
    w: Sequence[float],
) -> tuple[int, int, np.ndarray, np.ndarray]:
    N = _strict_positive_integer(N, "N")
    L = _strict_positive_integer(L, "L")
    try:
        probabilities = np.asarray(p, dtype=float)
        weights = np.asarray(w, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("p and w must be finite vectors with shape (N,)") from exc
    if probabilities.shape != (N,) or weights.shape != (N,):
        raise ValueError("p and w must have shape (N,)")
    if np.any(~np.isfinite(probabilities)) or np.any(
        (probabilities <= 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("each p_i must lie in (0,1]")
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("all isolated Stage-1 weights must be finite and positive")
    return N, L, probabilities.copy(), weights.copy()


def _strict_refresh_rates_to_alpha(
    lambda_q: np.ndarray,
    p: np.ndarray,
    L: int,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Apply the exact inverse refresh-rate map without modifying its input."""

    rates = np.asarray(lambda_q, dtype=float)
    if rates.shape != p.shape or np.any(~np.isfinite(rates)) or np.any(rates < 0.0):
        raise ValueError("lambda_q must be a finite nonnegative vector matching p")
    denominator = 1.0 - (L - 1.0) * float(rates.sum())
    if denominator <= 0.0:
        raise ValueError("the lambda-to-alpha denominator must be positive")
    alpha = rates / (p * denominator)
    if np.any(~np.isfinite(alpha)) or np.any(alpha < 0.0):
        raise ValueError("the strict lambda-to-alpha mapping is invalid")
    alpha_sum = float(alpha.sum())
    if alpha_sum > 1.0:
        raise ValueError(
            f"the strict lambda-to-alpha mapping has alpha sum {alpha_sum:.17g} > 1"
        )
    alpha_augmented = np.concatenate(([1.0 - alpha_sum], alpha))
    inverse_residuals = alpha * p * denominator - rates
    forward = alpha * p / (1.0 + (L - 1.0) * float(alpha @ p))
    forward_residuals = forward - rates
    scale = max(1.0, float(np.max(np.abs(rates), initial=0.0)))
    if max(
        float(np.max(np.abs(inverse_residuals), initial=0.0)),
        float(np.max(np.abs(forward_residuals), initial=0.0)),
    ) > MAPPING_TOL * scale:
        raise RuntimeError("strict isolated Stage-1 inverse mapping residual is too large")
    return (
        alpha.copy(),
        alpha_augmented,
        float(denominator),
        inverse_residuals,
        forward_residuals,
    )


def compute_optimal_isolated_stage1_srp(
    N,
    L,
    p: Sequence[float],
    w: Sequence[float],
) -> IsolatedStage1SRPResult:
    r"""Compute the established isolated Stage-1 optimal refresh-rate SRP.

    The optimized rate program is

    .. math::

       \min_{\lambda>0}\ \sum_i w_i/\lambda_i
       + \frac{L(L-1)}2(\sum_iw_i)(\sum_i\lambda_i),

    subject to ``sum_i (L-1+1/p_i) lambda_i <= 1``.
    """

    N, L, probabilities, weights = _validated_stage1_inputs(N, L, p, w)
    lambda_q, solver_info = solve_iso1_srp_rate_kkt(L, probabilities, weights)
    lambda_q = np.asarray(lambda_q, dtype=float)
    if lambda_q.shape != (N,) or np.any(~np.isfinite(lambda_q)):
        raise RuntimeError("isolated Stage-1 solver returned invalid rates")
    if np.any(lambda_q <= 0.0):
        raise RuntimeError("every positive-weight source must have positive refresh rate")

    coefficients = (L - 1.0) + 1.0 / probabilities
    resource_usage = float(coefficients @ lambda_q)
    if resource_usage > 1.0:
        raise RuntimeError(
            "isolated Stage-1 solver returned a strictly infeasible refresh-rate vector"
        )
    alpha, alpha_augmented, denominator, inverse_residuals, forward_residuals = (
        _strict_refresh_rates_to_alpha(lambda_q, probabilities, L)
    )

    kappa = 0.5 * L * (L - 1.0) * float(weights.sum())
    multiplier = float(solver_info["nu_iso1_srp"])
    stationarity = -weights / lambda_q**2 + kappa + multiplier * coefficients
    complementarity = multiplier * (1.0 - resource_usage)
    objective = float(np.sum(weights / lambda_q) + kappa * lambda_q.sum())

    return IsolatedStage1SRPResult(
        lambda_q_opt=_readonly_array_copy(lambda_q),
        alpha_real=_readonly_array_copy(alpha),
        alpha_augmented=_readonly_array_copy(alpha_augmented),
        alpha_dummy=float(alpha_augmented[0]),
        isolated_stage1_objective=objective,
        resource_coefficients=_readonly_array_copy(coefficients),
        resource_usage=resource_usage,
        resource_slack=float(1.0 - resource_usage),
        denominator=denominator,
        kappa=float(kappa),
        kkt_multiplier=multiplier,
        kkt_stationarity_residual=float(np.max(np.abs(stationarity))),
        kkt_complementarity_residual=float(abs(complementarity)),
        inverse_mapping_residuals=_readonly_array_copy(inverse_residuals),
        forward_mapping_residuals=_readonly_array_copy(forward_residuals),
    )


def optimize_iso1_plus_stage2_srp(
    N,
    L,
    p: Sequence[float],
    mu: float,
    w: Sequence[float],
    *,
    restart_count: int = 16,
    seed: int = 202710,
    maxiter: int = 250,
    ftol: float = 1e-10,
    additional_beta_initializations: Sequence[
        tuple[str, Sequence[float]]
    ] = (),
) -> Iso1PlusStage2SRPResult:
    """Compose strict Iso1 with exact beta optimization under fixed alpha."""

    stage1 = compute_optimal_isolated_stage1_srp(N, L, p, w)
    stage2 = optimize_stage2_srp_fixed_upstream_multistart(
        N,
        L,
        p,
        mu,
        w,
        stage1.alpha_real,
        restart_count=restart_count,
        seed=seed,
        maxiter=maxiter,
        ftol=ftol,
        additional_beta_initializations=additional_beta_initializations,
    )
    if not np.array_equal(stage2.alpha, stage1.alpha_real):
        raise RuntimeError("fixed-upstream optimizer altered the strict Iso1 alpha")

    gamma = np.outer(stage1.alpha_augmented, stage2.beta_augmented)
    if not np.array_equal(gamma, stage2.gamma):
        raise RuntimeError("fixed-upstream optimizer returned a different product law")
    exact = evaluate_joint_gamma_srp_exact(N, L, p, mu, w, gamma)
    finite = bool(stage2.finite and exact.finite and np.isfinite(exact.objective))
    residual = (
        abs(float(stage2.objective) - float(exact.objective))
        if np.isfinite(stage2.objective) and np.isfinite(exact.objective)
        else np.inf
    )
    status = "finite" if finite else exact.status
    return Iso1PlusStage2SRPResult(
        lambda_q_iso1=_readonly_array_copy(stage1.lambda_q_opt),
        alpha_iso1=_readonly_array_copy(stage1.alpha_real),
        alpha_iso1_augmented=_readonly_array_copy(stage1.alpha_augmented),
        beta_iso2=_readonly_array_copy(stage2.beta),
        beta_iso2_augmented=_readonly_array_copy(stage2.beta_augmented),
        gamma_iso1plus2=_readonly_array_copy(gamma),
        isolated_stage1_objective=stage1.isolated_stage1_objective,
        exact_tandem_objective=float(exact.objective),
        fresh_reevaluation_residual=float(residual),
        stage1=stage1,
        stage2=stage2,
        exact_evaluation=exact,
        finite=finite,
        status=status,
    )


__all__ = [
    "Iso1PlusStage2SRPResult",
    "IsolatedStage1SRPResult",
    "compute_optimal_isolated_stage1_srp",
    "optimize_iso1_plus_stage2_srp",
]
