from __future__ import annotations

from typing import Tuple

import numpy as np

from .rate_optimizer import (
    iso1_params_v3,
    iso1_srp_params_v3,
    iso2_lambda_params_v3,
    iso2_params_v3,
    joint_params_v3,
    lb_bsside_v3,
    lb_dest_iso2_relaxed_v3,
    lb_dest_joint_v3,
    rate_to_srp_alpha,
    rate_to_srp_beta,
)

# =====================================================================
# Controllers with stage-specific policy RNG and unbiased tie-breaking
# =====================================================================

def _random_argmax(values: np.ndarray, feasible: np.ndarray, rng) -> Tuple[int, float]:
    masked = np.where(feasible, values, -np.inf)
    vmax = float(np.max(masked))
    if not np.isfinite(vmax):
        return -1, vmax
    ties = np.flatnonzero(feasible & np.isclose(values, vmax, rtol=1e-12, atol=1e-12))
    return int(rng.choice(ties)), vmax


class JointBSV3:
    def __init__(self, P): self.P = P
    def bs(self, sim):
        P, Aq = self.P, sim.Aq
        W = P["p"] * (P["vP"] * Aq - (P["L"] - 1.0) / P["L"] * (P["vR"] * Aq).sum())
        i, vmax = _random_argmax(W, np.ones(sim.N, bool), sim.rng_policy_bs)
        return i if vmax > 0.0 else -1


class IsoBSV3:
    def __init__(self, P): self.P = P
    def bs(self, sim):
        P, Aq = self.P, sim.Aq
        W = P["p"] * (P["vP"] * Aq - (P["L"] - 1.0) * (P["w"] * Aq).sum())
        i, vmax = _random_argmax(W, np.ones(sim.N, bool), sim.rng_policy_bs)
        return i if vmax > 0.0 else -1


def _es_maxweight_v3(sim, weight, vE):
    Q = sim.V * (sim.h - sim.Aq)
    common = (1.0 - sim.mu) * float((vE * Q).sum())
    W = weight * Q - common
    i, vmax = _random_argmax(W, sim.V, sim.rng_policy_es)
    return i if vmax > 0.0 else -1


class JointESV3:
    def __init__(self, P):
        self.P = P
        self.weight = P["mu"] * P["vh"] + (1.0 - P["mu"]) * P["vY"] - P["vQ"]
    def es(self, sim): return _es_maxweight_v3(sim, self.weight, self.P["vE"])


class IsoESV3:
    def __init__(self, P):
        self.P = P
        self.weight = P["A"] * P["w"] / P["qd"]
    def es(self, sim): return _es_maxweight_v3(sim, self.weight, self.P["vE"])


class SRPBSV3:
    def __init__(self, qd, p):
        a = np.asarray(qd, float) / np.asarray(p, float)
        self.alpha = a / a.sum()
    def bs(self, sim): return int(sim.rng_policy_bs.choice(sim.N, p=self.alpha))


class TheoremSRPESV3:
    """Sample all sources by beta and idle when the sampled VOQ is empty."""
    def __init__(self, qd):
        b = np.asarray(qd, float)
        self.beta = b / b.sum()
    def es(self, sim):
        i = int(sim.rng_policy_es.choice(sim.N, p=self.beta))
        return i if sim.V[i] else -1


class WorkConservingSRPESV3:
    """Age-blind randomized service, renormalized over currently nonempty VOQs."""
    def __init__(self, qd):
        b = np.asarray(qd, float)
        self.beta = b / b.sum()
    def es(self, sim):
        occ = np.flatnonzero(sim.V)
        if occ.size == 0:
            return -1
        prob = self.beta[occ]
        prob = prob / prob.sum()
        return int(sim.rng_policy_es.choice(occ, p=prob))


class AlphaSRPBSV3:
    """Stationary randomized Stage-1 policy with explicit idle probability."""
    def __init__(self, alpha):
        alpha = np.asarray(alpha, float)
        if alpha.ndim != 1 or np.any(~np.isfinite(alpha)) or np.any(alpha < -1e-10):
            raise ValueError("alpha must be a finite nonnegative vector.")
        alpha = np.maximum(alpha, 0.0)
        alpha_sum = float(alpha.sum())
        if alpha_sum > 1.0 + 1e-8:
            raise ValueError("alpha probabilities cannot sum above one.")
        if alpha_sum > 1.0:
            alpha = alpha / alpha_sum
            alpha_sum = 1.0
        self.alpha = alpha
        self.prob = np.append(alpha, max(0.0, 1.0 - alpha_sum))
        self.prob = self.prob / self.prob.sum()

    def bs(self, sim):
        choice = int(sim.rng_policy_bs.choice(sim.N + 1, p=self.prob))
        return -1 if choice == sim.N else choice


def joint_gamma_mass_tolerance(entry_count: int) -> float:
    """Machine-scale absolute tolerance for validating a joint gamma law."""

    entry_count = int(entry_count)
    if entry_count < 1:
        raise ValueError("entry_count must be positive.")
    return 64.0 * np.finfo(float).eps * max(1, entry_count)


def validate_joint_gamma_law(gamma, *, expected_N=None) -> np.ndarray:
    """Validate and copy a joint law without normalization or probability repair."""

    try:
        gamma_array = np.asarray(gamma, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("gamma must be a finite square numeric matrix.") from exc
    if (
        gamma_array.ndim != 2
        or gamma_array.shape[0] != gamma_array.shape[1]
        or gamma_array.shape[0] < 2
    ):
        raise ValueError("gamma must have square shape (N+1, N+1) for N>=1.")
    if expected_N is not None and gamma_array.shape != (int(expected_N) + 1,) * 2:
        raise ValueError(f"gamma must have shape ({int(expected_N) + 1}, {int(expected_N) + 1}).")
    if np.any(~np.isfinite(gamma_array)):
        raise ValueError("gamma entries must be finite.")
    if np.any(gamma_array < 0.0):
        raise ValueError("gamma entries must be nonnegative.")

    total_mass = float(gamma_array.sum())
    mass_tolerance = joint_gamma_mass_tolerance(gamma_array.size)
    if abs(total_mass - 1.0) > mass_tolerance:
        raise ValueError(
            "gamma total mass must equal one within machine-scale numerical "
            f"tolerance {mass_tolerance:.17g}."
        )
    return gamma_array.copy()


class JointGammaSRPV3:
    """State-blind tandem SRP with a full joint intended-action law.

    Matrix index zero is the dummy action; indices 1,...,N correspond to
    simulator sources 0,...,N-1. One joint pair is sampled at the beginning of
    every physical slot, before the simulator applies resource feasibility.
    """

    def __init__(self, gamma):
        gamma_array = validate_joint_gamma_law(gamma)

        self.N = gamma_array.shape[0] - 1
        self.name = "Joint-gamma SRP"
        # Validation permits machine-scale summation noise only. The supplied
        # law is stored and sampled entry-by-entry without normalization or repair.
        self._gamma = gamma_array.copy()
        self._alpha_gamma = self._gamma.sum(axis=1)
        self._beta_gamma = self._gamma.sum(axis=0)
        self._sampling_prob = self._gamma.ravel().copy()

    @property
    def gamma(self):
        return self._gamma.copy()

    @property
    def alpha_gamma(self):
        return self._alpha_gamma.copy()

    @property
    def beta_gamma(self):
        return self._beta_gamma.copy()

    def sample_intended_actions(self, sim):
        if sim.N != self.N:
            raise ValueError(
                f"gamma describes N={self.N} sources, but the simulator has N={sim.N}."
            )
        flat_index = int(
            sim.rng_policy_joint_srp.choice(
                self._sampling_prob.size,
                p=self._sampling_prob,
            )
        )
        bs_index, es_index = divmod(flat_index, self.N + 1)
        return bs_index - 1, es_index - 1


def _validated_real_source_probabilities(values, name):
    try:
        probabilities = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite nonnegative vector.") from exc
    if probabilities.ndim != 1 or probabilities.size < 1:
        raise ValueError(f"{name} must be a nonempty one-dimensional vector.")
    if np.any(~np.isfinite(probabilities)) or np.any(probabilities < 0.0):
        raise ValueError(f"{name} must be finite and nonnegative.")
    total = float(probabilities.sum())
    if total > 1.0:
        raise ValueError(f"{name} probabilities cannot sum above one.")
    return probabilities.copy(), total


class ProductFormSRPV3(JointGammaSRPV3):
    """Restricted product-form SRP, gamma = alpha_aug outer beta_aug.

    ``alpha`` and ``beta`` contain probabilities for the N real sources. Their
    unused mass is assigned explicitly to the corresponding dummy action. This
    class is a restricted baseline and is not an optimal tandem-SRP policy.
    """

    def __init__(self, alpha, beta):
        alpha_real, alpha_sum = _validated_real_source_probabilities(alpha, "alpha")
        beta_real, beta_sum = _validated_real_source_probabilities(beta, "beta")
        if alpha_real.shape != beta_real.shape:
            raise ValueError("alpha and beta must describe the same number of sources.")

        alpha_augmented = np.concatenate(([1.0 - alpha_sum], alpha_real))
        beta_augmented = np.concatenate(([1.0 - beta_sum], beta_real))
        self._alpha = alpha_real.copy()
        self._beta = beta_real.copy()
        super().__init__(np.outer(alpha_augmented, beta_augmented))
        self.name = "Restricted product-form SRP"

    @property
    def alpha(self):
        return self._alpha.copy()

    @property
    def beta(self):
        return self._beta.copy()


def build_fixed_upstream_stage2_srp_policy_v3(alpha, beta):
    """Build the selective-idling product-form SRP for later fixed-alpha use."""
    return ProductFormSRPV3(alpha, beta)


class WorkConservingBetaSRPESV3:
    """Legacy/debug rule that renormalizes beta over currently occupied VOQs."""
    def __init__(self, beta):
        beta = np.asarray(beta, float)
        if beta.ndim != 1 or np.any(~np.isfinite(beta)) or np.any(beta < -1e-10):
            raise ValueError("beta must be a finite nonnegative vector.")
        beta = np.maximum(beta, 0.0)
        beta_sum = float(beta.sum())
        if beta_sum > 1.0 + 1e-8:
            raise ValueError("beta probabilities cannot sum above one.")
        if beta_sum > 1.0:
            beta = beta / beta_sum
        self.beta = beta

    def es(self, sim):
        occ = np.flatnonzero(sim.V)
        if occ.size == 0:
            return -1
        weights = self.beta[occ]
        total = float(weights.sum())
        if total <= 0.0:
            return int(sim.rng_policy_es.choice(occ))
        return int(sim.rng_policy_es.choice(occ, p=weights / total))


class UniformBSV3:
    def bs(self, sim): return int(sim.rng_policy_bs.integers(sim.N))


class UniformESV3:
    def es(self, sim):
        occ = np.flatnonzero(sim.V)
        return -1 if occ.size == 0 else int(sim.rng_policy_es.choice(occ))


class GreedyBSV3:
    """Unweighted Stage-1 greedy: serve the largest beginning-of-slot A^Q."""
    def __init__(self, w=None): self.w = None
    def bs(self, sim):
        i, _ = _random_argmax(sim.Aq, np.ones(sim.N, bool), sim.rng_policy_bs)
        return i


class GreedyESV3:
    """Unweighted Stage-2 greedy: serve the nonempty VOQ with largest h."""
    def __init__(self, w=None): self.w = None
    def es(self, sim):
        i, _ = _random_argmax(sim.h, sim.V, sim.rng_policy_es)
        return i


class WeightedGreedyBSV3:
    """Legacy weighted greedy kept only for explicit debugging comparisons."""
    def __init__(self, w): self.w = np.asarray(w, float)
    def bs(self, sim):
        i, _ = _random_argmax(self.w * sim.Aq, np.ones(sim.N, bool), sim.rng_policy_bs)
        return i


class WeightedGreedyESV3:
    """Legacy weighted greedy kept only for explicit debugging comparisons."""
    def __init__(self, w): self.w = np.asarray(w, float)
    def es(self, sim):
        i, _ = _random_argmax(self.w * sim.h, sim.V, sim.rng_policy_es)
        return i


def _freshness_gaps_for_downstream_aware_mw(sim):
    Q = sim.V * (sim.h - sim.Aq)
    Y = np.zeros(sim.N)
    if sim.J != -1:
        Y[sim.J] = float(sim.h[sim.J] - sim.ZS)
    return Q, Y, np.maximum(Q, Y)


class DownstreamAwareMWBSV3:
    """Debt-based Stage-1 DA-MW.

    Stage 1 uses the covered-copy age C_i(k), not only the current waiting
    packet, because a refresh started now reaches the VOQ only after the
    Stage-1 locked run. U_i(k) is an upstream refresh debt relative to the
    lower-bound-guided delivery target q_i^tar. The only Stage-1 cost used is
    the gated deterministic effective cost L-1+1/p_i.
    """
    def __init__(self, L, p, w, qtar, *, q_floor=1e-12):
        self.L = int(L)
        self.p = np.asarray(p, float)
        self.w = np.asarray(w, float)
        self.qtar = np.asarray(qtar, float)
        if self.p.shape != self.w.shape or self.qtar.shape != self.w.shape:
            raise ValueError("p, w, and qtar must have the same shape.")
        if np.any(~np.isfinite(self.qtar)) or np.any(self.qtar <= q_floor):
            raise ValueError("DA-MW requires strictly positive lower-bound target rates qtar.")
        self.c = (self.L - 1.0) + 1.0 / self.p
        self.theta = self.w / self.qtar
        self.reset()

    def reset(self):
        self.U = np.zeros_like(self.qtar, dtype=float)
        self._debt_sum = 0.0
        self._debt_samples = 0

    def covered_copy_age(self, sim):
        _, _, S = _freshness_gaps_for_downstream_aware_mw(sim)
        return sim.h - S

    def bs_index(self, sim):
        return (self.U + self.theta * self.covered_copy_age(sim)) / self.c

    def bs(self, sim):
        i, vmax = _random_argmax(self.bs_index(sim), np.ones(sim.N, bool), sim.rng_policy_bs)
        return i if vmax > 0.0 else -1

    def observe_slot(self, sim, *, stage1_commit_idx: int = -1, delivered_idx: int = -1):
        d = np.zeros_like(self.qtar)
        if stage1_commit_idx != -1:
            d[int(stage1_commit_idx)] = 1.0
        self.U = np.maximum(self.U + self.qtar - d, 0.0)
        self._debt_sum += float(self.U.sum())
        self._debt_samples += 1

    def debt_diagnostics(self):
        avg = self._debt_sum / self._debt_samples if self._debt_samples else 0.0
        return {"final_U_sum": float(self.U.sum()), "avg_U_sum": float(avg)}


class DownstreamAwareMWESV3:
    """Debt-based Stage-2 DA-MW.

    Stage 2 uses immediate destination AoI reduction Q_i(k), while D_i(k)
    prevents starving sources whose deliveries lag q_i^tar. The destination
    delivery indicator c_i(k) is the simulator's realized edge completion.
    """
    def __init__(self, w, qtar, *, q_floor=1e-12):
        self.w = np.asarray(w, float)
        self.qtar = np.asarray(qtar, float)
        if self.qtar.shape != self.w.shape:
            raise ValueError("w and qtar must have the same shape.")
        if np.any(~np.isfinite(self.qtar)) or np.any(self.qtar <= q_floor):
            raise ValueError("DA-MW requires strictly positive lower-bound target rates qtar.")
        self.theta = self.w / self.qtar
        self.reset()

    def reset(self):
        self.D = np.zeros_like(self.qtar, dtype=float)
        self._debt_sum = 0.0
        self._debt_samples = 0

    def es_index(self, sim):
        Q, _, _ = _freshness_gaps_for_downstream_aware_mw(sim)
        return self.D + self.theta * Q

    def es(self, sim):
        i, vmax = _random_argmax(self.es_index(sim), sim.V, sim.rng_policy_es)
        return i if vmax > 0.0 else -1

    def observe_slot(self, sim, *, stage1_commit_idx: int = -1, delivered_idx: int = -1):
        c = np.zeros_like(self.qtar)
        if delivered_idx != -1:
            c[int(delivered_idx)] = 1.0
        self.D = np.maximum(self.D + self.qtar - c, 0.0)
        self._debt_sum += float(self.D.sum())
        self._debt_samples += 1

    def debt_diagnostics(self):
        avg = self._debt_sum / self._debt_samples if self._debt_samples else 0.0
        return {"final_D_sum": float(self.D.sum()), "avg_D_sum": float(avg)}


class ComposedV3:
    def __init__(self, bs_ctrl, es_ctrl, name=""):
        self.bs_ctrl, self.es_ctrl, self.name = bs_ctrl, es_ctrl, name
    def decide(self, sim):
        return (
            self.bs_ctrl.bs(sim) if sim.B == -1 else -1,
            self.es_ctrl.es(sim) if sim.J == -1 else -1,
        )
    def reset(self):
        for ctrl in (self.bs_ctrl, self.es_ctrl):
            if hasattr(ctrl, "reset"):
                ctrl.reset()
    def observe_slot(self, sim, *, stage1_commit_idx: int = -1, delivered_idx: int = -1):
        for ctrl in (self.bs_ctrl, self.es_ctrl):
            if hasattr(ctrl, "observe_slot"):
                ctrl.observe_slot(
                    sim,
                    stage1_commit_idx=stage1_commit_idx,
                    delivered_idx=delivered_idx,
                )
    def diagnostics(self):
        out = {}
        for prefix, ctrl in (("bs", self.bs_ctrl), ("es", self.es_ctrl)):
            if hasattr(ctrl, "debt_diagnostics"):
                out[prefix] = ctrl.debt_diagnostics()
        return out


def build_policies_v3(N, L, p, mu, w, *, allow_uncertified_L1=False):
    if L == 1 and not allow_uncertified_L1:
        raise ValueError(
            "The supplied joint/isolated Stage-1 derivations use L>1 recursions. "
            "Use L>=2, or explicitly set allow_uncertified_L1=True for an empirical extension."
        )
    jp = joint_params_v3(N, L, p, mu, w)
    i1 = iso1_params_v3(N, L, p, w)
    i2 = iso2_params_v3(N, L, p, mu, w)
    pol = {
        "Joint FGMW": ComposedV3(JointBSV3(jp), JointESV3(jp), "Joint FGMW"),
        "iso1 + iso2": ComposedV3(IsoBSV3(i1), IsoESV3(i2), "iso1 + iso2"),
        "iso1 + WC-SRP2": ComposedV3(IsoBSV3(i1), WorkConservingSRPESV3(i2["qd"]), "iso1 + WC-SRP2"),
        "iso1 + theorem-SRP2": ComposedV3(IsoBSV3(i1), TheoremSRPESV3(i2["qd"]), "iso1 + theorem-SRP2"),
        "SRP1 + iso2": ComposedV3(SRPBSV3(i1["qd"], p), IsoESV3(i2), "SRP1 + iso2"),
        "Uniform": ComposedV3(UniformBSV3(), UniformESV3(), "Uniform"),
        "Greedy": ComposedV3(GreedyBSV3(), GreedyESV3(), "Greedy"),
        "Downstream-Aware MW": ComposedV3(
            DownstreamAwareMWBSV3(L, p, w, jp["qd"]),
            DownstreamAwareMWESV3(w, jp["qd"]),
            "Downstream-Aware MW",
        ),
    }
    return pol, dict(joint=jp, iso1=i1, iso2=i2)


def build_iso1_iso2_lambda_policy_v3(N, L, p, mu, w, lambda_cap):
    """Build the pilot-estimated lambda-aware isolated MW baseline."""
    i1 = iso1_params_v3(N, L, p, w)
    i2_lambda = iso2_lambda_params_v3(N, L, p, mu, w, lambda_cap)
    return ComposedV3(IsoBSV3(i1), IsoESV3(i2_lambda), "iso1 + iso2-lambda")


def build_srp_iso_policy_v3(N, L, p, mu, w, lambda_cap):
    """Build the SRP-iso simulation baseline."""
    i1_srp = iso1_srp_params_v3(N, L, p, w)
    i2_lambda = iso2_lambda_params_v3(N, L, p, mu, w, lambda_cap)
    beta = rate_to_srp_beta(i2_lambda["qd"], mu)
    return ComposedV3(
        AlphaSRPBSV3(i1_srp["alpha_srp_iso1"]),
        WorkConservingBetaSRPESV3(beta),
        "SRP-iso",
    )


def build_srp_tandem_lb_policy_v3(N, L, p, mu, w, joint_params=None):
    """Build the SRP baseline induced by the tandem lower-bound target rates."""
    jp = joint_params_v3(N, L, p, mu, w) if joint_params is None else joint_params
    alpha = rate_to_srp_alpha(jp["qd"], p, L)
    beta = rate_to_srp_beta(jp["qd"], mu)
    return ComposedV3(
        AlphaSRPBSV3(alpha),
        WorkConservingBetaSRPESV3(beta),
        "SRP-tandem-LB",
    )


def build_experiment_v3(N, L, p, mu, w, *, allow_uncertified_L1=False):
    """Build policies, Lyapunov parameters, and all lower-bound scalars."""
    policies, params = build_policies_v3(
        N, L, p, mu, w, allow_uncertified_L1=allow_uncertified_L1
    )
    params["lb_bsside"] = lb_bsside_v3(N, L, p, w, params["iso1"])
    params["lb_dest_joint"] = lb_dest_joint_v3(N, L, p, mu, w, params["joint"])
    params["lb_dest_iso2_relaxed"] = lb_dest_iso2_relaxed_v3(
        N, L, p, mu, w, params["iso2"]
    )
    return policies, params
