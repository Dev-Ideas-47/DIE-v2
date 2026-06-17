"""
Module 2 — Cognitive Engine
Implements:
  - Unscented Kalman Filter (UKF) in logit-transformed state space
  - Channel-specific observation densities (§3.2 of spec)
  - Henze–Zirkler normality test → RBPF fallback trigger
  - Schema fit estimation
  - Working memory load, trust calibration
"""
from __future__ import annotations

import logging
from collections import deque
from typing import Optional

import numpy as np
from scipy import stats
from scipy.special import expit, logit

from app.models.schemas import (
    DashboardClass,
    DashboardState,
    LatentUserState,
    TaskState,
    UserRole,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Literature-grounded observation model coefficients (§3.2)
# Estimated from cognitive load / dashboard UX literature
# ---------------------------------------------------------------------------

OBS_COEFFS = {
    # RT (log-Normal): log(RT) = a0 + a1*WM + a2*(1-SF) + a3*F + a4*log(ID)
    "rt": {"a0": 6.5, "a1": 0.8, "a2": 0.5, "a3": 0.3, "a4": 0.4, "sigma": 0.4},

    # ER (Bernoulli logit): logit(p_err) = b0 + b1*WM - b2*SF - b3*DR + b4*F
    "er": {"b0": -2.0, "b1": 1.5, "b2": 0.8, "b3": 0.6, "b4": 0.4},

    # ME (Gamma log-link): log(mean_ME) = c0 + c1*WM - c2*DR
    "me": {"c0": 0.5, "c1": 0.6, "c2": 0.4, "k": 2.0},

    # CS (Truncated Normal): mean = d0 + d1*(1-SF)
    "cs": {"d0": 0.2, "d1": 0.6, "sigma": 0.2},

    # RR (Poisson log-link): log(lambda) = e0 + e1*WM - e2*SF
    "rr": {"e0": 0.5, "e1": 0.7, "e2": 0.5},

    # DV (log-Normal): log(DV) = f0 + f1*WM + f2*F
    "dv": {"f0": 0.3, "f1": 0.6, "f2": 0.4, "sigma": 0.3},
}


# ---------------------------------------------------------------------------
# UKF helpers
# ---------------------------------------------------------------------------

def _sigma_points(mu: np.ndarray, cov: np.ndarray, alpha=1e-3, beta=2.0, kappa=0.0):
    """Compute sigma points and weights for UKF (Julier & Uhlmann 2004)."""
    L = len(mu)
    lam = alpha ** 2 * (L + kappa) - L

    Wm = np.full(2 * L + 1, 1 / (2 * (L + lam)))
    Wc = Wm.copy()
    Wm[0] = lam / (L + lam)
    Wc[0] = lam / (L + lam) + (1 - alpha ** 2 + beta)

    S  = np.linalg.cholesky((L + lam) * cov + 1e-8 * np.eye(L))
    sp = np.zeros((2 * L + 1, L))
    sp[0] = mu
    for i in range(L):
        sp[i + 1]     = mu + S[:, i]
        sp[L + i + 1] = mu - S[:, i]

    return sp, Wm, Wc


# ---------------------------------------------------------------------------
# State transformation (logit space ↔ probability space)
# ---------------------------------------------------------------------------

def _to_natural(x_tilde: np.ndarray) -> np.ndarray:
    """logit-space → natural [0,1] for WM, SF, TC, DR; exp for F."""
    x = np.zeros(5)
    x[:4] = expit(x_tilde[:4])
    x[4]  = np.exp(np.clip(x_tilde[4], -10, 10))
    return x


def _to_logit(x: np.ndarray) -> np.ndarray:
    """natural → logit-space."""
    x_tilde = np.zeros(5)
    x_tilde[:4] = logit(np.clip(x[:4], 1e-4, 1 - 1e-4))
    x_tilde[4]  = np.log(np.clip(x[4], 1e-6, 1e6))
    return x_tilde


# ---------------------------------------------------------------------------
# Henze-Zirkler test (simplified univariate approximation for W=20)
# ---------------------------------------------------------------------------

def _henze_zirkler_univariate(residuals: np.ndarray) -> float:
    """
    Returns HZ statistic for multivariate normality (simplified scalar version).
    Full multivariate HZ is computed over the joint 5-d innovation residuals.
    """
    if len(residuals) < 8:
        return 0.0
    n, d  = residuals.shape if residuals.ndim == 2 else (len(residuals), 1)
    if d == 1:
        residuals = residuals.reshape(-1, 1)

    # Standardise
    mu   = residuals.mean(axis=0)
    std  = residuals.std(axis=0) + 1e-9
    z    = (residuals - mu) / std

    beta = 1.0 / (np.sqrt(2) * (2 * d + 1) ** 0.4 / n ** 0.2)
    dists = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1)

    term1 = np.mean(np.exp(-beta ** 2 / 2 * dists))
    term2 = np.mean(np.exp(-beta ** 2 / (2 * (1 + beta ** 2)) * np.sum(z ** 2, axis=1)))
    term3 = (1 + 2 * beta ** 2) ** (-d / 2)

    hz = term1 - 2 * (1 + beta ** 2) ** (-d / 2) * term2 + term3
    return float(hz)


# ---------------------------------------------------------------------------
# Schema Fit estimator (operationalises LUCID Law 3)
# ---------------------------------------------------------------------------

class SchemaFitEstimator:
    """
    Two-tower schema fit estimator.
    In production: InfoNCE-trained bi-GRU + GNN.
    Here: weighted cosine similarity over role and dashboard class embeddings.
    """

    # Role → preferred dashboard class affinity weights
    _role_affinity = {
        UserRole.clinician: {
            DashboardClass.operational: 0.9, DashboardClass.monitoring: 0.8,
            DashboardClass.analytical:  0.5, DashboardClass.executive:  0.3,
        },
        UserRole.analyst: {
            DashboardClass.analytical:  0.9, DashboardClass.operational: 0.5,
            DashboardClass.monitoring:  0.4, DashboardClass.executive:   0.3,
        },
        UserRole.executive: {
            DashboardClass.executive:   0.9, DashboardClass.analytical:  0.5,
            DashboardClass.operational: 0.3, DashboardClass.monitoring:  0.3,
        },
        UserRole.operator: {
            DashboardClass.monitoring:  0.9, DashboardClass.operational: 0.8,
            DashboardClass.analytical:  0.3, DashboardClass.executive:   0.2,
        },
        UserRole.novice: {
            DashboardClass.executive:   0.7, DashboardClass.analytical:  0.5,
            DashboardClass.operational: 0.4, DashboardClass.monitoring:  0.4,
        },
    }

    def estimate(
        self,
        role: UserRole,
        dashboard_state: DashboardState,
        n_events: int = 0,
    ) -> float:
        """Return SF ∈ [0,1]."""
        base_affinity = self._role_affinity[role][dashboard_state.dashboard_class]

        # Penalise high information density for novice / executive
        id_penalty = 0.0
        if role in (UserRole.novice, UserRole.executive):
            id_penalty = dashboard_state.information_density * 0.3

        # Grouping quality boosts schema activation for all roles
        grouping_bonus = dashboard_state.grouping_quality * 0.2

        sf = base_affinity - id_penalty + grouping_bonus

        # Shrinkage toward 0.5 when few events observed (cold-start)
        n0 = 10.0
        shrinkage = n_events / (n_events + n0)
        sf = shrinkage * sf + (1 - shrinkage) * 0.5

        return float(np.clip(sf, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Cognitive Engine (UKF + RBPF)
# ---------------------------------------------------------------------------

class CognitiveEngine:
    """
    Maintains per-session UKF state.
    For single-image analysis (no session), initialises from taxonomy prior.
    """

    # Taxonomy class → literature-grounded S_u priors (mean in natural space)
    _class_priors: dict[DashboardClass, np.ndarray] = {
        DashboardClass.operational: np.array([0.65, 0.55, 0.50, 0.55, 1.2]),
        DashboardClass.analytical:  np.array([0.55, 0.65, 0.60, 0.60, 0.9]),
        DashboardClass.executive:   np.array([0.40, 0.70, 0.65, 0.70, 0.7]),
        DashboardClass.monitoring:  np.array([0.70, 0.50, 0.45, 0.50, 1.4]),
    }

    # Process noise (in logit space)
    Q_SCALE: float = 0.02
    # Measurement noise
    R_SCALE: float = 0.05

    # HZ threshold (95th percentile under Gaussian null, heuristic)
    HZ_THRESHOLD: float = 0.10

    def __init__(self):
        self._schema_est   = SchemaFitEstimator()
        self._residuals    = deque(maxlen=20)
        self._filter_mode  = "UKF"
        self._particles: Optional[np.ndarray]  = None
        self._weights:   Optional[np.ndarray]  = None
        self._n_particles = 512   # reduced from 2048 for MVP latency

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def infer_state(
        self,
        dashboard_state: DashboardState,
        task_state:       TaskState,
        role:             UserRole,
        session_id:       Optional[str] = None,
        observation:      Optional[np.ndarray] = None,
    ) -> LatentUserState:
        """
        Infer S_u posterior from dashboard + task context.
        For single-image analysis, no behavioral observations are available;
        we propagate the class prior through the observation model.
        """
        # 1. Initialise state from taxonomy prior
        prior_mu_nat  = self._class_priors[dashboard_state.dashboard_class].copy()
        prior_mu_nat[1] = self._schema_est.estimate(role, dashboard_state)  # SF
        prior_mu      = _to_logit(prior_mu_nat)
        prior_cov     = np.eye(5) * 0.15

        # 2. If no behavioral observation, return adjusted prior
        if observation is None:
            observation = self._synthetic_observation(dashboard_state, task_state, prior_mu_nat)

        # 3. UKF predict + update
        mu_pred, cov_pred = self._ukf_predict(prior_mu, prior_cov, task_state)
        mu_upd,  cov_upd, innovation = self._ukf_update(
            mu_pred, cov_pred, observation, dashboard_state, task_state
        )

        # 4. Store residual for HZ test
        self._residuals.append(innovation)

        # 5. Check for RBPF switch
        if len(self._residuals) == 20:
            residuals_arr = np.stack(self._residuals)
            hz = _henze_zirkler_univariate(residuals_arr[:, :1])   # scalar approx
            if hz > self.HZ_THRESHOLD and self._filter_mode == "UKF":
                logger.info("HZ=%.3f > threshold → switching to RBPF", hz)
                self._filter_mode = "RBPF"
                mu_upd, cov_upd = self._rbpf_update(prior_mu_nat, dashboard_state, task_state)

        # 6. Translate back to natural space
        mu_nat = _to_natural(mu_upd)
        mu_nat = np.clip(mu_nat, 0.0, None)

        return LatentUserState(
            working_memory_load=round(float(mu_nat[0]), 3),
            schema_fit=round(float(mu_nat[1]), 3),
            trust_calibration=round(float(mu_nat[2]), 3),
            decision_readiness=round(float(mu_nat[3]), 3),
            fatigue=round(float(mu_nat[4]), 3),
            covariance=[[round(float(v), 4) for v in row] for row in cov_upd.tolist()],
            filter_mode=self._filter_mode,
        )

    # ------------------------------------------------------------------
    # UKF predict
    # ------------------------------------------------------------------

    def _ukf_predict(
        self,
        mu: np.ndarray,
        cov: np.ndarray,
        task: TaskState,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Constant-velocity transition; task urgency drives WM increase."""
        sp, Wm, Wc = _sigma_points(mu, cov)

        def transition(x):
            # WM increases under urgency; DR decreases under fatigue
            x_n = _to_natural(x)
            x_n[0] = np.clip(x_n[0] + 0.05 * task.urgency, 0, 1)   # WM ↑ with urgency
            x_n[3] = np.clip(x_n[3] - 0.03 * x_n[4], 0, 1)         # DR ↓ with fatigue
            x_n[4] = x_n[4] * 1.01                                   # fatigue slowly grows
            return _to_logit(x_n)

        sp_pred = np.array([transition(s) for s in sp])
        mu_pred = np.dot(Wm, sp_pred)
        cov_pred = sum(
            Wc[i] * np.outer(sp_pred[i] - mu_pred, sp_pred[i] - mu_pred)
            for i in range(len(sp))
        ) + np.eye(5) * self.Q_SCALE

        return mu_pred, cov_pred

    # ------------------------------------------------------------------
    # UKF update
    # ------------------------------------------------------------------

    def _ukf_update(
        self,
        mu:     np.ndarray,
        cov:    np.ndarray,
        obs:    np.ndarray,
        sd:     DashboardState,
        st:     TaskState,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Update step using channel-specific observation means."""
        sp, Wm, Wc = _sigma_points(mu, cov)

        def obs_model(x):
            """Return predicted observation mean from sigma point."""
            n = _to_natural(x)
            wm, sf, tc, dr, f = n
            id_ = sd.information_density

            log_rt = (OBS_COEFFS["rt"]["a0"] + OBS_COEFFS["rt"]["a1"] * wm
                      + OBS_COEFFS["rt"]["a2"] * (1 - sf)
                      + OBS_COEFFS["rt"]["a3"] * f
                      + OBS_COEFFS["rt"]["a4"] * np.log(id_ + 0.1))
            p_er   = expit(OBS_COEFFS["er"]["b0"] + OBS_COEFFS["er"]["b1"] * wm
                           - OBS_COEFFS["er"]["b2"] * sf
                           - OBS_COEFFS["er"]["b3"] * dr
                           + OBS_COEFFS["er"]["b4"] * f)
            me     = OBS_COEFFS["me"]["c0"] + OBS_COEFFS["me"]["c1"] * wm - OBS_COEFFS["me"]["c2"] * dr
            cs     = OBS_COEFFS["cs"]["d0"] + OBS_COEFFS["cs"]["d1"] * (1 - sf)
            log_rr = OBS_COEFFS["rr"]["e0"] + OBS_COEFFS["rr"]["e1"] * wm - OBS_COEFFS["rr"]["e2"] * sf
            log_dv = OBS_COEFFS["dv"]["f0"] + OBS_COEFFS["dv"]["f1"] * wm + OBS_COEFFS["dv"]["f2"] * f

            return np.array([log_rt, p_er, me, cs, log_rr, log_dv])

        sp_obs  = np.array([obs_model(s) for s in sp])
        y_pred  = np.dot(Wm, sp_obs)

        # Observation noise covariance
        R = np.diag([
            OBS_COEFFS["rt"]["sigma"] ** 2,
            0.1, 0.05, OBS_COEFFS["cs"]["sigma"] ** 2, 0.1,
            OBS_COEFFS["dv"]["sigma"] ** 2,
        ])

        S_yy = sum(
            Wc[i] * np.outer(sp_obs[i] - y_pred, sp_obs[i] - y_pred)
            for i in range(len(sp))
        ) + R

        S_xy = sum(
            Wc[i] * np.outer(sp[i] - mu, sp_obs[i] - y_pred)
            for i in range(len(sp))
        )

        K          = S_xy @ np.linalg.inv(S_yy)
        innovation = obs - y_pred
        mu_upd     = mu + K @ innovation
        cov_upd    = cov - K @ S_yy @ K.T
        # Ensure positive-definite
        cov_upd    = (cov_upd + cov_upd.T) / 2 + 1e-6 * np.eye(5)

        return mu_upd, cov_upd, innovation

    # ------------------------------------------------------------------
    # RBPF (simplified — particle filter over non-Gaussian posteriors)
    # ------------------------------------------------------------------

    def _rbpf_update(
        self,
        prior_nat:  np.ndarray,
        sd:         DashboardState,
        st:         TaskState,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Rao-Blackwellized Particle Filter with N particles.
        Called when HZ test detects non-Gaussianity (e.g., bimodal trust).
        """
        N  = self._n_particles
        # Initialise particles with bimodal trust (trust calibration can be 0.2 or 0.8)
        particles = np.zeros((N, 5))
        particles[:, 0] = np.clip(np.random.normal(prior_nat[0], 0.1, N), 0, 1)  # WM
        particles[:, 1] = np.clip(np.random.normal(prior_nat[1], 0.1, N), 0, 1)  # SF
        # Bimodal trust: half particles at low TC, half at high TC
        tc_low  = np.clip(np.random.normal(0.25, 0.05, N // 2), 0, 1)
        tc_high = np.clip(np.random.normal(0.75, 0.05, N - N // 2), 0, 1)
        particles[:, 2] = np.concatenate([tc_low, tc_high])                       # TC bimodal
        particles[:, 3] = np.clip(np.random.normal(prior_nat[3], 0.1, N), 0, 1)  # DR
        particles[:, 4] = np.clip(np.random.normal(prior_nat[4], 0.2, N), 0, 5)  # F

        # Weights based on dashboard congruence (proxy for likelihood)
        tc_diff = np.abs(particles[:, 2] - sd.alert_calibration)
        wm_diff = np.abs(particles[:, 0] - sd.information_density)
        log_w   = -(tc_diff ** 2 + wm_diff ** 2) / (2 * 0.1)
        weights = np.exp(log_w - log_w.max())
        weights /= weights.sum()

        # Systematic resampling when ESS < N/2
        ess = 1.0 / (weights ** 2).sum()
        if ess < N / 2:
            cumsum = np.cumsum(weights)
            u = (np.random.rand() + np.arange(N)) / N
            idxs = np.searchsorted(cumsum, u)
            particles = particles[idxs]
            weights   = np.ones(N) / N

        mu_nat  = np.average(particles, weights=weights, axis=0)
        cov_nat = np.cov(particles.T, aweights=weights)

        # Convert to logit space for compatibility
        mu_log  = _to_logit(np.clip(mu_nat, 1e-4, 1 - 1e-4))
        cov_log = np.eye(5) * 0.15   # approximate; full RBPF uses Kalman for linear part

        return mu_log, cov_log

    # ------------------------------------------------------------------
    # Synthetic observation (single-image, no behavioral stream)
    # ------------------------------------------------------------------

    @staticmethod
    def _synthetic_observation(
        sd:     DashboardState,
        st:     TaskState,
        mu_nat: np.ndarray,
    ) -> np.ndarray:
        """
        Generate a plausible observation vector from dashboard features.
        Used when no DEL behavioral events are available (image-only analysis).
        """
        wm, sf, tc, dr, f = mu_nat
        id_ = sd.information_density

        log_rt = (OBS_COEFFS["rt"]["a0"]
                  + OBS_COEFFS["rt"]["a1"] * wm
                  + OBS_COEFFS["rt"]["a2"] * (1 - sf)
                  + OBS_COEFFS["rt"]["a3"] * f
                  + OBS_COEFFS["rt"]["a4"] * np.log(id_ + 0.1)
                  + np.random.normal(0, 0.1))
        p_er  = float(expit(OBS_COEFFS["er"]["b0"] + OBS_COEFFS["er"]["b1"] * wm
                            - OBS_COEFFS["er"]["b2"] * sf + np.random.normal(0, 0.05)))
        me    = OBS_COEFFS["me"]["c0"] + OBS_COEFFS["me"]["c1"] * wm + np.random.normal(0, 0.05)
        cs    = max(0, OBS_COEFFS["cs"]["d0"] + OBS_COEFFS["cs"]["d1"] * (1 - sf)
                    + np.random.normal(0, 0.05))
        rr    = OBS_COEFFS["rr"]["e0"] + OBS_COEFFS["rr"]["e1"] * wm + np.random.normal(0, 0.05)
        dv    = OBS_COEFFS["dv"]["f0"] + OBS_COEFFS["dv"]["f1"] * wm + np.random.normal(0, 0.05)

        return np.array([log_rt, p_er, me, cs, rr, dv])
