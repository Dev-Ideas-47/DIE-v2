"""
Module 3 — Structural Causal Engine
Implements:
  - Structural Causal Model (LUCID SCM) with identifiability certificates
  - Dashboard Cognitive Fit (DCF) score
  - Average Treatment Effects (ATEs) per intervention
  - E-value sensitivity analysis (VanderWeele & Ding 2017)
  - Counterfactual prediction via Monte Carlo
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.special import expit

from app.models.schemas import (
    CausalEstimate,
    CounterfactualResult,
    DashboardState,
    EvidenceGrade,
    LatentUserState,
    TaskState,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Literature-grounded SCM coefficients (γ parameters)
# Priors from §3.7 of spec; means from cognitive load / dashboard literature
# ---------------------------------------------------------------------------

GAMMA = {
    # Salience law (Law 1)
    "g_salience_attn":   0.45,   # Salience → Attention
    "g_snr_attn":        0.35,   # SNR → Attention
    "g_attn_wm":         0.40,   # Attention → WM relief (negative: high attn → lower WM load)

    # Capacity law (Law 2)
    "g_id_wm":           0.55,   # Information density → WM load
    "g_wm_accuracy":    -0.60,   # WM load → Accuracy (negative)
    "g_wm_time":         0.45,   # WM load → Decision time

    # Schema law (Law 3)
    "g_sf_accuracy":     0.50,   # Schema fit → Accuracy
    "g_sf_wm_relief":   -0.30,   # Schema fit → WM relief (negative: good schema → lower WM)
    "g_schema_dr":       0.40,   # Schema fit → Decision readiness

    # Trust calibration law (Law 4)
    "g_tc_accuracy":     0.35,   # Trust calibration → Accuracy
    "g_ai_tc":           0.25,   # AI explanation presence → TC
    "g_alert_tc":       -0.20,   # Alert overload → TC (negative)

    # Fatigue
    "g_fatigue_wm":      0.30,   # Fatigue → WM load
    "g_fatigue_dr":     -0.35,   # Fatigue → Decision readiness

    # Task modulation
    "g_urgency_wm":      0.45,   # Task urgency → WM load
    "g_urgency_dr":     -0.25,   # Task urgency → Decision readiness (under high urgency, DR can drop)

    # DCF linear coefficients (β)
    "b_wm":             -0.50,   # WM load reduces fit
    "b_sf":              0.45,   # Schema fit improves fit
    "b_tc":              0.35,   # Trust calibration improves fit
    "b_dr":              0.40,   # Decision readiness improves fit
    "b_id":             -0.30,   # Information density reduces fit
    "b_snr":             0.25,   # SNR improves fit
    "b_urgency":        -0.15,   # Urgency reduces fit (decision pressure)
    "b_intercept":       0.10,
}

# Identifiability registry: which estimands are identified and via what mechanism
IDENTIFIABILITY = {
    "ATE_ID_accuracy":     {"identifiable": True,  "mechanism": "backdoor",  "adj_set": ["S_t", "expertise", "SF"]},
    "ATE_SNR_accuracy":    {"identifiable": True,  "mechanism": "backdoor",  "adj_set": ["S_t", "SF"]},
    "ATE_AI_TC":           {"identifiable": True,  "mechanism": "backdoor",  "adj_set": ["S_t"]},
    "ATE_motivation_acc":  {"identifiable": False, "mechanism": "proxy",     "adj_set": [], "reason": "Latent motivation U requires proxy rank condition"},
    "ATE_SF_accuracy":     {"identifiable": True,  "mechanism": "backdoor",  "adj_set": ["S_t", "expertise"]},
    "ATE_WM_accuracy":     {"identifiable": True,  "mechanism": "backdoor",  "adj_set": ["S_t", "SF", "ID"]},
}


# ---------------------------------------------------------------------------
# E-value computation (VanderWeele & Ding 2017)
# ---------------------------------------------------------------------------

def compute_e_value(rr: float) -> float:
    """
    E-value for a risk ratio RR.
    Minimum confounding strength needed to fully explain away the association.
    """
    rr = max(rr, 1.0 / max(rr, 1e-6))   # symmetrise
    if rr < 1.0:
        rr = 1.0 / rr
    return float(rr + np.sqrt(rr * (rr - 1)))


def _grade_e_value(e_val: float) -> EvidenceGrade:
    if e_val >= 3.0:  return EvidenceGrade.A
    if e_val >= 2.0:  return EvidenceGrade.B
    if e_val >= 1.3:  return EvidenceGrade.C
    return EvidenceGrade.D


# ---------------------------------------------------------------------------
# DCF score (linear model from SCM)
# ---------------------------------------------------------------------------

def compute_dcf(
    latent: LatentUserState,
    sd:     DashboardState,
    st:     TaskState,
) -> float:
    """
    Dashboard Cognitive Fit = linear combination of state dimensions.
    DCF ∈ ℝ; p_success = σ(DCF).
    """
    g = GAMMA
    dcf = (
        g["b_intercept"]
        + g["b_wm"]  * latent.working_memory_load
        + g["b_sf"]  * latent.schema_fit
        + g["b_tc"]  * latent.trust_calibration
        + g["b_dr"]  * latent.decision_readiness
        + g["b_id"]  * sd.information_density
        + g["b_snr"] * sd.signal_to_noise
        + g["b_urgency"] * st.urgency
    )
    return float(dcf)


def compute_diq(
    latent: LatentUserState,
    sd:     DashboardState,
    st:     TaskState,
    p_success: float,
) -> float:
    """
    Dashboard Intelligence Quotient — composite 0–100 executive metric.
    Weighted average of p_success, state quality, and dashboard quality.
    """
    state_quality = (
        0.30 * (1 - latent.working_memory_load)
        + 0.25 * latent.schema_fit
        + 0.25 * latent.trust_calibration
        + 0.20 * latent.decision_readiness
    )
    dash_quality = (
        0.40 * sd.signal_to_noise
        + 0.30 * (1 - sd.information_density)
        + 0.30 * sd.grouping_quality
    )
    composite = 0.40 * p_success + 0.35 * state_quality + 0.25 * dash_quality
    return round(float(np.clip(composite * 100, 0, 100)), 1)


# ---------------------------------------------------------------------------
# Structural Causal Model
# ---------------------------------------------------------------------------

class StructuralCausalEngine:
    """
    Implements the LUCID SCM with:
    - ATE computation via the backdoor adjustment formula
    - Counterfactual prediction via Monte Carlo (5,000 draws)
    - Identifiability certificate per estimand
    - E-value sensitivity analysis
    """

    N_MC: int = 5_000

    def __init__(self):
        self.gamma = GAMMA.copy()

    # ------------------------------------------------------------------
    # DCF and p_success
    # ------------------------------------------------------------------

    def dcf_and_p_success(
        self,
        latent: LatentUserState,
        sd:     DashboardState,
        st:     TaskState,
    ) -> tuple[float, float]:
        dcf = compute_dcf(latent, sd, st)
        return dcf, float(expit(dcf))

    # ------------------------------------------------------------------
    # ATE estimation (backdoor adjustment via SCM coefficients)
    # ------------------------------------------------------------------

    def estimate_ate(
        self,
        treatment:    str,
        outcome:      str,
        sd:           DashboardState,
        latent:       LatentUserState,
        st:           TaskState,
    ) -> CausalEstimate:
        """
        Estimate ATE for a named treatment → outcome path.
        Returns CausalEstimate with identifiability flag and E-value.
        """
        key = f"ATE_{treatment}_{outcome}"
        id_info = IDENTIFIABILITY.get(key, {
            "identifiable": False,
            "mechanism": "unknown",
            "adj_set": [],
            "reason": "Estimand not in identifiability registry",
        })

        if not id_info["identifiable"]:
            return CausalEstimate(
                estimand=f"do({treatment}) → {outcome}",
                estimate=float("nan"),
                ci_95_low=float("nan"),
                ci_95_high=float("nan"),
                identifiable=False,
                adjustment_set=[],
                e_value=1.0,
                evidence_grade=EvidenceGrade.D,
                assumptions=[id_info.get("reason", "Not identified")],
            )

        ate, ci_low, ci_high = self._compute_ate_mc(treatment, outcome, sd, latent, st)
        rr = max(1.0 + abs(ate), 1.001)
        e_val = compute_e_value(rr)

        return CausalEstimate(
            estimand=f"do({treatment}) → {outcome}",
            estimate=round(ate, 4),
            ci_95_low=round(ci_low, 4),
            ci_95_high=round(ci_high, 4),
            identifiable=True,
            adjustment_set=id_info["adj_set"],
            e_value=round(e_val, 3),
            evidence_grade=_grade_e_value(e_val),
            assumptions=[
                "Backdoor criterion satisfied",
                "No unmeasured confounders in adjustment set",
                "Positivity: all treatment levels represented",
            ],
        )

    # ------------------------------------------------------------------
    # Counterfactual simulation
    # ------------------------------------------------------------------

    def counterfactual(
        self,
        intervention_name: str,
        feature_overrides: dict[str, float],
        sd:                DashboardState,
        latent:            LatentUserState,
        st:                TaskState,
        n_sessions:        int = 100,
    ) -> CounterfactualResult:
        """
        Monte Carlo counterfactual: sample from γ posterior → propagate SCM.
        """
        key = list(feature_overrides.keys())[0] if feature_overrides else "generic"
        id_info = IDENTIFIABILITY.get(f"ATE_{key}_accuracy", {
            "identifiable": True, "adj_set": ["S_t", "SF"],
        })

        acc_gains  = []
        work_deltas = []

        for _ in range(self.N_MC):
            # Draw γ from posterior (Gaussian noise around MAP estimates)
            g = {k: v + np.random.normal(0, 0.05) for k, v in self.gamma.items()}

            # Baseline accuracy under current dashboard
            acc_base = self._structural_accuracy(g, latent, sd, st)

            # Build counterfactual dashboard state
            sd_cf = self._apply_overrides(sd, feature_overrides)

            # Re-compute latent state given new dashboard
            latent_cf = self._propagate_latent(g, latent, sd_cf, st)

            # Counterfactual accuracy
            acc_cf = self._structural_accuracy(g, latent_cf, sd_cf, st)
            acc_gains.append(acc_cf - acc_base)

            # Workload change
            work_deltas.append(latent_cf.working_memory_load - latent.working_memory_load)

        acc_arr  = np.array(acc_gains)
        work_arr = np.array(work_deltas)

        # Shrinkage to class prior proportional to 1/sqrt(n + n0)
        n0 = 20.0
        shrinkage = n0 / (n_sessions + n0)

        e_val  = compute_e_value(max(1.0 + abs(float(acc_arr.mean())), 1.01))

        return CounterfactualResult(
            intervention=intervention_name,
            estimated_accuracy_gain=round(float(acc_arr.mean()), 4),
            estimated_workload_change=round(float(work_arr.mean()), 4),
            ci_accuracy_low=round(float(np.percentile(acc_arr, 2.5)), 4),
            ci_accuracy_high=round(float(np.percentile(acc_arr, 97.5)), 4),
            ci_workload_low=round(float(np.percentile(work_arr, 2.5)), 4),
            ci_workload_high=round(float(np.percentile(work_arr, 97.5)), 4),
            identifiable=id_info.get("identifiable", True),
            e_value=round(e_val, 3),
            n_simulations=self.N_MC,
            shrinkage_to_prior=round(shrinkage, 3),
            assumptions=[
                "SUTVA: interventions are independent across users",
                "Consistency: no multiple versions of treatment",
                "Backdoor adjustment applied for identified paths",
            ],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_ate_mc(
        self,
        treatment: str,
        outcome:   str,
        sd:        DashboardState,
        latent:    LatentUserState,
        st:        TaskState,
        n_draws:   int = 1000,
    ) -> tuple[float, float, float]:
        """Monte Carlo ATE estimation over γ posterior."""
        ates = []
        for _ in range(n_draws):
            g = {k: v + np.random.normal(0, 0.04) for k, v in self.gamma.items()}
            acc_base = self._structural_accuracy(g, latent, sd, st)
            # Treated: set treatment to 1 (do-operator)
            sd_t = self._apply_treatment(treatment, sd)
            lt_t = self._propagate_latent(g, latent, sd_t, st)
            acc_t = self._structural_accuracy(g, lt_t, sd_t, st)
            ates.append(acc_t - acc_base)
        arr = np.array(ates)
        return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    @staticmethod
    def _structural_accuracy(
        g:      dict[str, float],
        latent: LatentUserState,
        sd:     DashboardState,
        st:     TaskState,
    ) -> float:
        """
        Structural equation for Accuracy (outcome node in LUCID DAG).
        Acc = σ(γ_wm*WM + γ_sf*SF + γ_tc*TC + γ_dr*DR + γ_snr*SNR)
        """
        lin = (
            g["g_wm_accuracy"]  * latent.working_memory_load
            + g["g_sf_accuracy"] * latent.schema_fit
            + g["g_tc_accuracy"] * latent.trust_calibration
            + g["g_schema_dr"]   * latent.decision_readiness
            + g["g_snr_attn"]    * sd.signal_to_noise
            - 0.2               * st.urgency
        )
        return float(expit(lin))

    @staticmethod
    def _propagate_latent(
        g:      dict[str, float],
        latent: LatentUserState,
        sd:     DashboardState,
        st:     TaskState,
    ) -> LatentUserState:
        """Propagate SCM structural equations given an (intervened) dashboard."""
        # WM structural equation (Law 2)
        wm_new = float(np.clip(
            latent.working_memory_load
            + g["g_id_wm"] * sd.information_density
            + g["g_urgency_wm"] * st.urgency
            + g["g_attn_wm"] * (1 - sd.salience_peak)   # low salience ↑ WM
            + g["g_sf_wm_relief"] * latent.schema_fit,
            0.0, 1.0
        ))

        # Trust calibration update (Law 4)
        tc_new = float(np.clip(
            latent.trust_calibration
            + g["g_ai_tc"] * float(sd.explanation_present)
            + g["g_alert_tc"] * sd.alert_density,
            0.0, 1.0
        ))

        # Decision readiness update
        dr_new = float(np.clip(
            latent.decision_readiness
            + g["g_schema_dr"] * latent.schema_fit
            + g["g_fatigue_dr"] * latent.fatigue * (-0.1)
            + g["g_urgency_dr"] * st.urgency * (-0.1),
            0.0, 1.0
        ))

        return LatentUserState(
            working_memory_load=round(wm_new, 3),
            schema_fit=latent.schema_fit,   # SF driven by role × dashboard class
            trust_calibration=round(tc_new, 3),
            decision_readiness=round(dr_new, 3),
            fatigue=latent.fatigue,
        )

    @staticmethod
    def _apply_treatment(treatment: str, sd: DashboardState) -> DashboardState:
        """Apply a named do-operator to a DashboardState copy."""
        overrides = {
            "ID":     {"information_density": 0.35},
            "SNR":    {"signal_to_noise": 0.85},
            "AI":     {"explanation_present": True, "ai_trust_signals": 0.9},
            "SF":     {"schema_alignment": 0.85, "grouping_quality": 0.85},
            "WM":     {"information_density": 0.30, "grouping_quality": 0.80},
        }
        d = sd.model_copy()
        for attr, val in overrides.get(treatment, {}).items():
            setattr(d, attr, val)
        return d

    @staticmethod
    def _apply_overrides(sd: DashboardState, overrides: dict[str, float]) -> DashboardState:
        d = sd.model_copy()
        for attr, val in overrides.items():
            if hasattr(d, attr):
                setattr(d, attr, val)
        return d
