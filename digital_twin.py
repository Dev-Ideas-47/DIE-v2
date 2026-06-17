"""
Module 4 — Dashboard Digital Twin (DDT)
Core feature. Implements:
  - Layout change simulation
  - Novice vs expert user simulation
  - Urgency level simulation
  - Decision accuracy and workload prediction with confidence intervals
  - Pre-registered comparison of current vs redesigned dashboards
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.special import expit

from app.models.schemas import (
    CounterfactualResult,
    DashboardState,
    DecisionUrgency,
    LatentUserState,
    SimulationResult,
    SimulationScenario,
    TaskState,
    UserRole,
)
from app.modules.causal_engine import StructuralCausalEngine, compute_dcf, compute_diq, GAMMA
from app.modules.cognitive_engine import CognitiveEngine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Role → expertise-calibrated S_u adjustments
# ---------------------------------------------------------------------------

ROLE_STATE_ADJUSTMENTS = {
    UserRole.novice:     {"schema_fit": -0.20, "working_memory_load": +0.20, "trust_calibration": -0.15, "decision_readiness": -0.15},
    UserRole.analyst:    {"schema_fit": +0.05, "working_memory_load": -0.05, "trust_calibration": +0.05, "decision_readiness": +0.05},
    UserRole.executive:  {"schema_fit": +0.10, "working_memory_load": -0.15, "trust_calibration": +0.10, "decision_readiness": +0.15},
    UserRole.clinician:  {"schema_fit": +0.10, "working_memory_load": -0.10, "trust_calibration": +0.05, "decision_readiness": +0.10},
    UserRole.operator:   {"schema_fit": +0.15, "working_memory_load": -0.20, "trust_calibration": +0.00, "decision_readiness": +0.20},
}

URGENCY_STATE_ADJUSTMENTS = {
    DecisionUrgency.low:      {"working_memory_load": -0.05, "decision_readiness": +0.05, "fatigue": 0.8},
    DecisionUrgency.medium:   {"working_memory_load": +0.00, "decision_readiness": +0.00, "fatigue": 1.0},
    DecisionUrgency.high:     {"working_memory_load": +0.15, "decision_readiness": -0.10, "fatigue": 1.3},
    DecisionUrgency.critical: {"working_memory_load": +0.30, "decision_readiness": -0.25, "fatigue": 1.8},
}

# ---------------------------------------------------------------------------
# Named redesign scenarios (LUCID Intervention Library)
# ---------------------------------------------------------------------------

REDESIGN_SCENARIOS = {
    "reduce_id": {
        "description": "Reduce information density by 40%",
        "overrides": {"information_density": None, "chart_density": None},   # computed dynamically
        "id_factor": 0.60,
    },
    "increase_snr": {
        "description": "Increase signal-to-noise ratio",
        "overrides": {"signal_to_noise": 0.85, "salience_peak": 0.85},
    },
    "add_explanation": {
        "description": "Add AI explanations",
        "overrides": {"explanation_present": True, "ai_trust_signals": 0.85, "ai_complexity": 0.3},
    },
    "simplify_layout": {
        "description": "Reduce visual complexity + improve grouping",
        "overrides": {"visual_complexity": 0.30, "grouping_quality": 0.85, "information_density": None},
        "id_factor": 0.70,
    },
    "progressive_disclosure": {
        "description": "Hide non-critical metrics behind expand",
        "overrides": {"progressive_disclosure": 0.9, "information_density": None, "widget_count": None},
        "id_factor": 0.55,
        "widget_factor": 0.6,
    },
    "highlight_critical": {
        "description": "Increase salience of task-critical signals",
        "overrides": {"salience_peak": 0.90, "signal_to_noise": 0.80},
    },
    "remove_decorative": {
        "description": "Strip decorative elements with no informational value",
        "overrides": {"visual_complexity": 0.25, "colour_entropy": 0.30},
    },
    "add_chunking": {
        "description": "Add visual chunking / Gestalt grouping",
        "overrides": {"grouping_quality": 0.90, "layout_symmetry": 0.75},
    },
}


class DashboardDigitalTwin:
    """
    Simulates alternative dashboard states and predicts cognitive outcomes.
    """

    def __init__(self):
        self._causal  = StructuralCausalEngine()
        self._cognitive = CognitiveEngine()

    # ------------------------------------------------------------------
    # Main entry: run all default scenarios
    # ------------------------------------------------------------------

    def run_standard_simulations(
        self,
        sd:     DashboardState,
        latent: LatentUserState,
        st:     TaskState,
        role:   UserRole,
        urgency: DecisionUrgency,
    ) -> list[SimulationResult]:
        """
        Run the standard DIE simulation suite:
        1. Baseline (current state)
        2. Novice vs Expert comparison
        3. Low vs Critical urgency
        4. Top 3 redesign recommendations
        """
        results: list[SimulationResult] = []

        # 1. Baseline
        results.append(self._simulate(
            "Baseline (current user + urgency)", sd, latent, st, role, urgency
        ))

        # 2. Novice simulation
        if role != UserRole.novice:
            results.append(self._simulate(
                "Novice user (same dashboard)", sd, latent, st, UserRole.novice, urgency
            ))

        # 3. Expert simulation
        if role not in (UserRole.analyst, UserRole.clinician):
            results.append(self._simulate(
                "Expert analyst (same dashboard)", sd, latent, st, UserRole.analyst, urgency
            ))

        # 4. Critical urgency
        if urgency != DecisionUrgency.critical:
            results.append(self._simulate(
                "Critical urgency scenario", sd, latent, st, role, DecisionUrgency.critical
            ))

        # 5. Redesign: reduce information density
        sd_redesign = self._apply_redesign(sd, "reduce_id")
        latent_redesign = self._recompute_latent(sd_redesign, latent, st)
        results.append(self._simulate(
            "Redesign: reduce information density", sd_redesign, latent_redesign, st, role, urgency
        ))

        # 6. Redesign: add explanations + increase SNR
        sd_redesign2 = self._apply_redesign(sd, "add_explanation")
        sd_redesign2 = self._apply_redesign(sd_redesign2, "increase_snr")
        latent_redesign2 = self._recompute_latent(sd_redesign2, latent, st)
        results.append(self._simulate(
            "Redesign: AI explanations + SNR boost", sd_redesign2, latent_redesign2, st, role, urgency
        ))

        # 7. Redesign: progressive disclosure
        sd_redesign3 = self._apply_redesign(sd, "progressive_disclosure")
        latent_redesign3 = self._recompute_latent(sd_redesign3, latent, st)
        results.append(self._simulate(
            "Redesign: progressive disclosure", sd_redesign3, latent_redesign3, st, role, urgency
        ))

        return results

    # ------------------------------------------------------------------
    # Custom scenario runner
    # ------------------------------------------------------------------

    def run_custom_scenario(
        self,
        scenario: SimulationScenario,
        sd:       DashboardState,
        latent:   LatentUserState,
        st:       TaskState,
    ) -> SimulationResult:
        sd_mod  = self._apply_overrides(sd, scenario.modifications)
        st_mod  = TaskState.from_urgency(scenario.urgency)
        lt_mod  = self._recompute_latent(sd_mod, latent, st_mod)
        lt_adj  = self._adjust_for_role(lt_mod, scenario.user_role)
        lt_adj  = self._adjust_for_urgency(lt_adj, scenario.urgency)
        return self._simulate(scenario.scenario_name, sd_mod, lt_adj, st_mod, scenario.user_role, scenario.urgency)

    # ------------------------------------------------------------------
    # Core simulation engine
    # ------------------------------------------------------------------

    def _simulate(
        self,
        name:   str,
        sd:     DashboardState,
        latent: LatentUserState,
        st:     TaskState,
        role:   UserRole,
        urgency: DecisionUrgency,
    ) -> SimulationResult:
        """
        Run Monte Carlo simulation over γ posterior → predicted outcomes with CIs.
        """
        # Apply role + urgency adjustments
        lt_adj = self._adjust_for_role(latent, role)
        lt_adj = self._adjust_for_urgency(lt_adj, urgency)
        st_adj = TaskState.from_urgency(urgency)

        dcf       = compute_dcf(lt_adj, sd, st_adj)
        p_success = float(expit(dcf))
        diq       = compute_diq(lt_adj, sd, st_adj, p_success)

        # Monte Carlo over γ uncertainty
        n_mc = 2000
        acc_samples  = []
        work_samples = []

        for _ in range(n_mc):
            g = {k: v + np.random.normal(0, 0.05) for k, v in GAMMA.items()}

            # Structural accuracy
            lin = (
                g["g_wm_accuracy"]  * lt_adj.working_memory_load
                + g["g_sf_accuracy"] * lt_adj.schema_fit
                + g["g_tc_accuracy"] * lt_adj.trust_calibration
                + g["g_schema_dr"]   * lt_adj.decision_readiness
                + g["g_snr_attn"]    * sd.signal_to_noise
                - 0.2               * st_adj.urgency
            )
            acc = float(expit(lin + np.random.normal(0, 0.05)))
            acc_samples.append(acc)

            # Workload = WM load ± noise
            wm = float(np.clip(
                lt_adj.working_memory_load
                + g["g_id_wm"] * sd.information_density * 0.1
                + np.random.normal(0, 0.03),
                0, 1,
            ))
            work_samples.append(wm)

        acc_arr  = np.array(acc_samples)
        work_arr = np.array(work_samples)

        # Counterfactual comparison (reduce_id as primary recommendation)
        cf = self._causal.counterfactual(
            "reduce_id",
            {"information_density": sd.information_density * 0.6},
            sd, lt_adj, st_adj,
            n_sessions=50,
        )

        # Identify bottlenecks
        bottlenecks = self._identify_bottlenecks(lt_adj, sd)

        return SimulationResult(
            scenario_name=name,
            predicted_accuracy=round(float(acc_arr.mean()), 3),
            predicted_workload=round(float(work_arr.mean()), 3),
            ci_accuracy=(round(float(np.percentile(acc_arr, 2.5)), 3),
                         round(float(np.percentile(acc_arr, 97.5)), 3)),
            ci_workload=(round(float(np.percentile(work_arr, 2.5)), 3),
                         round(float(np.percentile(work_arr, 97.5)), 3)),
            dcf_score=round(dcf, 3),
            diq_score=diq,
            latent_state=lt_adj,
            counterfactuals=[cf],
            bottlenecks=bottlenecks,
        )

    # ------------------------------------------------------------------
    # State adjusters
    # ------------------------------------------------------------------

    @staticmethod
    def _adjust_for_role(latent: LatentUserState, role: UserRole) -> LatentUserState:
        adj = ROLE_STATE_ADJUSTMENTS.get(role, {})
        return LatentUserState(
            working_memory_load=float(np.clip(latent.working_memory_load + adj.get("working_memory_load", 0), 0, 1)),
            schema_fit=float(np.clip(latent.schema_fit + adj.get("schema_fit", 0), 0, 1)),
            trust_calibration=float(np.clip(latent.trust_calibration + adj.get("trust_calibration", 0), 0, 1)),
            decision_readiness=float(np.clip(latent.decision_readiness + adj.get("decision_readiness", 0), 0, 1)),
            fatigue=latent.fatigue,
        )

    @staticmethod
    def _adjust_for_urgency(latent: LatentUserState, urgency: DecisionUrgency) -> LatentUserState:
        adj = URGENCY_STATE_ADJUSTMENTS.get(urgency, {})
        return LatentUserState(
            working_memory_load=float(np.clip(latent.working_memory_load + adj.get("working_memory_load", 0), 0, 1)),
            schema_fit=latent.schema_fit,
            trust_calibration=latent.trust_calibration,
            decision_readiness=float(np.clip(latent.decision_readiness + adj.get("decision_readiness", 0), 0, 1)),
            fatigue=float(np.clip(latent.fatigue * adj.get("fatigue", 1.0), 0, 10)),
        )

    @staticmethod
    def _recompute_latent(
        sd:         DashboardState,
        latent:     LatentUserState,
        st:         TaskState,
    ) -> LatentUserState:
        """Propagate SCM structural equations through the new dashboard state."""
        g = GAMMA
        wm_new = float(np.clip(
            latent.working_memory_load
            + g["g_id_wm"] * (sd.information_density - 0.5)
            + g["g_attn_wm"] * (1 - sd.salience_peak)
            + g["g_sf_wm_relief"] * (latent.schema_fit - 0.5),
            0, 1,
        ))
        tc_new = float(np.clip(
            latent.trust_calibration
            + g["g_ai_tc"] * float(sd.explanation_present)
            + g["g_alert_tc"] * (sd.alert_density - 0.3),
            0, 1,
        ))
        dr_new = float(np.clip(
            latent.decision_readiness
            + g["g_schema_dr"] * (sd.schema_alignment - 0.5)
            + g["g_urgency_dr"] * (-st.urgency * 0.1),
            0, 1,
        ))
        return LatentUserState(
            working_memory_load=round(wm_new, 3),
            schema_fit=latent.schema_fit,
            trust_calibration=round(tc_new, 3),
            decision_readiness=round(dr_new, 3),
            fatigue=latent.fatigue,
        )

    @staticmethod
    def _apply_redesign(sd: DashboardState, name: str) -> DashboardState:
        """Apply a named redesign scenario to a DashboardState."""
        recipe = REDESIGN_SCENARIOS.get(name, {})
        d = sd.model_copy()
        for attr, val in recipe.get("overrides", {}).items():
            if val is None:
                # Apply factor transform
                if attr == "information_density":
                    setattr(d, attr, float(np.clip(getattr(d, attr) * recipe.get("id_factor", 1.0), 0, 1)))
                elif attr == "widget_count":
                    setattr(d, attr, max(1, int(getattr(d, attr) * recipe.get("widget_factor", 1.0))))
                elif attr == "chart_density":
                    setattr(d, attr, float(np.clip(getattr(d, attr) * recipe.get("id_factor", 1.0), 0, 1)))
            else:
                if hasattr(d, attr):
                    setattr(d, attr, val)
        return d

    @staticmethod
    def _apply_overrides(sd: DashboardState, overrides: dict[str, float]) -> DashboardState:
        d = sd.model_copy()
        for attr, val in overrides.items():
            if hasattr(d, attr):
                setattr(d, attr, val)
        return d

    @staticmethod
    def _identify_bottlenecks(latent: LatentUserState, sd: DashboardState) -> list[str]:
        """Identify the top cognitive bottlenecks."""
        issues = []
        if latent.working_memory_load > 0.70:
            issues.append(f"HIGH WM LOAD ({latent.working_memory_load:.2f}) — information density too high")
        if latent.schema_fit < 0.45:
            issues.append(f"LOW SCHEMA FIT ({latent.schema_fit:.2f}) — layout mismatches user mental model")
        if latent.trust_calibration < 0.40:
            issues.append(f"POOR TRUST CALIBRATION ({latent.trust_calibration:.2f}) — AI alerts may be ignored")
        if latent.decision_readiness < 0.40:
            issues.append(f"LOW DECISION READINESS ({latent.decision_readiness:.2f}) — user not primed to decide")
        if latent.fatigue > 2.0:
            issues.append(f"HIGH FATIGUE ({latent.fatigue:.2f}) — session fatigue degrading performance")
        if sd.signal_to_noise < 0.35:
            issues.append(f"LOW SNR ({sd.signal_to_noise:.2f}) — critical signals buried in noise")
        if sd.information_density > 0.80:
            issues.append(f"EXTREME INFO DENSITY ({sd.information_density:.2f}) — cognitive overload likely")
        return issues
