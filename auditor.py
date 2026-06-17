"""
Module 5 — Dashboard Auditor
Implements:
  - Cognitive overload detection
  - Trust problem detection
  - Primary bottleneck identification
  - Ranked intervention recommendations (MVP 16-arm library)
  - DIQ score computation
  - Forecast (TFT proxy for MVP)
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.special import expit

from app.models.schemas import (
    CognitiveBottleneck,
    DashboardAudit,
    DashboardState,
    EvidenceGrade,
    Forecast,
    Intervention,
    LatentUserState,
    TaskState,
    UserRole,
)
from app.modules.causal_engine import (
    CausalEstimate,
    StructuralCausalEngine,
    compute_dcf,
    compute_diq,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Intervention Library (MVP 16 arms — Appendix B of spec)
# ---------------------------------------------------------------------------

INTERVENTION_LIBRARY = [
    {
        "arm_id": "A01", "name": "reduce_id",
        "mechanism": "M2 (WM load)",
        "description": "Reduce information density by 35–40%",
        "evidence_grade": EvidenceGrade.A,
        "effect_on_wm": -0.20, "effect_on_sf": 0.0, "effect_on_tc": 0.0, "effect_on_dr": +0.05,
        "requires": {"information_density": (0.55, 1.0)},   # triggers when ID is high
    },
    {
        "arm_id": "A02", "name": "increase_snr",
        "mechanism": "M1 (attention)",
        "description": "Increase signal-to-noise ratio via highlighting critical elements",
        "evidence_grade": EvidenceGrade.A,
        "effect_on_wm": -0.10, "effect_on_sf": 0.05, "effect_on_tc": 0.0, "effect_on_dr": +0.10,
        "requires": {"signal_to_noise": (0.0, 0.55)},
    },
    {
        "arm_id": "A03", "name": "add_explanation",
        "mechanism": "M4 (trust)",
        "description": "Add AI explanations to improve trust calibration",
        "evidence_grade": EvidenceGrade.B,
        "effect_on_wm": 0.0, "effect_on_sf": 0.0, "effect_on_tc": +0.25, "effect_on_dr": +0.10,
        "requires": {"trust_calibration_low": True},
    },
    {
        "arm_id": "A04", "name": "simplify_ai",
        "mechanism": "M4 (trust)",
        "description": "Reduce AI recommendation complexity",
        "evidence_grade": EvidenceGrade.B,
        "effect_on_wm": -0.05, "effect_on_sf": 0.0, "effect_on_tc": +0.15, "effect_on_dr": +0.05,
        "requires": {"ai_complexity": (0.6, 1.0)},
    },
    {
        "arm_id": "A05", "name": "progressive_disclosure",
        "mechanism": "M2 (WM load)",
        "description": "Hide non-critical metrics behind expand controls",
        "evidence_grade": EvidenceGrade.A,
        "effect_on_wm": -0.25, "effect_on_sf": 0.05, "effect_on_tc": 0.0, "effect_on_dr": +0.10,
        "requires": {"information_density": (0.60, 1.0)},
    },
    {
        "arm_id": "A06", "name": "reduce_metrics",
        "mechanism": "M2 (WM load)",
        "description": "Remove ≥20% of currently visible metrics",
        "evidence_grade": EvidenceGrade.A,
        "effect_on_wm": -0.20, "effect_on_sf": 0.0, "effect_on_tc": 0.0, "effect_on_dr": +0.05,
        "requires": {"widget_count_high": True},
    },
    {
        "arm_id": "A07", "name": "increase_grouping",
        "mechanism": "M3 (schema)",
        "description": "Add visual grouping to match schema structure",
        "evidence_grade": EvidenceGrade.B,
        "effect_on_wm": -0.10, "effect_on_sf": +0.20, "effect_on_tc": 0.0, "effect_on_dr": +0.10,
        "requires": {"schema_fit_low": True},
    },
    {
        "arm_id": "A08", "name": "highlight_critical",
        "mechanism": "M1 (attention)",
        "description": "Increase visual salience of task-critical signals",
        "evidence_grade": EvidenceGrade.A,
        "effect_on_wm": -0.08, "effect_on_sf": 0.0, "effect_on_tc": 0.0, "effect_on_dr": +0.12,
        "requires": {"signal_to_noise": (0.0, 0.65)},
    },
    {
        "arm_id": "A09", "name": "remove_decorative",
        "mechanism": "M1 (attention)",
        "description": "Remove visual elements with no informational value",
        "evidence_grade": EvidenceGrade.B,
        "effect_on_wm": -0.08, "effect_on_sf": 0.0, "effect_on_tc": 0.0, "effect_on_dr": +0.05,
        "requires": {"visual_complexity": (0.6, 1.0)},
    },
    {
        "arm_id": "A10", "name": "simplify_navigation",
        "mechanism": "M5 (decision readiness)",
        "description": "Reduce navigation steps to decision point",
        "evidence_grade": EvidenceGrade.B,
        "effect_on_wm": -0.05, "effect_on_sf": +0.05, "effect_on_tc": 0.0, "effect_on_dr": +0.15,
        "requires": {"decision_readiness_low": True},
    },
    {
        "arm_id": "A11", "name": "adaptive_layout",
        "mechanism": "M3 (schema)",
        "description": "Rearrange layout to match user role schema",
        "evidence_grade": EvidenceGrade.B,
        "effect_on_wm": -0.08, "effect_on_sf": +0.25, "effect_on_tc": 0.0, "effect_on_dr": +0.10,
        "requires": {"schema_fit_low": True},
    },
    {
        "arm_id": "A12", "name": "personalized_view",
        "mechanism": "M3 (schema)",
        "description": "Surface most-accessed widgets prominently for this role",
        "evidence_grade": EvidenceGrade.B,
        "effect_on_wm": -0.10, "effect_on_sf": +0.20, "effect_on_tc": +0.05, "effect_on_dr": +0.10,
        "requires": {"schema_fit_low": True},
    },
    {
        "arm_id": "A13", "name": "alert_recalibration",
        "mechanism": "M4 (trust)",
        "description": "Recalibrate alert thresholds to user domain expertise",
        "evidence_grade": EvidenceGrade.B,
        "effect_on_wm": -0.05, "effect_on_sf": 0.0, "effect_on_tc": +0.20, "effect_on_dr": +0.05,
        "requires": {"trust_calibration_low": True},
    },
    {
        "arm_id": "A14", "name": "add_chunking",
        "mechanism": "M2 (WM load)",
        "description": "Add visual chunking boundaries to reduce WM load",
        "evidence_grade": EvidenceGrade.B,
        "effect_on_wm": -0.15, "effect_on_sf": +0.10, "effect_on_tc": 0.0, "effect_on_dr": +0.05,
        "requires": {"working_memory_high": True},
    },
    {
        "arm_id": "A15", "name": "reduce_hierarchy",
        "mechanism": "M2 (WM load)",
        "description": "Flatten hierarchy depth to reduce navigation complexity",
        "evidence_grade": EvidenceGrade.C,
        "effect_on_wm": -0.10, "effect_on_sf": +0.05, "effect_on_tc": 0.0, "effect_on_dr": +0.08,
        "requires": {"hierarchy_depth": (3, 99)},
    },
    {
        "arm_id": "A16", "name": "no_op",
        "mechanism": "—",
        "description": "Baseline: no intervention",
        "evidence_grade": EvidenceGrade.A,
        "effect_on_wm": 0.0, "effect_on_sf": 0.0, "effect_on_tc": 0.0, "effect_on_dr": 0.0,
        "requires": {},
    },
]


class DashboardAuditor:
    """
    Audits a dashboard for cognitive effectiveness problems
    and recommends ranked interventions.
    """

    def __init__(self):
        self._causal = StructuralCausalEngine()

    def audit(
        self,
        sd:     DashboardState,
        latent: LatentUserState,
        st:     TaskState,
        role:   UserRole,
    ) -> DashboardAudit:
        """Full audit pipeline."""
        # 1. DCF + p_success
        dcf, p_success = self._causal.dcf_and_p_success(latent, sd, st)
        diq = compute_diq(latent, sd, st, p_success)

        # 2. Bottlenecks
        bottlenecks = self._detect_bottlenecks(latent, sd, st)

        # 3. Eligible interventions
        eligible = self._filter_eligible(sd, latent)

        # 4. Score and rank
        ranked = self._rank_interventions(eligible, latent, sd, st, p_success)

        # 5. Causal estimates for top interventions
        causal_estimates = self._compute_causal_estimates(ranked[:3], sd, latent, st)

        # 6. Forecast (TFT proxy for MVP — regression from state features)
        forecast = self._forecast(latent, sd, st)

        # 7. Warnings
        warnings = self._generate_warnings(diq, latent, sd, p_success)

        return DashboardAudit(
            diq_score=diq,
            dcf_score=round(dcf, 4),
            p_success=round(p_success, 4),
            bottlenecks=bottlenecks,
            primary_recommendation=ranked[0] if ranked else self._no_op(),
            all_recommendations=ranked,
            causal_estimates=causal_estimates,
            forecast=forecast,
            latent_state=latent,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Bottleneck detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_bottlenecks(
        latent: LatentUserState,
        sd:     DashboardState,
        st:     TaskState,
    ) -> list[CognitiveBottleneck]:
        issues: list[CognitiveBottleneck] = []

        if latent.working_memory_load > 0.68:
            issues.append(CognitiveBottleneck(
                component="WM",
                severity=latent.working_memory_load,
                description="Working memory overload detected",
                root_cause=(
                    f"Information density={sd.information_density:.2f} exceeds capacity. "
                    "Grouping quality={sd.grouping_quality:.2f} provides insufficient chunking."
                ),
            ))

        if latent.schema_fit < 0.45:
            issues.append(CognitiveBottleneck(
                component="SF",
                severity=1 - latent.schema_fit,
                description="Schema mismatch — layout does not match user mental model",
                root_cause=(
                    f"Dashboard class '{sd.dashboard_class}' poorly aligned with user role. "
                    f"Schema alignment={sd.schema_alignment:.2f}."
                ),
            ))

        if latent.trust_calibration < 0.40:
            issues.append(CognitiveBottleneck(
                component="TC",
                severity=1 - latent.trust_calibration,
                description="Trust miscalibration — user may ignore or over-rely on AI signals",
                root_cause=(
                    f"AI explanation present={sd.explanation_present}. "
                    f"Alert density={sd.alert_density:.2f} (high → alert fatigue)."
                ),
            ))

        if latent.decision_readiness < 0.42:
            issues.append(CognitiveBottleneck(
                component="DR",
                severity=1 - latent.decision_readiness,
                description="Low decision readiness — user cannot efficiently commit to decisions",
                root_cause=(
                    f"Task urgency={st.urgency:.2f} combined with low schema fit "
                    f"({latent.schema_fit:.2f}) is suppressing decision readiness."
                ),
            ))

        if latent.fatigue > 1.8:
            issues.append(CognitiveBottleneck(
                component="F",
                severity=min(latent.fatigue / 3, 1.0),
                description="Elevated fatigue detected — decision quality degrading over time",
                root_cause="Extended session duration with high working memory load.",
            ))

        if sd.signal_to_noise < 0.35:
            issues.append(CognitiveBottleneck(
                component="WM",
                severity=1 - sd.signal_to_noise,
                description="Low signal-to-noise ratio — critical signals not perceptually salient",
                root_cause=(
                    f"SNR={sd.signal_to_noise:.2f}. Visual complexity={sd.visual_complexity:.2f} "
                    "is masking key information."
                ),
            ))

        # Sort by severity
        issues.sort(key=lambda b: b.severity, reverse=True)
        return issues

    # ------------------------------------------------------------------
    # Intervention filtering + ranking
    # ------------------------------------------------------------------

    def _filter_eligible(
        self,
        sd:     DashboardState,
        latent: LatentUserState,
    ) -> list[dict]:
        eligible = []
        for arm in INTERVENTION_LIBRARY:
            if arm["arm_id"] == "A16":
                continue
            req = arm.get("requires", {})
            triggered = False

            for k, v in req.items():
                if k == "trust_calibration_low" and latent.trust_calibration < 0.45:
                    triggered = True
                elif k == "schema_fit_low" and latent.schema_fit < 0.50:
                    triggered = True
                elif k == "working_memory_high" and latent.working_memory_load > 0.65:
                    triggered = True
                elif k == "decision_readiness_low" and latent.decision_readiness < 0.45:
                    triggered = True
                elif k == "widget_count_high" and sd.widget_count > 20:
                    triggered = True
                elif isinstance(v, tuple) and hasattr(sd, k):
                    val = getattr(sd, k)
                    if v[0] <= val <= v[1]:
                        triggered = True
                elif isinstance(v, tuple) and hasattr(latent, k):
                    val = getattr(latent, k)
                    if v[0] <= val <= v[1]:
                        triggered = True

            if triggered or not req:
                eligible.append(arm)

        return eligible

    def _rank_interventions(
        self,
        arms:      list[dict],
        latent:    LatentUserState,
        sd:        DashboardState,
        st:        TaskState,
        p_success: float,
    ) -> list[Intervention]:
        scored: list[tuple[float, float, dict]] = []

        for arm in arms:
            # Expected accuracy gain via SCM structural equations
            wm_new = float(np.clip(latent.working_memory_load + arm["effect_on_wm"], 0, 1))
            sf_new = float(np.clip(latent.schema_fit + arm["effect_on_sf"], 0, 1))
            tc_new = float(np.clip(latent.trust_calibration + arm["effect_on_tc"], 0, 1))
            dr_new = float(np.clip(latent.decision_readiness + arm["effect_on_dr"], 0, 1))

            p_new = float(expit(
                -0.60 * wm_new
                + 0.50 * sf_new
                + 0.35 * tc_new
                + 0.40 * dr_new
                + 0.35 * sd.signal_to_noise
                - 0.20 * st.urgency
            ))

            gain      = p_new - p_success
            cvar_gain = gain * 0.75   # conservative CVaR estimate

            # Safety: only recommend if gain > 0
            if gain <= 0:
                continue

            # Evidence grade multiplier
            grade_mult = {"A": 1.0, "B": 0.85, "C": 0.65, "D": 0.40}[arm["evidence_grade"].value]
            score = gain * grade_mult

            # E-value for recommendation
            rr = max(1.0 + abs(gain), 1.01)
            e_val = float(rr + np.sqrt(rr * (rr - 1)))

            scored.append((score, e_val, arm, gain, cvar_gain))

        # Sort descending
        scored.sort(key=lambda x: x[0], reverse=True)

        result = []
        for score, e_val, arm, gain, cvar_gain in scored:
            result.append(Intervention(
                arm_id=arm["arm_id"],
                name=arm["name"],
                mechanism=arm["mechanism"],
                expected_gain=round(gain, 4),
                cvar_gain=round(cvar_gain, 4),
                evidence_grade=arm["evidence_grade"],
                e_value=round(e_val, 3),
                safety_approved=gain > 0,
            ))

        # Always append no_op as last resort
        result.append(self._no_op())
        return result

    # ------------------------------------------------------------------
    # Causal estimates for recommended arms
    # ------------------------------------------------------------------

    def _compute_causal_estimates(
        self,
        top_arms:  list[Intervention],
        sd:        DashboardState,
        latent:    LatentUserState,
        st:        TaskState,
    ) -> list[CausalEstimate]:
        estimates = []
        treatment_map = {
            "reduce_id":           ("ID", "accuracy"),
            "increase_snr":        ("SNR", "accuracy"),
            "add_explanation":     ("AI", "TC"),
            "progressive_disclosure": ("ID", "accuracy"),
        }
        for arm in top_arms:
            t, o = treatment_map.get(arm.name, ("WM", "accuracy"))
            estimates.append(self._causal.estimate_ate(t, o, sd, latent, st))
        return estimates

    # ------------------------------------------------------------------
    # Forecast (TFT proxy for MVP)
    # ------------------------------------------------------------------

    @staticmethod
    def _forecast(
        latent: LatentUserState,
        sd:     DashboardState,
        st:     TaskState,
    ) -> Forecast:
        """
        MVP forecast: regression-based prediction of 10-step accuracy + workload.
        Production: TFT ensemble with conformal calibration.
        """
        # Base accuracy
        base_acc = float(expit(
            -0.6 * latent.working_memory_load
            + 0.5 * latent.schema_fit
            + 0.35 * latent.trust_calibration
            + 0.4 * latent.decision_readiness
            + 0.35 * sd.signal_to_noise
            - 0.2 * st.urgency
        ))

        # Fatigue-adjusted trajectory over 10 steps
        fatigue_trend = 0.02 * latent.fatigue   # accuracy decays with fatigue

        acc_p50 = float(np.clip(base_acc - 5 * fatigue_trend * 0.5, 0.1, 0.99))
        acc_p10 = float(np.clip(acc_p50 - 0.12, 0.05, acc_p50))
        acc_p90 = float(np.clip(acc_p50 + 0.10, acc_p50, 0.99))

        # Workload trajectory
        wm_base = latent.working_memory_load
        wm_p50  = float(np.clip(wm_base + 5 * 0.01 * latent.fatigue, 0, 1))
        wm_p10  = float(np.clip(wm_p50 - 0.08, 0, wm_p50))
        wm_p90  = float(np.clip(wm_p50 + 0.08, wm_p50, 1))

        return Forecast(
            accuracy_p10=round(acc_p10, 3),
            accuracy_p50=round(acc_p50, 3),
            accuracy_p90=round(acc_p90, 3),
            workload_p10=round(wm_p10, 3),
            workload_p50=round(wm_p50, 3),
            workload_p90=round(wm_p90, 3),
            horizon_steps=10,
        )

    # ------------------------------------------------------------------
    # Warnings
    # ------------------------------------------------------------------

    @staticmethod
    def _generate_warnings(
        diq:       float,
        latent:    LatentUserState,
        sd:        DashboardState,
        p_success: float,
    ) -> list[str]:
        w = []
        if diq < 40:
            w.append(f"CRITICAL: DIQ={diq:.1f} — dashboard is likely impeding decisions.")
        elif diq < 60:
            w.append(f"WARNING: DIQ={diq:.1f} — significant cognitive effectiveness issues detected.")
        if latent.working_memory_load > 0.80:
            w.append("OVERLOAD: Working memory load exceeds 80% capacity threshold.")
        if latent.trust_calibration < 0.30:
            w.append("TRUST RISK: Trust calibration < 0.30 — AI recommendations likely to be ignored.")
        if sd.information_density > 0.85:
            w.append("DENSITY ALERT: Information density > 0.85 — cognitive overload certain for novice users.")
        if p_success < 0.40:
            w.append(f"LOW P_SUCCESS: {p_success:.2f} — predicted decision accuracy below 40%.")
        return w

    @staticmethod
    def _no_op() -> Intervention:
        return Intervention(
            arm_id="A16", name="no_op", mechanism="—",
            expected_gain=0.0, cvar_gain=0.0,
            evidence_grade=EvidenceGrade.A,
            e_value=1.0, safety_approved=True,
        )
