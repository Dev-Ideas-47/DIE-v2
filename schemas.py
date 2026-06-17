"""
DIE v2.0 — Pydantic data models for all API contracts.
"""
from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field
import numpy as np


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class DashboardClass(str, Enum):
    operational  = "operational"
    analytical   = "analytical"
    executive    = "executive"
    monitoring   = "monitoring"


class UserRole(str, Enum):
    clinician  = "clinician"
    analyst    = "analyst"
    executive  = "executive"
    operator   = "operator"
    novice     = "novice"


class DecisionUrgency(str, Enum):
    low    = "low"
    medium = "medium"
    high   = "high"
    critical = "critical"


class EvidenceGrade(str, Enum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"


# ---------------------------------------------------------------------------
# Dashboard State
# ---------------------------------------------------------------------------

class WidgetInfo(BaseModel):
    widget_id:    str
    widget_type:  str                      # chart, kpi, table, alert, map, text
    x: float                               # normalised [0,1]
    y: float
    w: float
    h: float
    information_density: float = Field(ge=0, le=1)
    salience: float            = Field(ge=0, le=1)
    is_critical: bool          = False


class DashboardState(BaseModel):
    """S_d ∈ ℝ^32 — visual / interaction / AI / context-fit dimensions."""
    dashboard_id:          str
    dashboard_class:       DashboardClass
    class_confidence:      float

    # Visual sub-vector (8-d)
    information_density:   float = Field(ge=0, le=1, description="Overall ID")
    signal_to_noise:       float = Field(ge=0, le=1)
    visual_complexity:     float = Field(ge=0, le=1)
    colour_entropy:        float = Field(ge=0, le=1)
    layout_symmetry:       float = Field(ge=0, le=1)
    chart_density:         float = Field(ge=0, le=1)
    text_density:          float = Field(ge=0, le=1)
    salience_peak:         float = Field(ge=0, le=1)

    # Interaction sub-vector (8-d)
    widget_count:          int
    drill_depth:           int
    filter_count:          int
    navigation_steps:      int
    click_target_area:     float
    scroll_required:       float
    grouping_quality:      float = Field(ge=0, le=1)
    hierarchy_depth:       int

    # AI/alert sub-vector (8-d)
    ai_recommendation_count: int
    alert_count:           int
    explanation_present:   bool
    ai_complexity:         float = Field(ge=0, le=1)
    alert_calibration:     float = Field(ge=0, le=1)
    ai_prominence:         float = Field(ge=0, le=1)
    alert_density:         float = Field(ge=0, le=1)
    ai_trust_signals:      float = Field(ge=0, le=1)

    # Context-fit sub-vector (8-d)
    schema_alignment:      float = Field(ge=0, le=1)
    task_relevance:        float = Field(ge=0, le=1)
    role_appropriateness:  float = Field(ge=0, le=1)
    urgency_signalling:    float = Field(ge=0, le=1)
    decision_support:      float = Field(ge=0, le=1)
    cognitive_flow:        float = Field(ge=0, le=1)
    progressive_disclosure: float = Field(ge=0, le=1)
    personalization:       float = Field(ge=0, le=1)

    # Widget inventory
    widgets:               list[WidgetInfo] = []

    def to_vector(self) -> list[float]:
        """Return the 32-d S_d feature vector."""
        return [
            self.information_density, self.signal_to_noise,
            self.visual_complexity,   self.colour_entropy,
            self.layout_symmetry,     self.chart_density,
            self.text_density,        self.salience_peak,
            self.widget_count / 50,   self.drill_depth / 10,
            self.filter_count / 20,   self.navigation_steps / 10,
            self.click_target_area,   self.scroll_required,
            self.grouping_quality,    self.hierarchy_depth / 5,
            self.ai_recommendation_count / 10, self.alert_count / 20,
            float(self.explanation_present),   self.ai_complexity,
            self.alert_calibration,   self.ai_prominence,
            self.alert_density,       self.ai_trust_signals,
            self.schema_alignment,    self.task_relevance,
            self.role_appropriateness, self.urgency_signalling,
            self.decision_support,    self.cognitive_flow,
            self.progressive_disclosure, self.personalization,
        ]


# ---------------------------------------------------------------------------
# Latent User State
# ---------------------------------------------------------------------------

class LatentUserState(BaseModel):
    """S_u ∈ ℝ^5 — posterior mean from UKF."""
    working_memory_load:  float = Field(ge=0, le=1, description="WM load")
    schema_fit:           float = Field(ge=0, le=1, description="SF")
    trust_calibration:    float = Field(ge=0, le=1, description="TC")
    decision_readiness:   float = Field(ge=0, le=1, description="DR")
    fatigue:              float = Field(ge=0,        description="F ∈ ℝ⁺")
    covariance:           list[list[float]] = Field(
        default_factory=lambda: [[0.1]*5]*5,
        description="5×5 posterior covariance"
    )
    state_reset:          bool  = False
    filter_mode:          str   = "UKF"   # UKF | RBPF


# ---------------------------------------------------------------------------
# Task State
# ---------------------------------------------------------------------------

class TaskState(BaseModel):
    """S_t ∈ ℝ^6."""
    urgency:             float = Field(ge=0, le=1)
    uncertainty:         float = Field(ge=0, le=1)
    stakes:              float = Field(ge=0, le=1)
    decision_type:       float = Field(ge=0, le=1)   # 0=routine → 1=novel
    interactivity:       float = Field(ge=0, le=1)
    time_horizon:        float = Field(ge=0, le=1)   # 0=immediate → 1=long-term

    @classmethod
    def from_urgency(cls, urgency: DecisionUrgency) -> "TaskState":
        urgency_map = {
            DecisionUrgency.low:      0.1,
            DecisionUrgency.medium:   0.4,
            DecisionUrgency.high:     0.75,
            DecisionUrgency.critical: 1.0,
        }
        u = urgency_map[urgency]
        return cls(
            urgency=u,
            uncertainty=0.5,
            stakes=u,
            decision_type=0.5,
            interactivity=0.5,
            time_horizon=1 - u,
        )


# ---------------------------------------------------------------------------
# Causal / SCM
# ---------------------------------------------------------------------------

class CausalEstimate(BaseModel):
    estimand:          str
    estimate:          float
    ci_95_low:         float
    ci_95_high:        float
    identifiable:      bool
    adjustment_set:    list[str]
    e_value:           float
    evidence_grade:    EvidenceGrade
    p_value:           Optional[float] = None
    assumptions:       list[str] = []


class CounterfactualResult(BaseModel):
    intervention:              str
    estimated_accuracy_gain:   float
    estimated_workload_change: float
    ci_accuracy_low:           float
    ci_accuracy_high:          float
    ci_workload_low:           float
    ci_workload_high:          float
    identifiable:              bool
    e_value:                   float
    n_simulations:             int
    shrinkage_to_prior:        float
    assumptions:               list[str]


# ---------------------------------------------------------------------------
# Intervention / Bandit
# ---------------------------------------------------------------------------

class Intervention(BaseModel):
    arm_id:            str
    name:              str
    mechanism:         str
    expected_gain:     float
    cvar_gain:         float
    evidence_grade:    EvidenceGrade
    e_value:           float
    safety_approved:   bool


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------

class Forecast(BaseModel):
    accuracy_p10:  float
    accuracy_p50:  float
    accuracy_p90:  float
    workload_p10:  float
    workload_p50:  float
    workload_p90:  float
    horizon_steps: int = 10


# ---------------------------------------------------------------------------
# Digital Twin Simulation
# ---------------------------------------------------------------------------

class SimulationScenario(BaseModel):
    scenario_name:   str
    user_role:       UserRole
    urgency:         DecisionUrgency
    modifications:   dict[str, float] = Field(
        default_factory=dict,
        description="Dashboard feature overrides, e.g. {'information_density': 0.3}"
    )


class SimulationResult(BaseModel):
    scenario_name:          str
    predicted_accuracy:     float
    predicted_workload:     float
    ci_accuracy:            tuple[float, float]
    ci_workload:            tuple[float, float]
    dcf_score:              float
    diq_score:              float
    latent_state:           LatentUserState
    counterfactuals:        list[CounterfactualResult] = []
    bottlenecks:            list[str] = []


# ---------------------------------------------------------------------------
# Audit / Diagnosis
# ---------------------------------------------------------------------------

class CognitiveBottleneck(BaseModel):
    component:   str     # 'WM', 'SF', 'TC', 'DR', 'F'
    severity:    float   # 0–1
    description: str
    root_cause:  str


class DashboardAudit(BaseModel):
    diq_score:                float = Field(ge=0, le=100)
    dcf_score:                float
    p_success:                float = Field(ge=0, le=1)
    bottlenecks:              list[CognitiveBottleneck]
    primary_recommendation:   Intervention
    all_recommendations:      list[Intervention]
    causal_estimates:         list[CausalEstimate]
    forecast:                 Forecast
    latent_state:             LatentUserState
    warnings:                 list[str] = []


# ---------------------------------------------------------------------------
# Full Analysis Response
# ---------------------------------------------------------------------------

class AnalysisRequest(BaseModel):
    user_role:    UserRole           = UserRole.analyst
    urgency:      DecisionUrgency    = DecisionUrgency.medium
    session_id:   Optional[str]      = None
    simulate_scenarios: bool         = True


class AnalysisResponse(BaseModel):
    session_id:         str
    dashboard_state:    DashboardState
    latent_user_state:  LatentUserState
    task_state:         TaskState
    audit:              DashboardAudit
    digital_twin_sims:  list[SimulationResult] = []
    processing_ms:      float
    warnings:           list[str] = []
