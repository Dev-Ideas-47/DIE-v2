# Dashboard Intelligence Engine v2.0 — MVP

Real-time cognitive effectiveness analysis for dashboards.  
Upload a screenshot → receive S_d state, UKF-inferred S_u, causal ATEs, Digital Twin simulations, and ranked interventions.

---

## Quickstart — Local (no Docker)

### 1. Install dependencies

```bash
pip install flask gunicorn Pillow opencv-python-headless numpy scipy scikit-learn
```

### 2. Run the server

```bash
cd die-mvp
python -m app.main
# Starts on http://localhost:8000
```

Or with gunicorn:

```bash
gunicorn app.main:app --bind 0.0.0.0:8000 --workers 2 --timeout 120
```

---

## Quickstart — Docker

```bash
cd die-mvp
docker compose up --build
# API live at http://localhost:8000
```

---

## API Reference

### `GET /health`

```bash
curl http://localhost:8000/health
# {"status":"ok","engine":"DIE v2.0"}
```

---

### `POST /analyze` — Full analysis pipeline

Upload a dashboard screenshot and receive the complete DIE report.

**Form fields:**

| Field        | Type    | Default    | Options                                              |
|--------------|---------|------------|------------------------------------------------------|
| `file`       | file    | (required) | PNG, JPG                                             |
| `role`       | string  | `analyst`  | `analyst` `clinician` `executive` `operator` `novice`|
| `urgency`    | string  | `medium`   | `low` `medium` `high` `critical`                     |
| `simulate`   | string  | `true`     | `true` `false`                                       |
| `session_id` | string  | (auto)     | Any UUID string                                      |

**Example:**

```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@my_dashboard.png" \
  -F "role=analyst" \
  -F "urgency=high" \
  -F "simulate=true"
```

**Response shape:**

```json
{
  "session_id": "uuid",
  "processing_ms": 450.3,
  "dashboard_state": {
    "dashboard_class": "operational",
    "class_confidence": 0.68,
    "information_density": 0.72,
    "signal_to_noise": 0.41,
    "widget_count": 18,
    "grouping_quality": 0.54,
    "..."
  },
  "latent_user_state": {
    "working_memory_load": 0.74,
    "schema_fit": 0.56,
    "trust_calibration": 0.48,
    "decision_readiness": 0.51,
    "fatigue": 1.02,
    "filter_mode": "UKF"
  },
  "audit": {
    "diq_score": 51.3,
    "dcf_score": 0.051,
    "p_success": 0.513,
    "bottlenecks": [
      {
        "component": "WM",
        "severity": 0.74,
        "description": "Working memory overload detected",
        "root_cause": "Information density=0.72 exceeds capacity..."
      }
    ],
    "primary_recommendation": {
      "arm_id": "A05",
      "name": "progressive_disclosure",
      "mechanism": "M2 (WM load)",
      "expected_gain": 0.082,
      "cvar_gain": 0.061,
      "evidence_grade": "A",
      "e_value": 1.47
    },
    "all_recommendations": [...],
    "forecast": {
      "accuracy_p10": 0.41, "accuracy_p50": 0.52, "accuracy_p90": 0.62,
      "workload_p10": 0.68, "workload_p50": 0.76, "workload_p90": 0.84
    }
  },
  "digital_twin_sims": [
    {
      "scenario_name": "Baseline (current user + urgency)",
      "predicted_accuracy": 0.524,
      "predicted_workload": 0.721,
      "ci_accuracy": [0.489, 0.558],
      "ci_workload": [0.662, 0.781],
      "diq_score": 50.1,
      "bottlenecks": ["HIGH WM LOAD (0.74) ..."]
    },
    {
      "scenario_name": "Novice user (same dashboard)",
      "predicted_accuracy": 0.401,
      "..."
    },
    {
      "scenario_name": "Redesign: reduce information density",
      "predicted_accuracy": 0.587,
      "..."
    }
  ],
  "warnings": ["WARNING: DIQ=51.3 — significant cognitive effectiveness issues detected."]
}
```

---

### `POST /counterfactual` — Causal counterfactual

What would happen if you changed one dashboard feature?

```bash
curl -X POST http://localhost:8000/counterfactual \
  -F "file=@my_dashboard.png" \
  -F "intervention=reduce_id" \
  -F "feature_key=information_density" \
  -F "feature_value=0.35" \
  -F "role=analyst" \
  -F "n_sessions=100"
```

**Response:**

```json
{
  "intervention": "reduce_id",
  "estimated_accuracy_gain": 0.087,
  "estimated_workload_change": -0.19,
  "ci_accuracy_low": 0.041,
  "ci_accuracy_high": 0.134,
  "ci_workload_low": -0.24,
  "ci_workload_high": -0.14,
  "identifiable": true,
  "e_value": 1.38,
  "n_simulations": 5000,
  "shrinkage_to_prior": 0.167,
  "assumptions": ["SUTVA...", "Backdoor adjustment applied..."]
}
```

---

### `POST /simulate` — Custom Digital Twin scenario

```bash
curl -X POST http://localhost:8000/simulate \
  -F "file=@my_dashboard.png" \
  -F 'scenario={"scenario_name":"emergency_room_physician","user_role":"clinician","urgency":"critical","modifications":{"information_density":0.45,"signal_to_noise":0.8}}'
```

---

## Architecture

```
Dashboard Image
       │
       ▼
DashboardAnalyzer          → S_d ∈ ℝ³²  (widget detection, saliency, SNR, density)
       │
       ▼
CognitiveEngine (UKF)      → S_u ∈ ℝ⁵   (WM, SF, TC, DR, Fatigue posterior)
       │
       ▼
StructuralCausalEngine     → DCF, p_success, ATEs, E-values, counterfactuals
       │
       ▼
DashboardAuditor           → DIQ, bottlenecks, ranked 16-arm interventions, forecast
       │
       ▼
DashboardDigitalTwin       → 6 simulation scenarios with CIs (novice/expert/urgency/redesigns)
       │
       ▼
JSON Report
```

## Key Scientific Concepts

| Concept | Implementation |
|---|---|
| S_d dashboard state (ℝ³²) | CV widget detection + saliency + 32 features |
| S_u latent user state (ℝ⁵) | UKF in logit-transformed space; RBPF fallback via Henze-Zirkler test |
| Channel-specific obs. model | 6 families: LogNormal, Bernoulli, Gamma, TruncNormal, Poisson, LogNormal |
| DCF (Dashboard Cognitive Fit) | Linear SCM: β·[WM, SF, TC, DR, ID, SNR, urgency] |
| DIQ score (0–100) | Weighted composite of p_success, state quality, dashboard quality |
| Counterfactual CIs | Monte Carlo over γ posterior (5,000 draws) with shrinkage to class prior |
| E-values | VanderWeele & Ding 2017 — confounding sensitivity per ATE |
| Digital Twin scenarios | 6 standard: baseline, novice, expert, critical urgency, 3 redesigns |
| 16-arm intervention library | A01–A15 + no_op; filtered by triggers, ranked by CVaR-adjusted gain |

## File Structure

```
die-mvp/
├── app/
│   ├── main.py                  ← Flask app + orchestration
│   ├── models/
│   │   └── schemas.py           ← All dataclasses (DashboardState, LatentUserState, ...)
│   └── modules/
│       ├── dashboard_analyzer.py  ← CV pipeline → S_d
│       ├── cognitive_engine.py    ← UKF/RBPF → S_u
│       ├── causal_engine.py       ← SCM, ATEs, counterfactuals, E-values
│       ├── digital_twin.py        ← Simulation scenarios
│       └── auditor.py             ← Bottleneck detection + intervention ranking
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```
