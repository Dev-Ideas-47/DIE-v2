"""
DIE v2.0 — Flask application entry point.
Exposes: GET /health, POST /analyze, POST /counterfactual, POST /simulate
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from flask import Flask, jsonify, request

from app.models.schemas import (
    DecisionUrgency,
    SimulationScenario,
    TaskState,
    UserRole,
)
from app.modules.auditor import DashboardAuditor
from app.modules.causal_engine import StructuralCausalEngine
from app.modules.cognitive_engine import CognitiveEngine
from app.modules.dashboard_analyzer import DashboardAnalyzer
from app.modules.digital_twin import DashboardDigitalTwin

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

_analyzer  = DashboardAnalyzer()
_cognitive = CognitiveEngine()
_causal    = StructuralCausalEngine()
_auditor   = DashboardAuditor()
_twin      = DashboardDigitalTwin()


def _parse_role(raw: str) -> UserRole:
    try:
        return UserRole(raw.strip().lower())
    except ValueError:
        return UserRole.analyst


def _parse_urgency(raw: str) -> DecisionUrgency:
    try:
        return DecisionUrgency(raw.strip().lower())
    except ValueError:
        return DecisionUrgency.medium


def _model_to_dict(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, list):
        return [_model_to_dict(i) for i in obj]
    return obj


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "engine": "DIE v2.0"})


@app.route("/analyze", methods=["POST"])
def analyze():
    t0 = time.perf_counter()
    if "file" not in request.files:
        return jsonify({"error": "Missing 'file' field"}), 400

    file_bytes = request.files["file"].read()
    role       = _parse_role(request.form.get("role", "analyst"))
    urgency    = _parse_urgency(request.form.get("urgency", "medium"))
    simulate   = request.form.get("simulate", "true").lower() == "true"
    session_id = request.form.get("session_id") or str(uuid.uuid4())

    try:
        sd     = _analyzer.analyze(file_bytes, dashboard_id=session_id)
        st     = TaskState.from_urgency(urgency)
        latent = _cognitive.infer_state(sd, st, role, session_id=session_id)
        audit  = _auditor.audit(sd, latent, st, role)

        sims = []
        if simulate:
            sims = _twin.run_standard_simulations(sd, latent, st, role, urgency)

        processing_ms = (time.perf_counter() - t0) * 1000
        return jsonify({
            "session_id":        session_id,
            "processing_ms":     round(processing_ms, 1),
            "dashboard_state":   _model_to_dict(sd),
            "latent_user_state": _model_to_dict(latent),
            "task_state":        _model_to_dict(st),
            "audit":             _model_to_dict(audit),
            "digital_twin_sims": [_model_to_dict(s) for s in sims],
            "warnings":          audit.warnings,
        })
    except Exception as exc:
        logger.exception("Error in /analyze")
        return jsonify({"error": str(exc)}), 500


@app.route("/counterfactual", methods=["POST"])
def counterfactual():
    if "file" not in request.files:
        return jsonify({"error": "Missing 'file' field"}), 400

    file_bytes    = request.files["file"].read()
    role          = _parse_role(request.form.get("role", "analyst"))
    urgency       = _parse_urgency(request.form.get("urgency", "medium"))
    intervention  = request.form.get("intervention", "custom")
    feature_key   = request.form.get("feature_key", "information_density")
    feature_value = float(request.form.get("feature_value", "0.35"))
    n_sessions    = int(request.form.get("n_sessions", "100"))

    try:
        sd     = _analyzer.analyze(file_bytes)
        st     = TaskState.from_urgency(urgency)
        latent = _cognitive.infer_state(sd, st, role)
        result = _causal.counterfactual(
            intervention_name=intervention,
            feature_overrides={feature_key: feature_value},
            sd=sd,
            latent=latent,
            st=st,
            n_sessions=n_sessions,
        )
        return jsonify(_model_to_dict(result))
    except Exception as exc:
        logger.exception("Error in /counterfactual")
        return jsonify({"error": str(exc)}), 500


@app.route("/simulate", methods=["POST"])
def simulate():
    if "file" not in request.files:
        return jsonify({"error": "Missing 'file' field"}), 400

    file_bytes = request.files["file"].read()
    role       = _parse_role(request.form.get("role", "analyst"))
    urgency    = _parse_urgency(request.form.get("urgency", "medium"))

    scenario_raw = request.form.get("scenario")
    if scenario_raw:
        try:
            scenario = SimulationScenario(**json.loads(scenario_raw))
        except Exception:
            return jsonify({"error": "Invalid 'scenario' JSON"}), 400
    else:
        scenario = SimulationScenario(
            scenario_name="custom",
            user_role=role,
            urgency=urgency,
            modifications={},
        )

    try:
        sd     = _analyzer.analyze(file_bytes)
        st     = TaskState.from_urgency(urgency)
        latent = _cognitive.infer_state(sd, st, role)
        result = _twin.run_custom_scenario(scenario, sd, latent, st)
        return jsonify(_model_to_dict(result))
    except Exception as exc:
        logger.exception("Error in /simulate")
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
