"""
Module 1 — Dashboard Analyzer
Implements:
  - Widget detection (heuristic CV fallback when YOLO weights unavailable)
  - Saliency estimation
  - Information density
  - Signal-to-noise ratio
  - Dashboard state vector S_d ∈ ℝ^32
"""
from __future__ import annotations

import hashlib
import io
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from app.models.schemas import (
    DashboardClass,
    DashboardState,
    WidgetInfo,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Colour utilities
# ---------------------------------------------------------------------------

def _rgb_entropy(img_rgb: np.ndarray) -> float:
    """Shannon entropy over a 32-bin histogram of each RGB channel."""
    ent = 0.0
    for ch in range(3):
        hist, _ = np.histogram(img_rgb[:, :, ch], bins=32, range=(0, 256))
        hist = hist / (hist.sum() + 1e-9)
        ent -= float(np.sum(hist * np.log2(hist + 1e-12)))
    return min(ent / (3 * 5), 1.0)   # 5 bits ≈ max entropy per channel


def _layout_symmetry(gray: np.ndarray) -> float:
    """Horizontal + vertical mirror correlation → [0,1]."""
    h, w = gray.shape
    left   = gray[:, :w // 2].astype(float)
    right  = np.fliplr(gray[:, w // 2: w // 2 * 2]).astype(float)
    corr_h = float(np.corrcoef(left.ravel(), right.ravel())[0, 1])

    top    = gray[:h // 2, :].astype(float)
    bottom = np.flipud(gray[h // 2: h // 2 * 2, :]).astype(float)
    corr_v = float(np.corrcoef(top.ravel(), bottom.ravel())[0, 1])

    return max(0.0, (corr_h + corr_v) / 2)


# ---------------------------------------------------------------------------
# Widget detection (heuristic — no YOLO weights needed for MVP)
# ---------------------------------------------------------------------------

@dataclass
class _BBox:
    x: float; y: float; w: float; h: float
    label: str; confidence: float


def _detect_widgets_heuristic(gray: np.ndarray, img_h: int, img_w: int) -> list[_BBox]:
    """
    Lightweight widget detector using contour analysis and edge density.
    In production this is replaced by YOLOv11 fine-tuned on dashboard screenshots.
    Returns bounding boxes normalised to [0,1].
    """
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 30, 120)

    # Dilate to merge adjacent text/chart pixels into widget blobs
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dilated = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[_BBox] = []
    min_area = (img_h * img_w) * 0.005    # at least 0.5% of canvas

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h < min_area:
            continue

        # Classify widget type by aspect ratio + local edge density
        ar = w / (h + 1e-9)
        roi = gray[y:y+h, x:x+w]
        edge_density = float(cv2.Canny(roi, 30, 120).mean()) / 255

        if ar > 4:
            label = "kpi"
        elif ar < 0.5:
            label = "text"
        elif edge_density > 0.08:
            label = "chart"
        elif edge_density > 0.04:
            label = "table"
        else:
            label = "map"

        boxes.append(_BBox(
            x=x / img_w, y=y / img_h,
            w=w / img_w, h=h / img_h,
            label=label,
            confidence=0.6 + edge_density,
        ))

    return boxes[:60]   # cap at 60 widgets


# ---------------------------------------------------------------------------
# Saliency estimation
# ---------------------------------------------------------------------------

def _compute_saliency(gray: np.ndarray) -> np.ndarray:
    """
    Spectral Residual saliency approximation (Hou & Zhang 2007).
    In production: DeepGaze III inference.
    Returns salience map normalised to [0,1], same shape as gray.
    """
    # Log spectrum → spectral residual → salience
    ft = np.fft.fft2(gray.astype(float))
    log_amp  = np.log(np.abs(ft) + 1e-6)
    phase    = np.angle(ft)

    # Smooth log amplitude → residual
    kernel   = np.ones((3, 3)) / 9
    smooth   = cv2.filter2D(log_amp, -1, kernel)
    residual = log_amp - smooth

    # Reconstruct saliency map
    sr_ft   = np.exp(residual + 1j * phase)
    sr_map  = np.abs(np.fft.ifft2(sr_ft)) ** 2
    sr_map  = cv2.GaussianBlur(sr_map.astype(np.float32), (5, 5), 0)

    # Normalise
    lo, hi  = sr_map.min(), sr_map.max()
    if hi > lo:
        sr_map = (sr_map - lo) / (hi - lo)
    return sr_map


# ---------------------------------------------------------------------------
# Text / chart density
# ---------------------------------------------------------------------------

def _text_density(gray: np.ndarray) -> float:
    """Fraction of pixels classified as small-structure text-like edges."""
    edges = cv2.Canny(gray, 80, 200)
    return float(edges.mean()) / 255


def _chart_density(gray: np.ndarray, widgets: list[_BBox]) -> float:
    chart_area = sum(b.w * b.h for b in widgets if b.label in ("chart", "table"))
    return min(chart_area / 0.8, 1.0)


# ---------------------------------------------------------------------------
# Main DashboardAnalyzer class
# ---------------------------------------------------------------------------

class DashboardAnalyzer:
    """
    Converts a raw dashboard image into a DashboardState (S_d ∈ ℝ^32).
    """

    _taxonomy_priors: dict[DashboardClass, dict] = {
        DashboardClass.operational:  {"id": 0.75, "snr": 0.55, "ai": 0.30},
        DashboardClass.analytical:   {"id": 0.65, "snr": 0.50, "ai": 0.25},
        DashboardClass.executive:    {"id": 0.40, "snr": 0.70, "ai": 0.20},
        DashboardClass.monitoring:   {"id": 0.80, "snr": 0.45, "ai": 0.60},
    }

    def analyze(
        self,
        image_bytes: bytes,
        dashboard_id: Optional[str] = None,
    ) -> DashboardState:
        """Full analysis pipeline. Returns DashboardState."""
        if dashboard_id is None:
            dashboard_id = hashlib.md5(image_bytes).hexdigest()[:12]

        # --- decode image ---------------------------------------------------
        arr   = np.frombuffer(image_bytes, dtype=np.uint8)
        img   = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            # Try PIL fallback
            pil  = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img  = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        img_h, img_w = img.shape[:2]
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rgb   = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # --- widget detection -----------------------------------------------
        raw_boxes = _detect_widgets_heuristic(gray, img_h, img_w)

        # --- saliency -------------------------------------------------------
        sal_map   = _compute_saliency(gray)

        # --- per-widget enrichment ------------------------------------------
        widgets: list[WidgetInfo] = []
        for i, b in enumerate(raw_boxes):
            px0 = int(b.x * img_w); py0 = int(b.y * img_h)
            pw  = int(b.w * img_w); ph  = int(b.h * img_h)
            roi_sal = sal_map[py0:py0+ph, px0:px0+pw]
            sal_val = float(roi_sal.mean()) if roi_sal.size > 0 else 0.0

            roi_gray = gray[py0:py0+ph, px0:px0+pw]
            edges    = cv2.Canny(roi_gray, 30, 120) if roi_gray.size > 0 else np.zeros((1,1))
            id_val   = float(edges.mean()) / 255

            widgets.append(WidgetInfo(
                widget_id=f"w{i:03d}",
                widget_type=b.label,
                x=b.x, y=b.y, w=b.w, h=b.h,
                information_density=min(id_val * 5, 1.0),
                salience=sal_val,
                is_critical=(sal_val > 0.7),
            ))

        # --- aggregate metrics ----------------------------------------------
        n_widgets    = len(widgets)
        id_score     = float(np.mean([w.information_density for w in widgets])) if widgets else 0.5
        sal_peak     = float(sal_map.max())
        col_ent      = _rgb_entropy(rgb)
        sym          = _layout_symmetry(gray)
        text_dens    = _text_density(gray)
        chart_dens   = _chart_density(gray, raw_boxes)

        # signal-to-noise: ratio of salient area to total edges
        salient_frac = float((sal_map > 0.5).mean())
        edge_frac    = float((cv2.Canny(gray, 30, 120) > 0).mean())
        snr          = salient_frac / (edge_frac + 1e-6)
        snr          = min(snr * 2, 1.0)

        # visual complexity ≈ edge fraction
        visual_cmplx = min(edge_frac * 10, 1.0)

        # widget-count-derived metrics
        n_alerts = sum(1 for w in widgets if w.widget_type == "kpi" and w.is_critical)
        n_charts = sum(1 for w in widgets if w.widget_type in ("chart", "table"))
        n_ai     = sum(1 for w in widgets if w.widget_type == "text" and w.salience > 0.6)

        # grouping quality heuristic: fraction of widgets that are spatially close to another
        grouping = self._compute_grouping_quality(raw_boxes) if len(raw_boxes) > 1 else 0.5

        # hierarchy depth: proxy via scroll area estimation
        scroll_est = min(max(n_widgets / 20, 0.0), 1.0)

        # classify dashboard
        dash_class, class_conf = self._classify_dashboard(
            id_score, snr, n_alerts, n_ai, n_widgets
        )

        return DashboardState(
            dashboard_id=dashboard_id,
            dashboard_class=dash_class,
            class_confidence=class_conf,
            # Visual (8)
            information_density=round(id_score, 3),
            signal_to_noise=round(snr, 3),
            visual_complexity=round(visual_cmplx, 3),
            colour_entropy=round(col_ent, 3),
            layout_symmetry=round(sym, 3),
            chart_density=round(chart_dens, 3),
            text_density=round(text_dens, 3),
            salience_peak=round(sal_peak, 3),
            # Interaction (8)
            widget_count=n_widgets,
            drill_depth=max(1, n_widgets // 10),
            filter_count=max(0, n_widgets // 8),
            navigation_steps=max(1, n_widgets // 12),
            click_target_area=round(1 - visual_cmplx * 0.5, 3),
            scroll_required=round(scroll_est, 3),
            grouping_quality=round(grouping, 3),
            hierarchy_depth=max(1, n_widgets // 15),
            # AI/alert (8)
            ai_recommendation_count=n_ai,
            alert_count=n_alerts,
            explanation_present=n_ai > 0,
            ai_complexity=round(min(n_ai / 5, 1.0), 3),
            alert_calibration=round(max(0.3, 1 - n_alerts / 20), 3),
            ai_prominence=round(min(n_ai / 3, 1.0) * sal_peak, 3),
            alert_density=round(min(n_alerts / 15, 1.0), 3),
            ai_trust_signals=round(float(n_ai > 0) * 0.7, 3),
            # Context-fit (8)
            schema_alignment=round(grouping * snr, 3),
            task_relevance=round(snr * 0.8, 3),
            role_appropriateness=round((1 - visual_cmplx) * 0.7, 3),
            urgency_signalling=round(min(n_alerts / 5, 1.0), 3),
            decision_support=round(snr * (1 - id_score * 0.5), 3),
            cognitive_flow=round((1 - id_score) * grouping, 3),
            progressive_disclosure=round(1 - scroll_est, 3),
            personalization=0.3,   # unknown at analysis time; updated by session
            widgets=widgets[:20],  # return top 20 for response payload
        )

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _compute_grouping_quality(boxes: list[_BBox]) -> float:
        if len(boxes) < 2:
            return 0.5
        centers = np.array([[b.x + b.w / 2, b.y + b.h / 2] for b in boxes])
        dists   = []
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                dists.append(np.linalg.norm(centers[i] - centers[j]))
        mean_d = float(np.mean(dists)) if dists else 0.5
        # Tight grouping (small mean distance relative to canvas) → high quality
        return max(0.0, 1.0 - mean_d)

    @staticmethod
    def _classify_dashboard(
        id_score: float,
        snr: float,
        n_alerts: int,
        n_ai: int,
        n_widgets: int,
    ) -> tuple[DashboardClass, float]:
        """
        Heuristic taxonomy classifier.
        Production: embedding similarity to class centroids (Sprint 2).
        """
        scores = {
            DashboardClass.operational:  0.3 * (n_alerts / max(n_widgets, 1)) + 0.3 * id_score + 0.4 * (1 - snr),
            DashboardClass.analytical:   0.4 * snr + 0.3 * (1 - id_score) + 0.3 * (n_widgets / 30 if n_widgets < 30 else 1.0),
            DashboardClass.executive:    0.5 * (1 - id_score) + 0.3 * snr + 0.2 * (1 - n_widgets / 30 if n_widgets < 30 else 0),
            DashboardClass.monitoring:   0.5 * (n_alerts / max(n_widgets, 1)) + 0.3 * (1 - snr) + 0.2 * (n_ai / max(n_widgets, 1)),
        }
        best  = max(scores, key=scores.get)
        total = sum(scores.values()) + 1e-9
        conf  = float(scores[best] / total)
        return best, round(conf, 3)
