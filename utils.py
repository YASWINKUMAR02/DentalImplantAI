"""
utils.py — Utility Functions & Constants
AI Dental Implant Planning System - Phase 1

Contains:
  - FDI tooth numbering constants
  - Missing-tooth position estimation
  - Drawing / annotation helpers
  - Report generation helpers
"""

from __future__ import annotations

import datetime
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# FDI Numbering System Constants
# ─────────────────────────────────────────────────────────────────────────────

# Complete permanent dentition (32 teeth) in FDI notation
ALL_PERMANENT_TEETH: List[int] = (
    list(range(11, 19))  # Upper-right quadrant
    + list(range(21, 29))  # Upper-left quadrant
    + list(range(31, 39))  # Lower-left quadrant
    + list(range(41, 49))  # Lower-right quadrant
)

# Human-readable quadrant labels
QUADRANT_LABELS: Dict[int, str] = {
    1: "Upper Right",
    2: "Upper Left",
    3: "Lower Left",
    4: "Lower Right",
}

# Tooth type labels by position within quadrant (1–8)
TOOTH_TYPE_MAP: Dict[int, str] = {
    1: "Central Incisor",
    2: "Lateral Incisor",
    3: "Canine",
    4: "First Premolar",
    5: "Second Premolar",
    6: "First Molar",
    7: "Second Molar",
    8: "Third Molar (Wisdom)",
}

# Visual colour palette (BGR for OpenCV)
COLOR_DETECTED: Tuple[int, int, int] = (50, 205, 50)    # Green
COLOR_MISSING:  Tuple[int, int, int] = (0,  40,  255)   # Red
COLOR_TEXT_BG:  Tuple[int, int, int] = (0,   0,    0)   # Black
COLOR_TEXT_FG:  Tuple[int, int, int] = (255, 255, 255)  # White


# ─────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────────────────────

def get_quadrant(tooth_id: int) -> int:
    """Return the FDI quadrant number (1–4) for a given tooth ID."""
    return tooth_id // 10


def get_tooth_type(tooth_id: int) -> str:
    """Return the tooth-type name (e.g. 'First Molar') for an FDI tooth ID."""
    position = tooth_id % 10
    return TOOTH_TYPE_MAP.get(position, "Unknown")


def get_tooth_description(tooth_id: int) -> str:
    """Return a full description such as 'Upper Right First Molar'."""
    q = get_quadrant(tooth_id)
    quadrant_name = QUADRANT_LABELS.get(q, "Unknown Quadrant")
    tooth_type = get_tooth_type(tooth_id)
    return f"{quadrant_name} {tooth_type}"


def neighbors_in_quadrant(tooth_id: int) -> Tuple[Optional[int], Optional[int]]:
    """
    Return the (left_neighbor, right_neighbor) of a tooth within its quadrant.
    Neighbors are only returned if they are valid FDI teeth.
    """
    position = tooth_id % 10
    quadrant = tooth_id // 10

    left_pos  = position - 1
    right_pos = position + 1

    left_id  = quadrant * 10 + left_pos  if 1 <= left_pos  <= 8 else None
    right_id = quadrant * 10 + right_pos if 1 <= right_pos <= 8 else None

    return left_id, right_id


def estimate_missing_position(
    detected_boxes: Dict[int, Tuple[int, int, int, int]],
    missing_tooth_id: int,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Estimate the bounding box of a missing tooth using its neighbours.

    Strategy (in order of preference):
      1. Both left & right neighbours present → average their centres & sizes.
      2. Only one neighbour present → offset by that neighbour's width.
      3. No neighbours → return None.

    Parameters
    ----------
    detected_boxes : dict
        Mapping {tooth_id: (x1, y1, x2, y2)} for each detected tooth.
    missing_tooth_id : int
        FDI tooth ID of the missing tooth.

    Returns
    -------
    Tuple (x1, y1, x2, y2) or None
    """
    left_id, right_id = neighbors_in_quadrant(missing_tooth_id)

    has_left  = left_id  is not None and left_id  in detected_boxes
    has_right = right_id is not None and right_id in detected_boxes

    if has_left and has_right:
        lx1, ly1, lx2, ly2 = detected_boxes[left_id]
        rx1, ry1, rx2, ry2 = detected_boxes[right_id]

        # Centre of each neighbour
        lcx, lcy = (lx1 + lx2) // 2, (ly1 + ly2) // 2
        rcx, rcy = (rx1 + rx2) // 2, (ry1 + ry2) // 2

        # Average centre
        cx = (lcx + rcx) // 2
        cy = (lcy + rcy) // 2

        # Average half-dimensions
        hw = ((lx2 - lx1) + (rx2 - rx1)) // 4
        hh = ((ly2 - ly1) + (ry2 - ry1)) // 4

        return (cx - hw, cy - hh, cx + hw, cy + hh)

    elif has_left:
        lx1, ly1, lx2, ly2 = detected_boxes[left_id]
        w = lx2 - lx1
        h = ly2 - ly1
        # Place it directly to the right of the left neighbour
        return (lx2, ly1, lx2 + w, ly2)

    elif has_right:
        rx1, ry1, rx2, ry2 = detected_boxes[right_id]
        w = rx2 - rx1
        h = ry2 - ry1
        # Place it directly to the left of the right neighbour
        return (rx1 - w, ry1, rx1, ry2)

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Annotation / Drawing
# ─────────────────────────────────────────────────────────────────────────────

def draw_label(
    image: np.ndarray,
    text: str,
    x1: int,
    y1: int,
    color: Tuple[int, int, int],
    font_scale: float = 0.45,
    thickness: int = 1,
) -> None:
    """Draw a filled-background text label above a bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    label_y = max(y1 - 4, th + 4)

    # Background rectangle
    cv2.rectangle(
        image,
        (x1, label_y - th - baseline - 2),
        (x1 + tw + 4, label_y + baseline),
        color,
        cv2.FILLED,
    )
    # White text
    cv2.putText(
        image,
        text,
        (x1 + 2, label_y - baseline),
        font,
        font_scale,
        COLOR_TEXT_FG,
        thickness,
        cv2.LINE_AA,
    )


def annotate_image(
    image: np.ndarray,
    detected_boxes: Dict[int, Tuple[int, int, int, int]],
    confidence_scores: Dict[int, float],
    missing_positions: Dict[int, Tuple[int, int, int, int]],
    box_thickness: int = 2,
) -> np.ndarray:
    """
    Draw green boxes for detected teeth and red boxes for estimated missing
    tooth regions on a copy of the input image.

    Parameters
    ----------
    image            : Original BGR NumPy image.
    detected_boxes   : {tooth_id: (x1,y1,x2,y2)}
    confidence_scores: {tooth_id: confidence_float}
    missing_positions: {tooth_id: (x1,y1,x2,y2)} estimated bounding boxes
    box_thickness    : Line thickness for rectangles.

    Returns
    -------
    Annotated BGR image (copy).
    """
    annotated = image.copy()

    # --- Draw detected teeth (green) ---
    for tooth_id, (x1, y1, x2, y2) in detected_boxes.items():
        conf = confidence_scores.get(tooth_id, 0.0)
        label = f"T{tooth_id} {conf:.0%}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), COLOR_DETECTED, box_thickness)
        draw_label(annotated, label, x1, y1, COLOR_DETECTED)

    # --- Draw estimated missing tooth regions (red) ---
    for tooth_id, (x1, y1, x2, y2) in missing_positions.items():
        label = f"Missing {tooth_id}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), COLOR_MISSING, box_thickness)
        draw_label(annotated, label, x1, y1, COLOR_MISSING)

    return annotated


# ─────────────────────────────────────────────────────────────────────────────
# Report Generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_text_report(
    detected_teeth: List[int],
    missing_teeth: List[int],
    confidence_scores: Dict[int, float],
    detection_time: float,
    patient_id: str = "N/A",
) -> str:
    """
    Build a formatted plain-text clinical report string.

    Parameters
    ----------
    detected_teeth   : List of detected FDI tooth IDs.
    missing_teeth    : List of missing FDI tooth IDs.
    confidence_scores: {tooth_id: confidence}
    detection_time   : Inference time in seconds.
    patient_id       : Optional patient identifier.

    Returns
    -------
    Multi-line report string.
    """
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    separator = "─" * 52

    lines: List[str] = [
        separator,
        "  AI DENTAL IMPLANT PLANNING SYSTEM — Phase 1",
        "  Missing Tooth Detection Report",
        separator,
        f"  Date / Time   : {now}",
        f"  Patient ID    : {patient_id}",
        f"  Detection Time: {detection_time:.2f} s",
        separator,
        f"  Detected Teeth: {len(detected_teeth)} / {len(ALL_PERMANENT_TEETH)}",
        "",
    ]

    # Detected list by quadrant
    for quadrant in range(1, 5):
        q_teeth = sorted(
            [t for t in detected_teeth if t // 10 == quadrant]
        )
        if q_teeth:
            label = QUADRANT_LABELS.get(quadrant, f"Q{quadrant}")
            lines.append(f"  {label}: " + ", ".join(map(str, q_teeth)))

    lines.append("")
    lines.append(separator)
    lines.append(f"  Missing Teeth : {len(missing_teeth)}")
    lines.append("")

    if missing_teeth:
        for t in sorted(missing_teeth):
            desc = get_tooth_description(t)
            lines.append(f"    • Tooth {t:02d}  ({desc})")
    else:
        lines.append("    None detected — full dentition present.")

    lines.append("")
    lines.append(separator)
    lines.append("  Implant Candidates")
    lines.append("")

    if missing_teeth:
        for t in sorted(missing_teeth):
            desc = get_tooth_description(t)
            lines.append(f"    ★ Tooth {t:02d} Region — {desc}")
    else:
        lines.append("    None.")

    lines.append("")
    lines.append(separator)
    lines.append("  Confidence Scores")
    lines.append("")

    for tooth_id in sorted(detected_teeth):
        conf = confidence_scores.get(tooth_id, 0.0)
        bar = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
        lines.append(f"    T{tooth_id:02d}: [{bar}] {conf:.1%}")

    lines.append("")
    lines.append(separator)
    lines.append("  Generated by: AI Dental Implant Planning System v1.0")
    lines.append(separator)

    return "\n".join(lines)


def build_confidence_dataframe(
    detected_teeth: List[int],
    confidence_scores: Dict[int, float],
) -> pd.DataFrame:
    """Return a tidy DataFrame of tooth IDs, descriptions, and confidence."""
    rows = []
    for tooth_id in sorted(detected_teeth):
        rows.append(
            {
                "Tooth ID": tooth_id,
                "Description": get_tooth_description(tooth_id),
                "Confidence": confidence_scores.get(tooth_id, 0.0),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Confidence"] = df["Confidence"].map(lambda x: f"{x:.1%}")
    return df


def ensure_output_dir(path: str = "outputs") -> str:
    """Create the outputs directory if it does not exist and return its path."""
    os.makedirs(path, exist_ok=True)
    return path