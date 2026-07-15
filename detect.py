"""
detect.py — Inference & Missing-Tooth Detection Engine
AI Dental Implant Planning System - Phase 1

Provides the `DentalDetector` class that:
  1. Loads a trained YOLOv11 model.
  2. Runs inference on an input image.
  3. Maps YOLO class IDs → FDI tooth numbers.
  4. Identifies missing teeth vs. expected permanent dentition.
  5. Estimates bounding boxes for missing teeth using neighbour heuristics.
  6. Returns a structured `DetectionResult` for downstream use.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from utils import (
    ALL_PERMANENT_TEETH,
    annotate_image,
    estimate_missing_position,
)


# ─────────────────────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DetectionResult:
    """
    Structured container for a single inference pass.

    Fields
    ------
    detected_teeth    : FDI IDs of teeth that were detected.
    missing_teeth     : FDI IDs of expected teeth not detected.
    detected_boxes    : {tooth_id: (x1, y1, x2, y2)} pixel coords.
    confidence_scores : {tooth_id: confidence_float}.
    missing_positions : {tooth_id: (x1, y1, x2, y2)} estimated boxes.
    annotated_image   : BGR NumPy array with overlaid annotations.
    detection_time    : Wall-clock seconds for the inference call.
    image_shape       : (height, width, channels) of the source image.
    """

    detected_teeth:     List[int]                              = field(default_factory=list)
    missing_teeth:      List[int]                              = field(default_factory=list)
    detected_boxes:     Dict[int, Tuple[int, int, int, int]]   = field(default_factory=dict)
    confidence_scores:  Dict[int, float]                       = field(default_factory=dict)
    missing_positions:  Dict[int, Tuple[int, int, int, int]]   = field(default_factory=dict)
    annotated_image:    Optional[np.ndarray]                   = None
    detection_time:     float                                  = 0.0
    image_shape:        Tuple[int, ...]                        = ()


# ─────────────────────────────────────────────────────────────────────────────
# Main Detector Class
# ─────────────────────────────────────────────────────────────────────────────

class DentalDetector:
    """
    High-level interface for YOLOv11-based dental tooth detection.

    Parameters
    ----------
    model_path   : Path to the trained .pt weights file.
    conf_thresh  : Minimum confidence threshold (0.0 – 1.0).
    iou_thresh   : IoU threshold for NMS.
    device       : Inference device ('cpu', '0', etc.).
    """

    # Roboflow UFBA-425 class index → FDI tooth number mapping.
    # The dataset uses class names like "11", "12", … "48" in FDI order.
    # We build this dynamically from model.names at runtime.
    _CLASS_TO_FDI: Optional[Dict[int, int]] = None

    def __init__(
        self,
        model_path: str = "models/best.pt",
        conf_thresh: float = 0.25,
        iou_thresh:  float = 0.45,
        device:      str   = "cpu",
    ) -> None:
        self.model_path  = model_path
        self.conf_thresh = conf_thresh
        self.iou_thresh  = iou_thresh
        self.device      = device
        self.model: Optional[YOLO] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """Load the YOLO model weights into memory."""
        weights = Path(self.model_path)
        if not weights.exists():
            raise FileNotFoundError(
                f"Model weights not found: {self.model_path}\n"
                "Run 'python train.py' first to train the model."
            )
        self.model = YOLO(str(weights))
        self._build_class_map()

    def _build_class_map(self) -> None:
        """
        Build a mapping from YOLO class index → FDI tooth integer.

        The UFBA-425 Roboflow dataset typically names classes "11", "12", …
        "48". If any class name is a valid FDI tooth number (integer in
        ALL_PERMANENT_TEETH), it is added to the map. Otherwise, we fall back
        to treating the index as a positional offset into ALL_PERMANENT_TEETH.
        """
        if self.model is None:
            return

        names: Dict[int, str] = self.model.names  # {0: "11", 1: "12", …}
        class_map: Dict[int, int] = {}

        for idx, name in names.items():
            try:
                fdi_id = int(name)
                if fdi_id in ALL_PERMANENT_TEETH:
                    class_map[idx] = fdi_id
            except ValueError:
                pass  # Non-integer class name; handle below

        if not class_map:
            # Fallback: map positionally to ALL_PERMANENT_TEETH
            for idx in names:
                if idx < len(ALL_PERMANENT_TEETH):
                    class_map[idx] = ALL_PERMANENT_TEETH[idx]

        self._CLASS_TO_FDI = class_map

    # ------------------------------------------------------------------
    # Core Detection
    # ------------------------------------------------------------------

    def _class_id_to_fdi(self, class_idx: int) -> Optional[int]:
        """Convert a raw YOLO class index to an FDI tooth number."""
        if self._CLASS_TO_FDI is None:
            return None
        return self._CLASS_TO_FDI.get(class_idx)

    def detect(self, image: np.ndarray) -> DetectionResult:
        """
        Run inference on a BGR NumPy image and return a DetectionResult.

        Parameters
        ----------
        image : BGR NumPy array (as returned by cv2.imread or PIL→numpy).

        Returns
        -------
        DetectionResult with all fields populated.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        t0 = time.time()

        # -- Run YOLO inference --
        results = self.model.predict(
            source   = image,
            conf     = self.conf_thresh,
            iou      = self.iou_thresh,
            device   = self.device,
            verbose  = False,
        )

        detection_time = time.time() - t0

        detected_boxes:    Dict[int, Tuple[int, int, int, int]] = {}
        confidence_scores: Dict[int, float] = {}

        # -- Parse detections --
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_idx = int(box.cls[0].item())
                conf      = float(box.conf[0].item())
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

                fdi_id = self._class_id_to_fdi(class_idx)
                if fdi_id is None:
                    continue

                # Keep only the highest-confidence detection per tooth
                if fdi_id not in confidence_scores or conf > confidence_scores[fdi_id]:
                    detected_boxes[fdi_id]    = (x1, y1, x2, y2)
                    confidence_scores[fdi_id] = conf

        detected_teeth = sorted(detected_boxes.keys())

        # -- Identify missing teeth --
        missing_teeth = sorted(
            [t for t in ALL_PERMANENT_TEETH if t not in detected_boxes]
        )

        # -- Estimate bounding boxes for missing teeth --
        missing_positions: Dict[int, Tuple[int, int, int, int]] = {}
        for tooth_id in missing_teeth:
            estimated = estimate_missing_position(detected_boxes, tooth_id)
            if estimated is not None:
                missing_positions[tooth_id] = estimated

        # -- Annotate image --
        annotated = annotate_image(
            image,
            detected_boxes,
            confidence_scores,
            missing_positions,
        )

        return DetectionResult(
            detected_teeth    = detected_teeth,
            missing_teeth     = missing_teeth,
            detected_boxes    = detected_boxes,
            confidence_scores = confidence_scores,
            missing_positions = missing_positions,
            annotated_image   = annotated,
            detection_time    = detection_time,
            image_shape       = image.shape,
        )

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def detect_from_path(self, image_path: str) -> DetectionResult:
        """Load an image from disk and run detection."""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        return self.detect(img)

    def detect_from_bytes(self, raw_bytes: bytes) -> DetectionResult:
        """Decode image bytes (e.g. from Streamlit file_uploader) and detect."""
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image bytes.")
        return self.detect(img)

    @property
    def is_loaded(self) -> bool:
        """Return True if the model has been loaded successfully."""
        return self.model is not None


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point (quick test)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    image_path = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"

    detector = DentalDetector(model_path="models/best.pt", conf_thresh=0.25)
    detector.load_model()

    result = detector.detect_from_path(image_path)

    print(f"\nDetected Teeth  : {result.detected_teeth}")
    print(f"Missing Teeth   : {result.missing_teeth}")
    print(f"Detection Time  : {result.detection_time:.3f}s")

    # Save annotated image
    if result.annotated_image is not None:
        out_path = "outputs/annotated_output.jpg"
        import os; os.makedirs("outputs", exist_ok=True)
        cv2.imwrite(out_path, result.annotated_image)
        print(f"Annotated image → {out_path}")