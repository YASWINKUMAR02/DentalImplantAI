"""
train.py — YOLOv11 Training Script
AI Dental Implant Planning System - Phase 1

Usage:
    python train.py [--epochs 100] [--imgsz 640] [--batch 8] [--device 0]

Trains a YOLOv11n model on the UFBA-425 Dental dataset described in
dataset/data.yaml and saves the best weights to models/best.pt.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────────────────────
# Configuration Defaults
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_DATA_YAML   = "dataset/data.yaml"
DEFAULT_MODEL_NAME  = "yolo11n.pt"   # YOLOv11 nano – lightest, fastest
DEFAULT_EPOCHS      = 100
DEFAULT_IMG_SIZE    = 640
DEFAULT_BATCH       = 8
DEFAULT_WORKERS     = 2
DEFAULT_DEVICE      = "0"            # "0" for GPU 0, "cpu" for CPU
DEFAULT_PROJECT     = "outputs/runs"
DEFAULT_RUN_NAME    = "dental_v1"
BEST_WEIGHTS_DEST   = "models/best.pt"


# ─────────────────────────────────────────────────────────────────────────────
# Argument Parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training configuration."""
    parser = argparse.ArgumentParser(
        description="Train YOLOv11 on the UFBA-425 Dental Dataset"
    )
    parser.add_argument("--data",    default=DEFAULT_DATA_YAML,  help="Path to data.yaml")
    parser.add_argument("--model",   default=DEFAULT_MODEL_NAME, help="YOLOv11 weight file (e.g. yolo11n.pt)")
    parser.add_argument("--epochs",  default=DEFAULT_EPOCHS,     type=int,   help="Number of training epochs")
    parser.add_argument("--imgsz",   default=DEFAULT_IMG_SIZE,   type=int,   help="Input image size")
    parser.add_argument("--batch",   default=DEFAULT_BATCH,      type=int,   help="Batch size")
    parser.add_argument("--workers", default=DEFAULT_WORKERS,    type=int,   help="DataLoader workers")
    parser.add_argument("--device",  default=DEFAULT_DEVICE,              help="'0' (GPU), 'cpu', or '0,1' (multi-GPU)")
    parser.add_argument("--project", default=DEFAULT_PROJECT,             help="Output project directory")
    parser.add_argument("--name",    default=DEFAULT_RUN_NAME,            help="Run name inside project dir")
    parser.add_argument("--resume",  action="store_true",                 help="Resume training from last.pt")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Trainer Class
# ─────────────────────────────────────────────────────────────────────────────

class DentalModelTrainer:
    """
    Wraps Ultralytics YOLO training for the dental implant project.

    Attributes
    ----------
    args : argparse.Namespace
        Parsed training configuration.
    model : YOLO
        The loaded YOLO model instance.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self._validate_inputs()
        self.model = self._load_model()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_inputs(self) -> None:
        """Ensure required paths exist before starting training."""
        data_path = Path(self.args.data)
        if not data_path.exists():
            sys.exit(
                f"[ERROR] data.yaml not found at '{data_path}'.\n"
                "Please download the UFBA-425 dataset from Roboflow and place it "
                "under the 'dataset/' directory."
            )

        # Create output directories
        os.makedirs(self.args.project, exist_ok=True)
        os.makedirs("models", exist_ok=True)

    def _load_model(self) -> YOLO:
        """Load the YOLOv11 model (pretrained or resume from last.pt)."""
        if self.args.resume:
            resume_path = Path(self.args.project) / self.args.name / "weights" / "last.pt"
            if resume_path.exists():
                print(f"[INFO] Resuming training from {resume_path}")
                return YOLO(str(resume_path))
            else:
                print(f"[WARNING] Resume checkpoint not found at {resume_path}. Starting fresh.")

        print(f"[INFO] Loading base model: {self.args.model}")
        return YOLO(self.args.model)

    def _copy_best_weights(self, run_dir: Path) -> None:
        """Copy the best model weights to models/best.pt."""
        best_src = run_dir / "weights" / "best.pt"
        if best_src.exists():
            shutil.copy2(str(best_src), BEST_WEIGHTS_DEST)
            print(f"[INFO] Best weights copied → {BEST_WEIGHTS_DEST}")
        else:
            print(f"[WARNING] best.pt not found at {best_src}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Execute the full training pipeline."""
        print("\n" + "=" * 60)
        print("  AI Dental Implant Planning System — Phase 1 Training")
        print("=" * 60)
        print(f"  Dataset   : {self.args.data}")
        print(f"  Model     : {self.args.model}")
        print(f"  Epochs    : {self.args.epochs}")
        print(f"  Image size: {self.args.imgsz}")
        print(f"  Batch     : {self.args.batch}")
        print(f"  Device    : {self.args.device}")
        print("=" * 60 + "\n")

        start = time.time()

        try:
            results = self.model.train(
                data      = self.args.data,
                epochs    = self.args.epochs,
                imgsz     = self.args.imgsz,
                batch     = self.args.batch,
                workers   = self.args.workers,
                device    = self.args.device,
                project   = self.args.project,
                name      = self.args.name,
                exist_ok  = True,       # Allow overwriting run dir
                resume    = self.args.resume,
                patience  = 20,         # Early stopping patience
                save      = True,
                plots     = True,
                # Augmentations for medical imaging
                flipud    = 0.0,        # No vertical flip for X-rays
                fliplr    = 0.5,
                mosaic    = 0.5,
                degrees   = 5.0,        # Slight rotation tolerance
                translate = 0.1,
                scale     = 0.3,
                hsv_h     = 0.0,        # X-rays are grayscale — no hue shift
                hsv_s     = 0.0,
                hsv_v     = 0.3,        # Slight brightness augmentation
            )

            elapsed = time.time() - start
            print(f"\n[INFO] Training completed in {elapsed/60:.1f} minutes.")

            # Copy best weights to a known location
            run_dir = Path(self.args.project) / self.args.name
            self._copy_best_weights(run_dir)

        except Exception as exc:
            sys.exit(f"[ERROR] Training failed: {exc}")

    def validate(self) -> None:
        """Run validation on the validation split after training."""
        weights_path = Path(BEST_WEIGHTS_DEST)
        if not weights_path.exists():
            print("[WARNING] No best.pt found; skipping validation.")
            return

        print("\n[INFO] Running validation on best.pt …")
        val_model = YOLO(str(weights_path))
        metrics = val_model.val(data=self.args.data, imgsz=self.args.imgsz)

        print("\n[VALIDATION RESULTS]")
        print(f"  mAP50   : {metrics.box.map50:.4f}")
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall   : {metrics.box.mr:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    trainer = DentalModelTrainer(args)
    trainer.train()
    trainer.validate()