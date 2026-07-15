"""
report.py — PDF Report Generator
AI Dental Implant Planning System - Phase 1

Generates a structured PDF clinical report using reportlab.
"""

from __future__ import annotations

import datetime
import io
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from utils import (
    ALL_PERMANENT_TEETH,
    QUADRANT_LABELS,
    get_tooth_description,
)


# ─────────────────────────────────────────────────────────────────────────────
# Colour Palette
# ─────────────────────────────────────────────────────────────────────────────

BRAND_BLUE   = colors.HexColor("#1A6BB5")
BRAND_LIGHT  = colors.HexColor("#E8F4FD")
BRAND_RED    = colors.HexColor("#D32F2F")
BRAND_GREEN  = colors.HexColor("#2E7D32")
BRAND_GREY   = colors.HexColor("#546E7A")
BRAND_WHITE  = colors.white
BRAND_BLACK  = colors.HexColor("#212121")


# ─────────────────────────────────────────────────────────────────────────────
# PDF Report Builder
# ─────────────────────────────────────────────────────────────────────────────

class PDFReportBuilder:
    """
    Builds a professional A4 PDF report for a dental detection result.

    Usage
    -----
    builder = PDFReportBuilder(...)
    pdf_bytes = builder.build()
    """

    def __init__(
        self,
        detected_teeth:    List[int],
        missing_teeth:     List[int],
        confidence_scores: Dict[int, float],
        detection_time:    float,
        annotated_image:   Optional[np.ndarray] = None,
        original_image:    Optional[np.ndarray] = None,
        patient_id:        str = "N/A",
        notes:             str = "",
    ) -> None:
        self.detected_teeth    = detected_teeth
        self.missing_teeth     = missing_teeth
        self.confidence_scores = confidence_scores
        self.detection_time    = detection_time
        self.annotated_image   = annotated_image
        self.original_image    = original_image
        self.patient_id        = patient_id
        self.notes             = notes

        self.styles = getSampleStyleSheet()
        self._setup_styles()

    # ------------------------------------------------------------------
    # Style Setup
    # ------------------------------------------------------------------

    def _setup_styles(self) -> None:
        self.title_style = ParagraphStyle(
            "DentalTitle",
            parent    = self.styles["Title"],
            fontSize  = 20,
            textColor = BRAND_WHITE,
            alignment = TA_CENTER,
            spaceAfter= 2,
            fontName  = "Helvetica-Bold",
        )
        self.subtitle_style = ParagraphStyle(
            "DentalSubtitle",
            parent    = self.styles["Normal"],
            fontSize  = 10,
            textColor = BRAND_WHITE,
            alignment = TA_CENTER,
            fontName  = "Helvetica",
        )
        self.section_style = ParagraphStyle(
            "DentalSection",
            parent    = self.styles["Heading2"],
            fontSize  = 12,
            textColor = BRAND_BLUE,
            spaceAfter= 4,
            fontName  = "Helvetica-Bold",
        )
        self.body_style = ParagraphStyle(
            "DentalBody",
            parent    = self.styles["Normal"],
            fontSize  = 9,
            textColor = BRAND_BLACK,
            fontName  = "Helvetica",
            leading   = 14,
        )
        self.missing_style = ParagraphStyle(
            "DentalMissing",
            parent    = self.body_style,
            textColor = BRAND_RED,
            fontName  = "Helvetica-Bold",
        )

    # ------------------------------------------------------------------
    # Building Blocks
    # ------------------------------------------------------------------

    def _header_table(self) -> Table:
        """Build the blue header banner with title and metadata."""
        now = datetime.datetime.now().strftime("%B %d, %Y  %H:%M")
        title_para    = Paragraph("AI Dental Implant Planning System", self.title_style)
        subtitle_para = Paragraph("Phase 1 — Missing Tooth Detection Report", self.subtitle_style)

        meta_style = ParagraphStyle(
            "Meta",
            parent    = self.body_style,
            fontSize  = 8,
            textColor = BRAND_WHITE,
            fontName  = "Helvetica",
        )
        meta = Paragraph(
            f"Patient ID: {self.patient_id}  |  Date: {now}  |  "
            f"Detection Time: {self.detection_time:.2f}s",
            meta_style,
        )

        header = Table(
            [[title_para], [subtitle_para], [meta]],
            colWidths=[A4[0] - 4 * cm],
        )
        header.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BRAND_BLUE),
            ("ALIGN",      (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING",  (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [BRAND_BLUE]),
        ]))
        return header

    def _summary_table(self) -> Table:
        """Key statistics summary table."""
        data = [
            ["Metric", "Value"],
            ["Total Detected Teeth",   str(len(self.detected_teeth))],
            ["Total Expected Teeth",   str(len(ALL_PERMANENT_TEETH))],
            ["Missing Teeth",          str(len(self.missing_teeth))],
            ["Implant Candidates",     str(len(self.missing_teeth))],
            ["Detection Time",         f"{self.detection_time:.3f} s"],
        ]
        t = Table(data, colWidths=[9 * cm, 7 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0), BRAND_BLUE),
            ("TEXTCOLOR",   (0, 0), (-1, 0), BRAND_WHITE),
            ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [BRAND_LIGHT, BRAND_WHITE]),
            ("GRID",        (0, 0), (-1, -1), 0.5, BRAND_GREY),
            ("ALIGN",       (1, 0), (1, -1), "CENTER"),
            ("TOPPADDING",  (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ]))
        return t

    def _detected_teeth_table(self) -> Table:
        """One row per detected tooth with confidence."""
        data = [["Tooth ID", "Description", "Quadrant", "Confidence", "Status"]]
        for tooth_id in sorted(self.detected_teeth):
            conf = self.confidence_scores.get(tooth_id, 0.0)
            quad = QUADRANT_LABELS.get(tooth_id // 10, "-")
            desc = get_tooth_description(tooth_id)
            data.append([
                str(tooth_id),
                desc,
                quad,
                f"{conf:.1%}",
                "✔ Detected",
            ])

        t = Table(data, colWidths=[2 * cm, 6.5 * cm, 3.5 * cm, 2.5 * cm, 2.5 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0), BRAND_BLUE),
            ("TEXTCOLOR",   (0, 0), (-1, 0), BRAND_WHITE),
            ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [BRAND_LIGHT, BRAND_WHITE]),
            ("GRID",        (0, 0), (-1, -1), 0.4, BRAND_GREY),
            ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING",  (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ]))
        return t

    def _missing_teeth_table(self) -> Table:
        """Table listing missing teeth and implant recommendations."""
        data = [["Tooth ID", "Description", "Quadrant", "Implant Candidate"]]
        for tooth_id in sorted(self.missing_teeth):
            quad = QUADRANT_LABELS.get(tooth_id // 10, "-")
            desc = get_tooth_description(tooth_id)
            data.append([
                str(tooth_id),
                desc,
                quad,
                "★ Recommended",
            ])

        t = Table(data, colWidths=[2 * cm, 6.5 * cm, 3.5 * cm, 5 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), BRAND_RED),
            ("TEXTCOLOR",     (0, 0), (-1, 0), BRAND_WHITE),
            ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.HexColor("#FFEBEE"), BRAND_WHITE]),
            ("GRID",          (0, 0), (-1, -1), 0.4, BRAND_GREY),
            ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING",    (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return t

    def _image_to_reportlab(
        self, img_array: np.ndarray, max_width_cm: float = 17.0
    ) -> Optional[Image]:
        """Convert a BGR NumPy image to a ReportLab Image flowable."""
        try:
            rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
            from PIL import Image as PILImage
            pil_img = PILImage.fromarray(rgb)

            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=85)
            buf.seek(0)

            max_w = max_width_cm * cm
            orig_w, orig_h = pil_img.size
            aspect = orig_h / orig_w
            img_w = min(max_w, orig_w)
            img_h = img_w * aspect

            return Image(buf, width=img_w, height=img_h)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Public Build Method
    # ------------------------------------------------------------------

    def build(self) -> bytes:
        """Render the full PDF and return it as bytes."""
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize    = A4,
            rightMargin = 2 * cm,
            leftMargin  = 2 * cm,
            topMargin   = 1.5 * cm,
            bottomMargin= 1.5 * cm,
        )

        story = []
        hr = HRFlowable(width="100%", thickness=1, color=BRAND_BLUE, spaceAfter=6)

        # ── Header ──────────────────────────────────────────────
        story.append(self._header_table())
        story.append(Spacer(1, 0.4 * cm))

        # ── Summary ─────────────────────────────────────────────
        story.append(Paragraph("Detection Summary", self.section_style))
        story.append(hr)
        story.append(self._summary_table())
        story.append(Spacer(1, 0.5 * cm))

        # ── Annotated Image ──────────────────────────────────────
        if self.annotated_image is not None:
            story.append(Paragraph("Annotated X-Ray", self.section_style))
            story.append(hr)
            img_flowable = self._image_to_reportlab(self.annotated_image)
            if img_flowable:
                story.append(img_flowable)
            story.append(Spacer(1, 0.3 * cm))

        # ── Detected Teeth ────────────────────────────────────────
        story.append(Paragraph(
            f"Detected Teeth ({len(self.detected_teeth)})",
            self.section_style,
        ))
        story.append(hr)
        if self.detected_teeth:
            story.append(self._detected_teeth_table())
        else:
            story.append(Paragraph("No teeth detected.", self.body_style))
        story.append(Spacer(1, 0.5 * cm))

        # ── Missing Teeth ─────────────────────────────────────────
        story.append(Paragraph(
            f"Missing Teeth & Implant Candidates ({len(self.missing_teeth)})",
            self.section_style,
        ))
        story.append(hr)
        if self.missing_teeth:
            story.append(self._missing_teeth_table())
        else:
            story.append(Paragraph(
                "No missing teeth detected — full permanent dentition present.",
                self.body_style,
            ))
        story.append(Spacer(1, 0.5 * cm))

        # ── Clinical Notes ────────────────────────────────────────
        if self.notes.strip():
            story.append(Paragraph("Clinical Notes", self.section_style))
            story.append(hr)
            story.append(Paragraph(self.notes, self.body_style))
            story.append(Spacer(1, 0.4 * cm))

        # ── Disclaimer ────────────────────────────────────────────
        disclaimer_style = ParagraphStyle(
            "Disclaimer",
            parent    = self.body_style,
            fontSize  = 7,
            textColor = BRAND_GREY,
            alignment = TA_CENTER,
        )
        story.append(HRFlowable(width="100%", thickness=0.5, color=BRAND_GREY))
        story.append(Spacer(1, 0.2 * cm))
        story.append(Paragraph(
            "⚠ This report is generated by an AI system for educational and research purposes only. "
            "It is NOT a substitute for professional clinical diagnosis by a licensed dental practitioner.",
            disclaimer_style,
        ))
        story.append(Paragraph(
            "AI Dental Implant Planning System v1.0 — Phase 1  |  YOLOv11  |  UFBA-425 Dataset",
            disclaimer_style,
        ))

        doc.build(story)
        buf.seek(0)
        return buf.read()
