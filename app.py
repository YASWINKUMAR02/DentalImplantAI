"""
app.py — Streamlit Medical Dashboard
AI Dental Implant Planning System - Phase 1
"""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from detect import DentalDetector, DetectionResult
from report import PDFReportBuilder
from utils import (
    ALL_PERMANENT_TEETH,
    QUADRANT_LABELS,
    build_confidence_dataframe,
    ensure_output_dir,
    generate_text_report,
    get_tooth_description,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page Config (MUST be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Dental Implant Planning System",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — Medical-grade White/Blue Theme
# ─────────────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Background ── */
.stApp { background: #F0F4F8; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D2B55 0%, #1A4A8A 60%, #1565C0 100%);
    border-right: 3px solid #0A1F3F;
}
[data-testid="stSidebar"] * { color: #E8F4FD !important; }
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 { color: #FFFFFF !important; }
[data-testid="stSidebar"] .stSlider label { color: #B3D4F5 !important; }

/* ── Hero Header ── */
.hero-header {
    background: linear-gradient(135deg, #0D2B55 0%, #1565C0 50%, #1976D2 100%);
    padding: 32px 40px;
    border-radius: 16px;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px rgba(13,43,85,0.35);
    border: 1px solid rgba(255,255,255,0.1);
}
.hero-header h1 {
    color: #FFFFFF;
    font-size: 2rem;
    font-weight: 700;
    margin: 0 0 6px 0;
    letter-spacing: -0.5px;
}
.hero-header p {
    color: #B3D4F5;
    font-size: 0.95rem;
    margin: 0;
}

/* ── Metric Cards ── */
.metric-card {
    background: #FFFFFF;
    border-radius: 12px;
    padding: 20px 24px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    border-left: 4px solid #1565C0;
    margin-bottom: 12px;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(0,0,0,0.12); }
.metric-card.red  { border-left-color: #D32F2F; }
.metric-card.green{ border-left-color: #2E7D32; }
.metric-card.orange{ border-left-color: #E65100; }
.metric-value { font-size: 2.2rem; font-weight: 700; color: #0D2B55; line-height: 1; }
.metric-label { font-size: 0.78rem; color: #607D8B; font-weight: 500; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.5px; }

/* ── Section Titles ── */
.section-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #0D2B55;
    padding: 10px 0 6px 0;
    border-bottom: 2px solid #1565C0;
    margin-bottom: 14px;
}

/* ── Tooth Badge ── */
.tooth-badge {
    display: inline-block;
    background: #E3F2FD;
    color: #0D47A1;
    border: 1px solid #90CAF9;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.82rem;
    font-weight: 600;
    margin: 3px 3px;
}
.tooth-badge.missing {
    background: #FFEBEE;
    color: #B71C1C;
    border-color: #EF9A9A;
}

/* ── Image containers ── */
.img-card {
    background: #FFFFFF;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    margin-bottom: 16px;
}
.img-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #0D2B55;
    margin-bottom: 10px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
}

/* ── Report Box ── */
.report-box {
    background: #0D2B55;
    color: #E8F4FD;
    border-radius: 12px;
    padding: 20px 24px;
    font-family: 'Courier New', monospace;
    font-size: 0.78rem;
    line-height: 1.7;
    white-space: pre-wrap;
    box-shadow: 0 4px 16px rgba(0,0,0,0.2);
}

/* ── Confidence table ── */
.stDataFrame { border-radius: 10px; overflow: hidden; }

/* ── Buttons ── */
.stButton>button {
    background: linear-gradient(135deg, #1565C0, #1976D2) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 10px 22px !important;
    transition: all 0.2s !important;
}
.stButton>button:hover {
    background: linear-gradient(135deg, #0D47A1, #1565C0) !important;
    box-shadow: 0 4px 14px rgba(21,101,192,0.4) !important;
    transform: translateY(-1px) !important;
}

/* ── Download buttons ── */
.stDownloadButton>button {
    background: linear-gradient(135deg, #2E7D32, #388E3C) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    width: 100% !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #90CAF9;
    border-radius: 10px;
    padding: 12px;
}

/* ── Spinner ── */
.stSpinner { color: #1565C0 !important; }

/* ── Alert boxes ── */
.info-alert {
    background: #E3F2FD;
    border-left: 4px solid #1565C0;
    border-radius: 6px;
    padding: 12px 16px;
    font-size: 0.85rem;
    color: #0D2B55;
    margin: 8px 0;
}
.warning-alert {
    background: #FFF8E1;
    border-left: 4px solid #F9A825;
    border-radius: 6px;
    padding: 12px 16px;
    font-size: 0.85rem;
    color: #5D4037;
    margin: 8px 0;
}
</style>
"""

# ─────────────────────────────────────────────────────────────────────────────
# Session State Helpers
# ─────────────────────────────────────────────────────────────────────────────

def init_session_state() -> None:
    """Initialise all required session-state keys."""
    defaults = {
        "result": None,
        "original_image": None,
        "patient_id": "PT-001",
        "notes": "",
        "conf_threshold": 0.25,
        "ran_detection": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def load_detector(model_path: str, conf: float) -> Optional[DentalDetector]:
    """Load (and cache) the DentalDetector in session state."""
    cache_key = f"detector_{model_path}_{conf}"
    if cache_key not in st.session_state:
        detector = DentalDetector(
            model_path=model_path,
            conf_thresh=conf,
            iou_thresh=0.45,
            device="cpu",
        )
        try:
            detector.load_model()
            st.session_state[cache_key] = detector
        except FileNotFoundError as e:
            st.error(str(e))
            return None
    return st.session_state[cache_key]


# ─────────────────────────────────────────────────────────────────────────────
# UI Helpers
# ─────────────────────────────────────────────────────────────────────────────

def metric_card(value: str, label: str, variant: str = "") -> str:
    return (
        f'<div class="metric-card {variant}">'
        f'  <div class="metric-value">{value}</div>'
        f'  <div class="metric-label">{label}</div>'
        f'</div>'
    )


def tooth_badge(tooth_id: int, missing: bool = False) -> str:
    cls = "tooth-badge missing" if missing else "tooth-badge"
    return f'<span class="{cls}">{tooth_id}</span>'


def render_image_card(title: str, img_array: np.ndarray) -> None:
    """Show an annotated image inside a styled card."""
    rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    st.markdown(f'<div class="img-card"><div class="img-title">{title}</div>', unsafe_allow_html=True)
    st.image(pil, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


def image_to_download_bytes(img_array: np.ndarray) -> bytes:
    """Encode a BGR NumPy image as JPEG bytes for download."""
    success, buffer = cv2.imencode(".jpg", img_array, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buffer.tobytes() if success else b""


# ─────────────────────────────────────────────────────────────────────────────
# Controls & Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar() -> None:
    """Render sidebar static information."""
    with st.sidebar:
        st.markdown("## 🦷 Dental AI")
        st.markdown("**Implant Planning System**")
        st.markdown("*Phase 1 — Missing Tooth Detection*")
        st.markdown("---")

        # Legend
        st.markdown("### 🎨 Legend")
        st.markdown("🟩 **Green box** — Detected tooth")
        st.markdown("🟥 **Red box** — Estimated missing region")
        st.markdown("---")
        st.markdown(
            '<div style="font-size:0.7rem;color:#90CAF9;text-align:center;">'
            'AI Dental Implant Planning<br>System v1.0 | YOLOv11 | UFBA-425'
            '</div>',
            unsafe_allow_html=True,
        )


def render_main_controls() -> tuple:
    """
    Render main controls on the main page. Returns:
        (uploaded_file, model_path, conf_threshold, run_clicked, report_clicked)
    """
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 👤 Patient Info")
        st.session_state["patient_id"] = st.text_input(
            "Patient ID", value=st.session_state["patient_id"], key="pid_input"
        )
        
        st.markdown("### 📂 Upload X-Ray")
        uploaded_file = st.file_uploader(
            "Select panoramic dental X-ray",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            help="Upload a panoramic (OPG) dental X-ray image.",
        )
        
    with col2:
        st.markdown("### ⚙️ Model Settings")
        model_path = st.text_input("Model Weights", value="models/best.pt")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=st.session_state["conf_threshold"],
            step=0.05,
            help="Lower = more detections (more false positives). Higher = fewer but more certain detections.",
        )
        st.session_state["conf_threshold"] = conf_threshold
        
        st.markdown("### 🚀 Actions")
        c2a, c2b = st.columns(2)
        with c2a:
            run_clicked    = st.button("🔍 Run Detection",    use_container_width=True)
        with c2b:
            report_clicked = st.button("📄 Generate Report",  use_container_width=True)
            
    st.markdown("---")
    return uploaded_file, model_path, conf_threshold, run_clicked, report_clicked


# ─────────────────────────────────────────────────────────────────────────────
# Main Content Sections
# ─────────────────────────────────────────────────────────────────────────────

def render_hero() -> None:
    st.markdown(
        '<div class="hero-header">'
        '<h1>🦷 AI Dental Implant Planning System</h1>'
        '<p>Phase 1 — Panoramic X-Ray Analysis &amp; Missing Tooth Detection using YOLOv11</p>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_metrics(result: DetectionResult) -> None:
    """Show 4 KPI cards in a row."""
    st.markdown('<div class="section-title">📊 Detection Summary</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            metric_card(str(len(result.detected_teeth)), "Teeth Detected", "green"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            metric_card(str(len(result.missing_teeth)), "Missing Teeth", "red"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            metric_card(f"{result.detection_time:.2f}s", "Detection Time", "orange"),
            unsafe_allow_html=True,
        )
    with c4:
        avg_conf = (
            sum(result.confidence_scores.values()) / len(result.confidence_scores)
            if result.confidence_scores else 0.0
        )
        st.markdown(
            metric_card(f"{avg_conf:.0%}", "Avg Confidence", ""),
            unsafe_allow_html=True,
        )


def render_images(original: np.ndarray, result: DetectionResult) -> None:
    """Show original and annotated images side by side."""
    st.markdown('<div class="section-title">🔬 X-Ray Analysis</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        render_image_card("📷 Original X-Ray", original)
    with col2:
        if result.annotated_image is not None:
            render_image_card("🎯 Annotated X-Ray", result.annotated_image)

    # Download annotated image
    if result.annotated_image is not None:
        img_bytes = image_to_download_bytes(result.annotated_image)
        st.download_button(
            label="⬇️ Download Annotated Image",
            data=img_bytes,
            file_name=f"dental_annotated_{st.session_state['patient_id']}.jpg",
            mime="image/jpeg",
        )


def render_teeth_lists(result: DetectionResult) -> None:
    """Show detected and missing teeth in two columns with badges."""
    st.markdown('<div class="section-title">🦷 Tooth Inventory</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**✅ Detected Teeth**")
        if result.detected_teeth:
            badges = "".join(tooth_badge(t) for t in sorted(result.detected_teeth))
            st.markdown(badges, unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="warning-alert">No teeth detected.</div>',
                unsafe_allow_html=True,
            )

    with col2:
        st.markdown("**❌ Missing Teeth**")
        if result.missing_teeth:
            badges = "".join(tooth_badge(t, missing=True) for t in sorted(result.missing_teeth))
            st.markdown(badges, unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="info-alert">✅ Full permanent dentition detected!</div>',
                unsafe_allow_html=True,
            )


def render_implant_candidates(result: DetectionResult) -> None:
    """Show estimated implant regions."""
    if not result.missing_positions:
        return
    st.markdown('<div class="section-title">📍 Estimated Implant Regions</div>', unsafe_allow_html=True)
    rows = []
    for tooth_id in sorted(result.missing_positions.keys()):
        x1, y1, x2, y2 = result.missing_positions[tooth_id]
        rows.append({
            "Tooth ID": tooth_id,
            "Description": get_tooth_description(tooth_id),
            "Est. X1": x1,
            "Est. Y1": y1,
            "Est. X2": x2,
            "Est. Y2": y2,
            "Width (px)": x2 - x1,
            "Height (px)": y2 - y1,
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_confidence_table(result: DetectionResult) -> None:
    """Show per-tooth confidence scores."""
    st.markdown('<div class="section-title">📈 Confidence Scores</div>', unsafe_allow_html=True)
    df = build_confidence_dataframe(result.detected_teeth, result.confidence_scores)
    if not df.empty:
        st.dataframe(df, use_container_width=True, hide_index=True)


def render_text_report(result: DetectionResult) -> None:
    """Display the plain-text clinical report."""
    st.markdown('<div class="section-title">📋 Clinical Report</div>', unsafe_allow_html=True)
    report_text = generate_text_report(
        detected_teeth    = result.detected_teeth,
        missing_teeth     = result.missing_teeth,
        confidence_scores = result.confidence_scores,
        detection_time    = result.detection_time,
        patient_id        = st.session_state["patient_id"],
    )
    st.markdown(
        f'<div class="report-box">{report_text}</div>',
        unsafe_allow_html=True,
    )

    # Download text report
    st.download_button(
        label="⬇️ Download Text Report",
        data=report_text,
        file_name=f"dental_report_{st.session_state['patient_id']}.txt",
        mime="text/plain",
    )


def render_pdf_download(result: DetectionResult, original: np.ndarray) -> None:
    """Build and offer PDF report download."""
    st.markdown('<div class="section-title">📄 PDF Report</div>', unsafe_allow_html=True)
    with st.spinner("Building PDF report…"):
        try:
            builder = PDFReportBuilder(
                detected_teeth    = result.detected_teeth,
                missing_teeth     = result.missing_teeth,
                confidence_scores = result.confidence_scores,
                detection_time    = result.detection_time,
                annotated_image   = result.annotated_image,
                original_image    = original,
                patient_id        = st.session_state["patient_id"],
                notes             = st.session_state.get("notes", ""),
            )
            pdf_bytes = builder.build()
            st.download_button(
                label="⬇️ Download PDF Report",
                data=pdf_bytes,
                file_name=f"dental_report_{st.session_state['patient_id']}.pdf",
                mime="application/pdf",
            )
        except Exception as e:
            st.error(f"PDF generation failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Welcome / Instructions Screen
# ─────────────────────────────────────────────────────────────────────────────

def render_welcome() -> None:
    st.markdown(
        '<div class="info-alert">'
        '👆 <strong>Upload a panoramic dental X-ray</strong> using the form above, then click '
        '<strong>"Run Detection"</strong> to begin analysis.'
        '</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    steps = [
        ("1️⃣", "Upload X-Ray", "Choose a panoramic dental X-ray (OPG) image from your device."),
        ("2️⃣", "Run Detection", "The YOLOv11 model detects all teeth and estimates missing ones."),
        ("3️⃣", "Get Report", "Download the annotated image and full clinical PDF report."),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3], steps):
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div style="font-size:2rem;margin-bottom:8px;">{icon}</div>'
                f'<div style="font-weight:700;color:#0D2B55;margin-bottom:6px;">{title}</div>'
                f'<div style="font-size:0.82rem;color:#607D8B;">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown("### 📖 FDI Numbering System Reference")
    fdi_data = {
        "Quadrant": ["Q1 (Upper Right)", "Q2 (Upper Left)", "Q3 (Lower Left)", "Q4 (Lower Right)"],
        "Teeth": ["11–18", "21–28", "31–38", "41–48"],
        "Total": [8, 8, 8, 8],
    }
    st.dataframe(pd.DataFrame(fdi_data), use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="warning-alert">'
        '⚠️ <strong>Disclaimer:</strong> This system is for educational and research use only. '
        'It is NOT a substitute for professional clinical diagnosis by a licensed dentist.'
        '</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main App Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()
    ensure_output_dir("outputs")

    # ── Sidebar ──────────────────────────────────────────────────────────────
    render_sidebar()

    # ── Hero Header ──────────────────────────────────────────────────────────
    render_hero()

    # ── Main Controls ────────────────────────────────────────────────────────
    uploaded_file, model_path, conf_threshold, run_clicked, report_clicked = render_main_controls()

    # ── Handle Upload ─────────────────────────────────────────────────────────
    if uploaded_file is not None:
        file_id = getattr(uploaded_file, "file_id", uploaded_file.name)
        if st.session_state.get("current_file_id") != file_id:
            st.session_state["result"] = None
            st.session_state["current_file_id"] = file_id
            
        file_bytes = uploaded_file.read()
        uploaded_file.seek(0)  # Reset pointer just in case
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        original_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        st.session_state["original_image"] = original_bgr
    else:
        st.session_state["original_image"] = None
        st.session_state["result"] = None
        st.session_state["current_file_id"] = None

    # ── Run Detection ─────────────────────────────────────────────────────────
    if run_clicked:
        if st.session_state["original_image"] is None:
            st.error("⚠️ Please upload a dental X-ray image first.")
        else:
            st.session_state["ran_detection"] = False
            with st.spinner("🔍 Running YOLOv11 tooth detection…"):
                detector = load_detector(model_path, conf_threshold)
                if detector is not None:
                    try:
                        result = detector.detect(st.session_state["original_image"])
                        st.session_state["result"] = result
                        st.session_state["ran_detection"] = True
                        st.success(
                            f"✅ Detection complete! "
                            f"Found **{len(result.detected_teeth)}** teeth, "
                            f"**{len(result.missing_teeth)}** missing. "
                            f"({result.detection_time:.2f}s)"
                        )
                    except Exception as e:
                        st.error(f"Detection error: {e}")

    # ── Display Results ───────────────────────────────────────────────────────
    result: Optional[DetectionResult] = st.session_state.get("result")
    original: Optional[np.ndarray]   = st.session_state.get("original_image")

    if result is not None and original is not None:
        render_metrics(result)
        st.markdown("---")
        render_images(original, result)
        st.markdown("---")
        render_teeth_lists(result)
        st.markdown("---")
        render_implant_candidates(result)
        st.markdown("---")
        render_confidence_table(result)
        st.markdown("---")
        render_text_report(result)

        # ── Generate PDF Report ───────────────────────────────────────────────
        if report_clicked:
            render_pdf_download(result, original)

    elif uploaded_file is not None and result is None:
        # Image uploaded but detection not yet run
        st.markdown('<div class="section-title">📷 Uploaded X-Ray Preview</div>', unsafe_allow_html=True)
        if original is not None:
            render_image_card("Original X-Ray", original)
        st.markdown(
            '<div class="info-alert">👆 Click <strong>"Run Detection"</strong> above to analyse this image.</div>',
            unsafe_allow_html=True,
        )

    else:
        render_welcome()


if __name__ == "__main__":
    main()
