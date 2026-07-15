# AI Dental Implant Planning System
## Phase 1 — Missing Tooth Detection

> **Final Year BE Computer Science (AI & ML) Project**
> Built with YOLOv11 · OpenCV · Streamlit

---

## 📋 Project Overview

This system performs automated missing tooth detection on panoramic dental X-rays (OPG) using a fine-tuned YOLOv11 model trained on the UFBA-425 Roboflow dataset (32 FDI tooth classes).

### Key Features
- ✅ Detect all teeth in an OPG using YOLOv11n
- ✅ FDI tooth numbering system (11–18, 21–28, 31–38, 41–48)
- ✅ Automatic identification of missing teeth
- ✅ Neighbour-based position estimation for missing teeth
- ✅ Green bounding boxes → detected teeth
- ✅ Red bounding boxes → estimated missing tooth regions
- ✅ Confidence scores per tooth
- ✅ Downloadable annotated image
- ✅ Downloadable PDF clinical report
- ✅ Downloadable text report
- ✅ Modern Streamlit medical dashboard

---

## 🗂️ Project Structure

```
DentalImplantAI/
├── dataset/
│   ├── train/          # Training images + labels
│   ├── valid/          # Validation images + labels
│   ├── test/           # Test images + labels
│   └── data.yaml       # Dataset config for YOLO
├── models/
│   └── best.pt         # Best trained weights (after training)
├── outputs/
│   └── runs/           # Training run outputs
├── app.py              # Streamlit dashboard
├── train.py            # Training script
├── detect.py           # Detection engine (DentalDetector class)
├── utils.py            # Utilities, FDI constants, drawing, reports
├── report.py           # PDF report generator (ReportLab)
├── requirements.txt    # Python dependencies
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Linux/macOS
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the Dataset

1. Go to [Roboflow UFBA-425 Dental Dataset](https://universe.roboflow.com/ufba/ufba-425)
2. Export in **YOLOv11** format
3. Place the downloaded folders into `dataset/`:
   ```
   dataset/
   ├── train/
   ├── valid/
   ├── test/
   └── data.yaml
   ```

---

## 🏋️ Training

```bash
python train.py
```

### Optional Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 100 | Training epochs |
| `--imgsz` | 640 | Input image size |
| `--batch` | 8 | Batch size |
| `--device` | 0 | GPU id or `cpu` |
| `--model` | yolo11n.pt | Base weights |
| `--resume` | False | Resume from last checkpoint |

**Example:**
```bash
python train.py --epochs 150 --batch 16 --device 0
```

After training, `models/best.pt` is automatically created.

---

## 🚀 Running the Web Application

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 🔍 Running Detection (CLI)

```bash
python detect.py path/to/xray.jpg
```

Output saved to `outputs/annotated_output.jpg`

---

## 🦷 FDI Numbering System

| Quadrant | Teeth | Region |
|----------|-------|--------|
| Q1 | 11–18 | Upper Right |
| Q2 | 21–28 | Upper Left |
| Q3 | 31–38 | Lower Left |
| Q4 | 41–48 | Lower Right |

Tooth position within quadrant: 1=Central Incisor, 2=Lateral Incisor, 3=Canine, 4=1st Premolar, 5=2nd Premolar, 6=1st Molar, 7=2nd Molar, 8=Wisdom Tooth

---

## 🧠 Missing Tooth Position Estimation

If tooth **16** is missing, the system finds its neighbours (15 and 17):

```
center_x = (center_x_of_15 + center_x_of_17) / 2
center_y = (center_y_of_15 + center_y_of_17) / 2
width    = average(width_15, width_17)
height   = average(height_15, height_17)
```

A **red bounding box** is drawn at the estimated location, labelled *"Missing 16"*.

---

## 📄 Tech Stack

| Component | Technology |
|-----------|-----------|
| Object Detection | YOLOv11n (Ultralytics) |
| Image Processing | OpenCV, NumPy |
| Data Handling | Pandas |
| Web UI | Streamlit |
| PDF Reports | ReportLab |
| Language | Python 3.12 |

---

## ⚠️ Disclaimer

This system is developed for **educational and research purposes** as part of a final year BE project. It is **NOT** a substitute for professional clinical diagnosis by a licensed dental practitioner.

---

*AI Dental Implant Planning System v1.0 | Phase 1*
