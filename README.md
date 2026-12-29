# 🛒 Retail Theft Detection — Hybrid YOLO + CLIP Pipeline

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-pose%20%2B%20ByteTrack-00FFFF?logo=yolo&logoColor=black)
![CLIP](https://img.shields.io/badge/Verifier-OpenAI%20CLIP-412991?logo=openai&logoColor=white)
![Validation](https://img.shields.io/badge/Sanity%20Check-8%2F8%20Matched-success)
![Compute Saved](https://img.shields.io/badge/Stage%202%20Compute%20Saved-~50%25-blue)

A modular, local two-stage computer vision pipeline for detecting **retail concealment events** (e.g., placing items into a jacket or pocket) while keeping false alarms and Vision-Language Model (VLM) compute costs low.

---

## ⚡ Why a Two-Stage Hybrid Architecture?

Running a heavy VLM on every frame of every CCTV feed is slow, expensive, and noisy. This pipeline separates fast screening from semantic verification:

~~~text
CCTV Video Clip
      │
      ▼
┌─────────────────────────────────────────────┐
│  Stage 1: Edge Filter (YOLO11n-pose +       │
│  ByteTrack + YOLO11n Object Detection)      │
│  • Tracks people & detects bags/items       │
│  • Scores wrist-to-body-zone motion         │
└──────────────────┬──────────────────────────┘
                   │
        Suspicion score >= threshold?
          ├── NO  ──► NORMAL (Stage 2 skipped, ~50% compute saved)
          └── YES ──►
┌─────────────────────────────────────────────┐
│  Stage 2: Semantic Verifier (Local CLIP)    │
│  • Runs openai/clip-vit-base-patch32 only   │
│    on candidate frames around peak motion   │
│  • Fuses pose + CLIP scores into decision   │
└──────────────────┬──────────────────────────┘
                   ▼
   Alert / Normal + Peak Timestamp + Reasoning
~~~

---

## 📊 Validation Results (Initial Sanity Check)

Evaluated on an 8-clip validation subset from the Kaggle dataset:

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Accuracy** | **100%** | 8 / 8 clips matched (4 TP, 4 TN) |
| **Precision / Recall** | **1.00 / 1.00** | 0 false alarms, 0 missed thefts |
| **F1 Score** | **1.00** | Clean separation between normal & alert |
| **Stage 2 Compute Saved** | **~50%** | Local CLIP skipped on all 4 normal clips |

### Per-Clip Summary

| Clip ID | Pose Score | CLIP Score | Fused Score | Decision | Peak Zone @ Time |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `not_shoplifting1` | 0.431 | *skipped* | 0.431 | Normal | `shelf_zone` @ 4.50s |
| `not_shoplifting2` | 0.272 | *skipped* | 0.272 | Normal | `shelf_zone` @ 2.08s |
| `not_shoplifting3` | 0.173 | *skipped* | 0.173 | Normal | `shelf_zone` @ 4.92s |
| `not_shoplifting4` | 0.145 | *skipped* | 0.145 | Normal | `shelf_zone` @ 5.33s |
| `shoplifting1` | 0.955 | 0.4403 | 0.672 | **ALERT** | `jacket_zone` @ 3.33s |
| `shoplifting2` | 0.974 | 0.6958 | 0.821 | **ALERT** | `pocket_zone` @ 3.75s |
| `shoplifting3` | 0.970 | 0.6625 | 0.801 | **ALERT** | `pocket_zone` @ 4.17s |
| `shoplifting4` | 0.706 | 0.7368 | 0.723 | **ALERT** | `pocket_zone` @ 2.92s |

> **Scope note:** These metrics reflect an initial 8-clip sanity check to verify the two-stage gating and fusion logic. A standalone executive HTML validation report is included at `outputs/report.html`.

---

## 📁 Dataset

Validation clips were sourced from the public Kaggle dataset:
* **[CCTV Shoplifting Detection Dataset (YOLO and VLM) — Simuletic](https://www.kaggle.com/datasets/simuletic/cctv-shoplifting-detection-dataset-yolo-and-vlm)**

*(Raw `.mp4` video clips and downloaded model weights `*.pt` are intentionally excluded from this repository to keep it lightweight.)*

---

## 🗂️ Project Structure

~~~text
retail-theft-cv/
├── configs/
│   └── default.yaml          # Centralized thresholds, model paths, and rules
├── src/
│   ├── __init__.py
│   ├── video_utils.py        # Frame sampling and clip health checks
│   ├── detector.py           # YOLO11n-pose + ByteTrack + object detection
│   ├── pose_rules.py         # Stage 1 body-zone & motion heuristics
│   └── verifier.py           # Stage 2 pluggable local CLIP verifier
├── outputs/
│   ├── results.csv           # Per-clip inference scores & reasoning
│   └── report.html           # Standalone executive validation report
├── evaluate.py               # Precision / Recall / F1 / confusion matrix
├── generate_report.py        # Builds outputs/report.html from results.csv
├── labels.csv                # Ground-truth labels for evaluation
├── requirements.txt          # Python dependencies
└── run_pipeline.py           # End-to-end inference entrypoint
~~~

---

## 🚀 Quick Start

~~~bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add .mp4/.avi/.mov clips into videos/ and run inference
python run_pipeline.py

# 4. Evaluate against ground-truth labels
python evaluate.py --labels labels.csv

# 5. Generate & open the HTML validation report
python3 generate_report.py && open outputs/report.html
~~~

---

## 🛣️ Roadmap

* Expand validation benchmark to 20–50+ clips (crowded aisles, dim lighting, occlusions, cart-to-clothing concealment)
* Add configurable multi-camera ROI polygons
* Benchmark optional lightweight VLM verifiers alongside local CLIP
