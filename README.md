# Retail Theft Detection (Hybrid YOLO + CLIP Pipeline)

A modular, local two-stage computer vision pipeline for detecting retail concealment events while keeping false alarms and compute costs low.

## Why a Two-Stage Hybrid Architecture?

Running a heavy vision-language model on every frame of every camera feed is slow and noisy. This project separates fast screening from semantic verification:

1. **Stage 1 — Edge Filter (`src/detector.py`, `src/pose_rules.py`)**
   - Multi-person tracking via **YOLO11n-pose + ByteTrack**
   - Bag and handheld item detection via **YOLO11n**
   - Body-zone scaling and motion heuristics to classify normal shelf interactions (`shelf_zone`) and flag potential concealment candidates (`jacket_zone`, `pocket_zone`).
2. **Stage 2 — Verifier (`src/verifier.py`)**
   - Pluggable adapter running local **CLIP** (`openai/clip-vit-base-patch32`) **only** on clips that pass Stage 1's suspicion gate.
   - Fuses pose and CLIP scores to produce the final alert decision with human-readable reasoning and peak timestamps.

## Project Structure

retail-theft-cv/
├── configs/
│ └── default.yaml # Centralized thresholds, model paths, and rules
├── src/
│ ├── **init**.py
│ ├── video_utils.py # Frame sampling and clip health checks
│ ├── detector.py # YOLO11n-pose + ByteTrack + object detection
│ ├── pose_rules.py # Stage 1 body-zone & motion heuristics
│ └── verifier.py # Stage 2 pluggable CLIP verifier
├── videos/ # Local test clips (.mp4 / .avi / .mov, gitignored)
├── outputs/ # Generated results.csv
├── run_pipeline.py # End-to-end inference entrypoint
├── evaluate.py # Evaluation metrics (precision, recall, F1, confusion matrix)
├── labels.csv # Ground-truth labels (clip_id, label)
└── requirements.txt

## Quick Start

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
python evaluate.py --labels labels.csv

_Note: On the first run, `yolo11n-pose.pt`, `yolo11n.pt`, and the `CLIP` weights download and cache locally. Subsequent runs load from cache. Results are written to `outputs/results.csv`._

## Initial Sanity-Check Results (8-Clip Set)

On a balanced local sanity check (`4` normal shopping clips, `4` concealment clips), the pipeline separated every clip with a **0.24 fused-score margin** (`0.4307` highest normal vs. `0.6718` lowest theft) while skipping Stage 2 completely on all 4 normal clips:

| Clip               | Stage 1 Event                  | Zone          | Pose Score | CLIP Score | Fused Score | Prediction | Peak Time |
| :----------------- | :----------------------------- | :------------ | :--------: | :--------: | :---------: | :--------: | :-------: |
| `not_shoplifting1` | `inspect_and_return_shelf`     | `shelf_zone`  |  `0.4307`  |  skipped   |  `0.4307`   |    `0`     |  `4.50s`  |
| `not_shoplifting2` | `inspect_and_return_shelf`     | `shelf_zone`  |  `0.2716`  |  skipped   |  `0.2716`   |    `0`     |  `2.08s`  |
| `not_shoplifting3` | `inspect_and_return_shelf`     | `shelf_zone`  |  `0.1726`  |  skipped   |  `0.1726`   |    `0`     |  `4.92s`  |
| `not_shoplifting4` | `inspect_and_return_shelf`     | `shelf_zone`  |  `0.1447`  |  skipped   |  `0.1447`   |    `0`     |  `5.33s`  |
| `shoplifting1`     | `concealment_candidate_jacket` | `jacket_zone` |  `0.9548`  |  `0.4403`  |  `0.6718`   |    `1`     |  `3.33s`  |
| `shoplifting2`     | `concealment_candidate_pocket` | `pocket_zone` |  `0.9735`  |  `0.6958`  |  `0.8208`   |    `1`     |  `3.75s`  |
| `shoplifting3`     | `concealment_candidate_jacket` | `pocket_zone` |  `0.9700`  |  `0.6625`  |  `0.8009`   |    `1`     |  `4.17s`  |
| `shoplifting4`     | `concealment_candidate_pocket` | `pocket_zone` |  `0.7064`  |  `0.7368`  |  `0.7231`   |    `1`     |  `2.92s`  |

## Limitations & Next Steps

- This initial 8-clip run validates the end-to-end architecture and Stage 1 compute savings, not production-scale accuracy.
- Expand the benchmark to 20–50+ diverse clips (crowded aisles, dim lighting, occlusions, shoppers carrying large bags).
- Add an optional annotated video exporter for visual debugging of false positives and false negatives.
- Experiment with alternative pluggable Stage 2 verifiers via the adapter in `src/verifier.py`.
