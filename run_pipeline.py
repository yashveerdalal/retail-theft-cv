"""Main entry point: runs Stage 1 (pose + rules) and Stage 2 (verifier) on retail videos."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import yaml

from src.detector import RetailDetector
from src.pose_rules import score_tracks
from src.verifier import build_verifier
from src.video_utils import check_video_health, list_videos


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fuse_scores(pose_score: float, verifier_score: float | None) -> float:
    """Combine Stage 1 (pose/rules) and Stage 2 (visual verifier) into one 0..1 score."""
    if verifier_score is None:
        return round(pose_score, 4)
    return round(0.45 * pose_score + 0.55 * verifier_score, 4)


def run(config_path: str | Path, verify_all: bool = False) -> None:
    cfg = load_config(config_path)
    root = Path(__file__).resolve().parent
    data_dir = Path(cfg["data_dir"])
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    out_dir = Path(cfg["output_dir"])
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = list_videos(data_dir)
    if not videos:
        print(f"No videos found in {data_dir}. Drop .mp4/.avi/.mov clips there and re-run.")
        return

    print(f"Found {len(videos)} video(s) in {data_dir}")

    detector = RetailDetector(
        pose_model_path=cfg["detector"]["pose_model"],
        object_model_path=cfg["detector"]["object_model"],
        person_conf=cfg["detector"]["person_conf"],
        object_conf=cfg["detector"]["object_conf"],
        object_every_n_frames=cfg["detector"]["object_every_n_frames"],
        imgsz=cfg["detector"]["imgsz"],
    )
    verifier = None  # Lazy-load Stage 2 only if a clip actually needs verification

    shelf_thr = cfg["rules"]["shelf_reach_ratio_threshold"]
    min_dwell = cfg["rules"]["min_dwell_frames"]
    fused_thr = cfg["rules"]["fused_threshold"]
    gate_thr = max(0.35, fused_thr - 0.15)  # Stage 1 gate for calling Stage 2

    rows: list[dict[str, Any]] = []

    for vp in videos:
        health = check_video_health(
            vp,
            min_sharpness=cfg["health"]["min_sharpness"],
            min_brightness=cfg["health"]["min_brightness"],
        )
        print(f"\n[{health['clip_id']}] {health['width']}x{health['height']} | {health['duration_sec']}s | health={health['status']}")

        detections, _ = detector.process_video(vp)
        summaries = score_tracks(
            detections,
            shelf_reach_threshold=shelf_thr,
            min_dwell_frames=min_dwell,
        )

        if not summaries:
            rows.append({
                "clip_id": health["clip_id"],
                "path": str(vp),
                "health_status": health["status"],
                "top_track_id": -1,
                "stage1_event": "no_person_tracked",
                "zone": "none",
                "pose_score": 0.0,
                "verifier_called": False,
                "verifier_score": "",
                "fused_score": 0.0,
                "prediction": 0,
                "peak_time_sec": 0.0,
                "reasoning": "No valid shopper track (>= 5 frames).",
            })
            print("  -> No valid tracks found.")
            continue

        top = summaries[0]
        needs_verify = verify_all or (
            top.pose_score >= gate_thr and top.event_type != "inspect_and_return_shelf"
        )

        v_score = None
        v_zone = top.zone
        v_peak = top.peak_time_sec
        v_reason = "Stage 2 skipped (low Stage 1 suspicion or shelf reach)."

        if needs_verify:
            if verifier is None:
                print(f"  -> Loading Stage 2 verifier ({cfg['verifier']['backend']})...")
                verifier = build_verifier(cfg)
            vres = verifier.verify(vp, top.primary_bbox_by_frame)
            v_score = vres["verifier_score"]
            v_zone = vres.get("zone", top.zone)
            v_peak = vres.get("peak_time_sec", top.peak_time_sec)
            v_reason = vres.get("reasoning", "")

        final_score = fuse_scores(top.pose_score, v_score)
        pred = 1 if final_score >= fused_thr else 0

        rows.append({
            "clip_id": health["clip_id"],
            "path": str(vp),
            "health_status": health["status"],
            "top_track_id": top.track_id,
            "stage1_event": top.event_type,
            "zone": v_zone,
            "pose_score": top.pose_score,
            "verifier_called": needs_verify,
            "verifier_score": "" if v_score is None else v_score,
            "fused_score": final_score,
            "prediction": pred,
            "peak_time_sec": v_peak,
            "reasoning": v_reason,
        })

        flag = "ALERT" if pred == 1 else "normal"
        print(
            f"  -> track={top.track_id} | pose={top.pose_score:.3f} | "
            f"verifier={v_score if v_score is not None else 'skipped'} | "
            f"fused={final_score:.3f} | {flag} ({v_zone} @ {v_peak}s)"
        )

    out_csv = out_dir / "results.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} row(s) to {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid retail theft detection pipeline.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config file.")
    parser.add_argument(
        "--verify-all",
        action="store_true",
        help="Run Stage 2 verifier on every clip instead of only Stage 1 suspicious candidates.",
    )
    args = parser.parse_args()
    run(args.config, verify_all=args.verify_all)


if __name__ == "__main__":
    main()
