"""Stage 1b: Person-relative body zones and per-ID motion/concealment rules."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.detector import FrameDetections, PersonDetection


@dataclass
class TrackSummary:
    """Aggregated Stage 1 suspicion summary for one tracked shopper ID."""
    track_id: int
    event_type: str
    zone: str
    peak_time_sec: float
    pose_score: float
    shelf_reach_ratio: float
    bag_detected_ratio: float
    max_lateral_ratio: float
    frame_count: int
    primary_bbox_by_frame: dict[int, tuple[float, float, float, float]]


def _point_in_rect(pt: tuple[float, float], rect: tuple[float, float, float, float]) -> bool:
    return rect[0] <= pt[0] <= rect[2] and rect[1] <= pt[1] <= rect[3]


def build_person_zones(
    kps: np.ndarray,
    bag_bbox: tuple[float, float, float, float] | None,
) -> tuple[dict[str, tuple[float, float, float, float]], float, float]:
    """Build person-relative jacket, pocket, and bag zones scaled to shoulder width."""
    ls, rs = kps[5], kps[6]    # left/right shoulders
    lh, rh = kps[11], kps[12]  # left/right hips

    sh_ok = ls[2] >= 0.25 and rs[2] >= 0.25
    hip_ok = lh[2] >= 0.25 and rh[2] >= 0.25

    if sh_ok:
        sh_cx = float((ls[0] + rs[0]) / 2.0)
        sh_y = float((ls[1] + rs[1]) / 2.0)
        sw = max(float(abs(rs[0] - ls[0])), 24.0)
    else:
        valid = [p for p in (ls, rs) if p[2] >= 0.2]
        sh_cx = float(valid[0][0]) if valid else float((lh[0] + rh[0]) / 2.0)
        sh_y = float(valid[0][1]) if valid else float((lh[1] + rh[1]) / 2.0) - 90.0
        sw = 56.0

    if hip_ok:
        hip_cx = float((lh[0] + rh[0]) / 2.0)
        hip_y = float((lh[1] + rh[1]) / 2.0)
    else:
        hip_cx = sh_cx
        hip_y = sh_y + max(sw * 1.45, 70.0)

    torso_h = max(hip_y - sh_y, sw * 0.9, 45.0)
    cx = (sh_cx + hip_cx) / 2.0

    zones: dict[str, tuple[float, float, float, float]] = {
        "jacket_zone": (cx - 0.65 * sw, sh_y - 0.08 * torso_h, cx + 0.65 * sw, hip_y - 0.04 * torso_h),
        "pocket_zone": (cx - 0.85 * sw, hip_y - 0.16 * torso_h, cx + 0.85 * sw, hip_y + 0.45 * torso_h),
    }
    if bag_bbox is not None:
        bx1, by1, bx2, by2 = bag_bbox
        pw, ph = 0.28 * (bx2 - bx1), 0.28 * (by2 - by1)
        zones["bag_zone"] = (bx1 - pw, by1 - ph, bx2 + pw, by2 + ph)

    return zones, cx, sw


def score_tracks(
    detections: list[FrameDetections],
    shelf_reach_threshold: float = 1.20,
    min_dwell_frames: int = 8,
) -> list[TrackSummary]:
    """Analyze every ByteTrack ID independently and return ranked TrackSummary objects."""
    by_track: dict[int, list[tuple[int, float, PersonDetection]]] = defaultdict(list)
    for fdet in detections:
        for person in fdet.persons:
            by_track[person.track_id].append((fdet.frame_idx, fdet.time_sec, person))

    summaries: list[TrackSummary] = []
    for tid, items in by_track.items():
        if len(items) < 5:
            continue

        frame_flags: list[dict[str, Any]] = []
        bbox_by_frame: dict[int, tuple[float, float, float, float]] = {}

        for frame_idx, t_sec, p in items:
            bbox_by_frame[frame_idx] = p.bbox
            zones, cx, sw = build_person_zones(p.keypoints, p.assoc_bag_bbox)

            wrists = [
                (float(p.keypoints[j, 0]), float(p.keypoints[j, 1]), float(p.keypoints[j, 2]))
                for j in (9, 10)
                if p.keypoints[j, 2] >= 0.25
            ]
            w_conf = float(np.mean([w[2] for w in wrists])) if wrists else 0.0

            in_jacket = any(_point_in_rect((x, y), zones["jacket_zone"]) for x, y, _ in wrists)
            in_pocket = any(_point_in_rect((x, y), zones["pocket_zone"]) for x, y, _ in wrists)
            in_bag = ("bag_zone" in zones) and any(_point_in_rect((x, y), zones["bag_zone"]) for x, y, _ in wrists)

            max_lat = max((abs(x - cx) / sw for x, _, _ in wrists), default=0.0)
            shelf_reach = max_lat > shelf_reach_threshold

            frame_flags.append({
                "t_sec": t_sec,
                "p_conf": p.conf,
                "w_conf": w_conf,
                "in_jacket": in_jacket,
                "in_pocket": in_pocket,
                "in_bag": in_bag,
                "shelf_reach": shelf_reach,
                "bag_detected": p.assoc_bag_bbox is not None,
                "lat": max_lat,
            })

        n = len(frame_flags)
        mid = frame_flags[int(n * 0.15) : max(int(n * 0.90), int(n * 0.15) + 1)] or frame_flags

        avg_p_conf = float(np.mean([f["p_conf"] for f in mid]))
        avg_w_conf = float(np.mean([f["w_conf"] for f in mid]))
        bag_ratio = float(np.mean([f["bag_detected"] for f in mid]))
        shelf_reach_ratio = float(np.mean([f["shelf_reach"] for f in mid]))
        max_lat_ratio = float(np.max([f["lat"] for f in mid]))

        def zone_dwell(key: str) -> tuple[float, int, float]:
            flags = [f[key] and (not f["shelf_reach"]) for f in mid]
            ratio = float(np.mean(flags))
            best_run, cur_run, best_end = 0, 0, 0
            for i, fl in enumerate(flags):
                if fl:
                    cur_run += 1
                    if cur_run > best_run:
                        best_run, best_end = cur_run, i
                else:
                    cur_run = 0
            peak_t = mid[max(0, best_end - best_run // 2)]["t_sec"] if best_run > 0 else mid[len(mid) // 2]["t_sec"]
            return ratio, best_run, peak_t

        j_r, j_run, j_t = zone_dwell("in_jacket")
        p_r, p_run, p_t = zone_dwell("in_pocket")
        b_r, b_run, b_t = zone_dwell("in_bag")

        zone_scores = {
            "bag_zone": b_r * 1.15 if bag_ratio > 0.10 else 0.0,
            "pocket_zone": p_r * 1.05,
            "jacket_zone": j_r * 0.90,
        }
        dom_zone = max(zone_scores, key=zone_scores.get)
        peak_time = {"bag_zone": b_t, "pocket_zone": p_t, "jacket_zone": j_t}[dom_zone]
        dom_run = {"bag_zone": b_run, "pocket_zone": p_run, "jacket_zone": j_run}[dom_zone]

        reach_penalty = float(np.clip(shelf_reach_ratio * 1.25 + max(0.0, max_lat_ratio - 1.45) * 0.18, 0.0, 0.70))
        dwell_strength = float(np.clip(max(zone_scores.values()) / 0.55, 0.0, 1.0))

        pose_score = float(
            np.clip(
                (0.25 * avg_p_conf + 0.25 * avg_w_conf + 0.50 * dwell_strength) * (1.0 - reach_penalty),
                0.0,
                1.0,
            )
        )

        if shelf_reach_ratio >= 0.22:
            event_type, zone = "inspect_and_return_shelf", "shelf_zone"
        elif dom_run >= min_dwell_frames and pose_score >= 0.45:
            event_type, zone = f"concealment_candidate_{dom_zone.replace('_zone', '')}", dom_zone
        else:
            event_type, zone = "near_body_activity", dom_zone

        summaries.append(
            TrackSummary(
                track_id=tid,
                event_type=event_type,
                zone=zone,
                peak_time_sec=round(peak_time, 2),
                pose_score=round(pose_score, 4),
                shelf_reach_ratio=round(shelf_reach_ratio, 4),
                bag_detected_ratio=round(bag_ratio, 4),
                max_lateral_ratio=round(max_lat_ratio, 4),
                frame_count=n,
                primary_bbox_by_frame=bbox_by_frame,
            )
        )

    return sorted(summaries, key=lambda s: s.pose_score, reverse=True)
