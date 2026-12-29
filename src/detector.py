"""Stage 1a: Multi-person YOLO11n-pose + ByteTrack + YOLO11n bag/object detector."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


BAG_CLASSES = {24: "backpack", 26: "handbag", 28: "suitcase"}
HANDHELD_CLASSES = {39: "bottle", 41: "cup", 67: "cell_phone", 73: "book", 76: "scissors"}


@dataclass
class PersonDetection:
    """Single tracked shopper in one video frame."""
    track_id: int
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    conf: float
    keypoints: np.ndarray  # shape (17, 3) -> [x, y, conf]
    assoc_bag_bbox: tuple[float, float, float, float] | None = None
    assoc_bag_conf: float = 0.0
    handheld_label: str | None = None
    handheld_conf: float = 0.0


@dataclass
class FrameDetections:
    """All detections for a single video frame."""
    frame_idx: int
    time_sec: float
    frame_shape: tuple[int, int]  # (height, width)
    persons: list[PersonDetection] = field(default_factory=list)
    bags: list[tuple[tuple[float, float, float, float], str, float]] = field(default_factory=list)


def _iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Intersection over Union between two bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-6)


class RetailDetector:
    """Runs YOLO11n-pose (with ByteTrack) and YOLO11n (bags/objects) on a video."""

    def __init__(
        self,
        pose_model_path: str = "yolo11n-pose.pt",
        object_model_path: str = "yolo11n.pt",
        person_conf: float = 0.25,
        object_conf: float = 0.20,
        object_every_n_frames: int = 3,
        imgsz: int = 512,
    ) -> None:
        self.pose_model = YOLO(pose_model_path)
        self.obj_model = YOLO(object_model_path)
        self.person_conf = person_conf
        self.object_conf = object_conf
        self.object_every_n_frames = object_every_n_frames
        self.imgsz = imgsz

    def process_video(self, video_path: str | Path) -> tuple[list[FrameDetections], dict[str, Any]]:
        """Stream a video frame by frame, releasing memory cleanly afterward."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        
        self.pose_model.predictor = None

        all_detections: list[FrameDetections] = []
        last_bags: list[tuple[tuple[float, float, float, float], str, float]] = []
        last_handheld: list[tuple[tuple[float, float, float, float], str, float]] = []

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_sec = frame_idx / fps

           
            if frame_idx % self.object_every_n_frames == 0:
                obj_res = self.obj_model.predict(
                    frame,
                    classes=list(BAG_CLASSES.keys()) + list(HANDHELD_CLASSES.keys()),
                    conf=self.object_conf,
                    imgsz=self.imgsz,
                    verbose=False,
                )[0]
                last_bags = []
                last_handheld = []
                if obj_res.boxes is not None and len(obj_res.boxes) > 0:
                    xyxy = obj_res.boxes.xyxy.cpu().numpy()
                    clss = obj_res.boxes.cls.cpu().numpy().astype(int)
                    confs = obj_res.boxes.conf.cpu().numpy()
                    for box, cls_id, cf in zip(xyxy, clss, confs):
                        bt = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                        if cls_id in BAG_CLASSES:
                            last_bags.append((bt, BAG_CLASSES[cls_id], float(cf)))
                        elif cls_id in HANDHELD_CLASSES:
                            last_handheld.append((bt, HANDHELD_CLASSES[cls_id], float(cf)))

           
            pose_res = self.pose_model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=self.person_conf,
                imgsz=self.imgsz,
                verbose=False,
            )[0]

            persons: list[PersonDetection] = []
            if pose_res.boxes is not None and pose_res.keypoints is not None and len(pose_res.boxes) > 0:
                pboxes = pose_res.boxes.xyxy.cpu().numpy()
                pconfs = pose_res.boxes.conf.cpu().numpy()
                pids = (
                    pose_res.boxes.id.cpu().numpy().astype(int)
                    if pose_res.boxes.id is not None
                    else np.arange(len(pboxes))
                )
                kps_xy = pose_res.keypoints.xy.cpu().numpy()
                kps_cf = pose_res.keypoints.conf.cpu().numpy()

                for i in range(len(pboxes)):
                    pbox = (float(pboxes[i][0]), float(pboxes[i][1]), float(pboxes[i][2]), float(pboxes[i][3]))
                    kps = np.column_stack([kps_xy[i], kps_cf[i]])  # (17, 3)

                   
                    assoc_bag, assoc_bag_cf = None, 0.0
                    for b_box, _, b_cf in last_bags:
                        bcx, bcy = (b_box[0] + b_box[2]) / 2.0, (b_box[1] + b_box[3]) / 2.0
                        if _iou(pbox, b_box) > 0.02 or (pbox[0] - 50 <= bcx <= pbox[2] + 50 and pbox[1] <= bcy <= pbox[3]):
                            if b_cf > assoc_bag_cf:
                                assoc_bag, assoc_bag_cf = b_box, b_cf

                    
                    hh_label, hh_conf = None, 0.0
                    wrists = [(float(kps[j, 0]), float(kps[j, 1])) for j in (9, 10) if kps[j, 2] >= 0.25]
                    for ob_box, ob_name, ob_cf in last_handheld:
                        ocx, ocy = (ob_box[0] + ob_box[2]) / 2.0, (ob_box[1] + ob_box[3]) / 2.0
                        for wx, wy in wrists:
                            if np.hypot(ocx - wx, ocy - wy) <= 70.0 and ob_cf > hh_conf:
                                hh_label, hh_conf = ob_name, ob_cf

                    persons.append(
                        PersonDetection(
                            track_id=int(pids[i]),
                            bbox=pbox,
                            conf=float(pconfs[i]),
                            keypoints=kps,
                            assoc_bag_bbox=assoc_bag,
                            assoc_bag_conf=assoc_bag_cf,
                            handheld_label=hh_label,
                            handheld_conf=hh_conf,
                        )
                    )

            all_detections.append(
                FrameDetections(
                    frame_idx=frame_idx,
                    time_sec=t_sec,
                    frame_shape=(height, width),
                    persons=persons,
                    bags=list(last_bags),
                )
            )
            frame_idx += 1

        cap.release()
        meta = {
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "total_frames": total_frames,
            "duration_sec": round(total_frames / fps, 2) if fps > 0 else 0.0,
        }
        return all_detections, meta
