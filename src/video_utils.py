"""Video metadata reading and lightweight camera health checks."""

from pathlib import Path
import cv2
import numpy as np


def list_videos(data_dir: str | Path) -> list[Path]:
    """Recursively find all video files in a directory."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Video directory not found: {root}")
    exts = ("*.mp4", "*.avi", "*.mov", "*.mkv")
    files: list[Path] = []
    for ext in exts:
        files.extend(root.rglob(ext))
    return sorted(files)


def get_video_info(video_path: str | Path) -> dict:
    """Return basic metadata (FPS, resolution, frame count, duration)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    return {
        "clip_id": Path(video_path).stem,
        "path": str(video_path),
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_sec": round(total_frames / fps, 2) if fps > 0 else 0.0,
    }


def check_frame_quality(
    frame: np.ndarray,
    min_sharpness: float = 100.0,
    min_brightness: float = 40.0,
) -> dict:
    """Measure edge sharpness (Laplacian variance) and brightness (0-255)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    return {
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "is_blurry": sharpness < min_sharpness,
        "is_dark": brightness < min_brightness,
    }


def check_video_health(
    video_path: str | Path,
    sample_count: int = 10,
    min_sharpness: float = 100.0,
    min_brightness: float = 40.0,
) -> dict:
    """Sample frames evenly across a clip and report camera health."""
    info = get_video_info(video_path)
    cap = cv2.VideoCapture(str(video_path))
    indices = np.linspace(0, max(info["total_frames"] - 1, 0), sample_count, dtype=int)

    sharps, brights = [], []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        q = check_frame_quality(frame, min_sharpness, min_brightness)
        sharps.append(q["sharpness"])
        brights.append(q["brightness"])
    cap.release()

    avg_sharp = float(np.mean(sharps)) if sharps else 0.0
    avg_bright = float(np.mean(brights)) if brights else 0.0
    status = "BLURRY" if avg_sharp < min_sharpness else "DARK" if avg_bright < min_brightness else "OK"

    return {
        **info,
        "avg_sharpness": round(avg_sharp, 2),
        "avg_brightness": round(avg_bright, 2),
        "status": status,
    }


if __name__ == "__main__":
    vids = list_videos(Path(__file__).resolve().parents[1] / "videos")
    print(f"Found {len(vids)} videos")
    for vp in vids[:10]:
        h = check_video_health(vp)
        print(
            f"{h['clip_id']:25s} | {h['width']}x{h['height']} | "
            f"{h['duration_sec']:4.1f}s | sharp={h['avg_sharpness']:7.1f} | "
            f"bright={h['avg_brightness']:5.1f} | {h['status']}"
        )
