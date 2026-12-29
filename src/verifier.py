"""Stage 2: Pluggable verifier interface (CLIP local | Gemini API | Cosmos Reason 2 endpoint)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CONCEAL_PROMPTS = [
    "a retail surveillance view of a person stuffing or hiding a product inside their open jacket or shirt",
    "a retail surveillance view of a person pushing a small item into their front hoodie pouch or pocket",
    "a retail surveillance view of a person putting store merchandise inside their own tote bag or shoulder bag",
]
CONCEAL_LABELS = ["jacket_zone", "pocket_zone", "bag_zone"]

NORMAL_PROMPTS = [
    "a retail surveillance view of a shopper reaching out to place a product back onto a store shelf or rack",
    "a retail surveillance view of a shopper setting a product box back down onto a display table or counter",
    "a retail surveillance view of a shopper standing and visibly holding a product to inspect or read it",
]

POST_CONCEAL_PROMPTS = [
    "a shopper adjusting their closed jacket, hoodie, or bag strap with empty hands after hiding something",
    "a shopper standing with empty hands near their chest or waist with no product visible on the shelf",
]
POST_NORMAL_PROMPTS = [
    "a shopper pulling empty hands back away from a shelf or table where a product has just been placed down",
    "a shopper turning and walking away from a store rack after returning an item to the display",
]


def _square_person_crop(
    frame_rgb: np.ndarray,
    bbox: tuple[float, float, float, float] | None,
    pad: float = 0.22,
) -> Image.Image:
    """Crop a padded square around the tracked shopper so CLIP doesn't squash them."""
    h, w = frame_rgb.shape[:2]
    if bbox is None:
        return Image.fromarray(frame_rgb)
    x1, y1, x2, y2 = bbox
    side = max(max(1.0, x2 - x1), max(1.0, y2 - y1)) * (1.0 + pad)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    sx1, sy1 = int(max(0, round(cx - side / 2.0))), int(max(0, round(cy - side / 2.0)))
    sx2, sy2 = int(min(w, round(cx + side / 2.0))), int(min(h, round(cy + side / 2.0)))
    crop = frame_rgb[sy1:sy2, sx1:sx2]
    if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
        return Image.fromarray(frame_rgb)
    ch, cw = crop.shape[:2]
    if ch != cw:
        s = max(ch, cw)
        canvas = np.full((s, s, 3), 127, dtype=np.uint8)
        canvas[(s - ch) // 2 : (s - ch) // 2 + ch, (s - cw) // 2 : (s - cw) // 2 + cw] = crop
        crop = canvas
    return Image.fromarray(crop)


class ClipVerifier:
    """Fast local OpenAI CLIP ViT-B/32 verifier running on Apple MPS or CPU."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", sample_interval_sec: float = 0.40) -> None:
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.sample_interval_sec = sample_interval_sec

    def verify(
        self,
        video_path: str | Path,
        bbox_by_frame: dict[int, tuple[float, float, float, float]],
    ) -> dict[str, Any]:
        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(fps * self.sample_interval_sec)))

        crops, times, fracs = [], [], []
        for idx in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            crops.append(_square_person_crop(rgb, bbox_by_frame.get(idx)))
            times.append(idx / fps)
            fracs.append(idx / max(total - 1, 1))
        cap.release()

        if not crops:
            return {"verifier_score": 0.0, "zone": "unknown", "peak_time_sec": 0.0, "reasoning": "no frames extracted"}

        with torch.no_grad():
            inp = self.processor(text=CONCEAL_PROMPTS + NORMAL_PROMPTS, images=crops, return_tensors="pt", padding=True)
            inp = {k: v.to(self.device) for k, v in inp.items()}
            probs = self.model(**inp).logits_per_image.softmax(dim=1).cpu().numpy()

        p_conceal = probs[:, :3].sum(axis=1)
        p_normal = probs[:, 3:].sum(axis=1)

        trans_idx = np.where(np.array([0.12 <= f <= 0.88 for f in fracs]))[0]
        if len(trans_idx) == 0:
            trans_idx = np.arange(len(crops))

        top_k = min(3, len(trans_idx))
        top_c_idx = trans_idx[np.argsort(p_conceal[trans_idx])[-top_k:]]
        conceal_mean = float(np.mean(p_conceal[trans_idx]))
        conceal_peak = float(np.mean(p_conceal[top_c_idx]))
        normal_mean = float(np.mean(p_normal[trans_idx]))
        peak_time = round(times[int(trans_idx[int(np.argmax(p_conceal[trans_idx]))])], 2)
        clip_zone = CONCEAL_LABELS[int(np.argmax(probs[top_c_idx, :3].mean(axis=0)))]

        # Post-action empty-hands resolution check (final 35%)
        post_idx = [i for i, f in enumerate(fracs) if f >= 0.65] or [len(crops) - 1]
        with torch.no_grad():
            pinp = self.processor(
                text=POST_CONCEAL_PROMPTS + POST_NORMAL_PROMPTS,
                images=[crops[i] for i in post_idx],
                return_tensors="pt",
                padding=True,
            )
            pinp = {k: v.to(self.device) for k, v in pinp.items()}
            p_probs = self.model(**pinp).logits_per_image.softmax(dim=1).cpu().numpy()
        post_conceal = float(np.mean(p_probs[:, :2].sum(axis=1)))

        score = float(np.clip(0.50 * conceal_mean + 0.25 * conceal_peak + 0.25 * post_conceal, 0.0, 1.0))
        return {
            "backend": "clip",
            "verifier_score": round(score, 4),
            "zone": clip_zone,
            "peak_time_sec": peak_time,
            "conceal_mean": round(conceal_mean, 4),
            "conceal_peak": round(conceal_peak, 4),
            "normal_mean": round(normal_mean, 4),
            "post_conceal": round(post_conceal, 4),
            "reasoning": (
                f"CLIP ({len(crops)} crops): conceal_mean={conceal_mean:.3f}, "
                f"peak={conceal_peak:.3f}@{peak_time:.2f}s, post={post_conceal:.3f}, normal={normal_mean:.3f}"
            ),
        }


def build_verifier(cfg: dict[str, Any]):
    """Factory function: swap backend in configs/default.yaml without changing Stage 1."""
    backend = cfg["verifier"]["backend"].lower()
    if backend == "clip":
        return ClipVerifier(
            model_name=cfg["verifier"]["clip_model"],
            sample_interval_sec=cfg["verifier"]["sample_interval_sec"],
        )
    if backend == "gemini":
        raise NotImplementedError("Gemini VLM adapter ready to wire next once you add GEMINI_API_KEY.")
    if backend == "cosmos":
        raise NotImplementedError("Cosmos Reason 2 cloud/Colab adapter ready to wire next via verifier.cosmos_endpoint.")
    raise ValueError(f"Unknown verifier backend: {backend}")
