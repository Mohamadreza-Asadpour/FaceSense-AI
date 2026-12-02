"""Facial attribute models — emotion (FER-2013 CNN), age & gender (IMDB-WIKI CNNs).

All nets are invoked through DeepFace. DeepFace reports emotion/gender scores
on a 0-100 scale; this module normalises them to 0-1 so the API contract is
engine-agnostic (the browser engine uses the same 0-1 convention).
"""
from __future__ import annotations

from models.detection import DetectedFace, iou

# DeepFace key -> canonical key (shared with the frontend)
EMOTION_KEY_MAP = {
    "angry": "angry", "disgust": "disgusted", "fear": "fearful",
    "happy": "happy", "sad": "sad", "surprise": "surprised", "neutral": "neutral",
}

DEFAULT_ACTIONS = ("emotion", "age", "gender")


def _frac(v) -> float | None:
    """Normalise DeepFace's 0-100 scores to 0-1 probabilities."""
    if v is None:
        return None
    v = float(v)
    return round(v / 100.0, 4) if v > 1.5 else round(v, 4)


def normalize_scores(scores: dict | None) -> dict:
    return {
        EMOTION_KEY_MAP.get(k, k): _frac(v)
        for k, v in (scores or {}).items()
        if _frac(v) is not None
    }


class AttributeAnalyzer:
    def __init__(self, backend: str = "retinaface"):
        self.backend = backend

    def analyze(self, image_rgb, actions=DEFAULT_ACTIONS, faces: list[DetectedFace] | None = None):
        """Run the attribute nets.

        When `faces` (list[DetectedFace]) is provided, raw results are aligned
        to those boxes by IoU — the returned list matches the input order and
        may contain None for faces the attribute pass missed.
        """
        from deepface import DeepFace

        raw = DeepFace.analyze(
            image_rgb, actions=list(actions), detector_backend=self.backend,
            enforce_detection=False, silent=True,
        )
        if isinstance(raw, dict):  # single-face dict in some versions
            raw = [raw]
        if faces is None:
            return raw

        aligned: list = [None] * len(faces)
        for r in raw:
            reg = r.get("region", {})
            best, best_v = None, 0.2
            for i, f in enumerate(faces):
                v = iou((f.x, f.y, f.w, f.h),
                        (reg.get("x", -1), reg.get("y", -1), reg.get("w", 0), reg.get("h", 0)))
                if v > best_v:
                    best_v, best = v, i
            if best is not None:
                aligned[best] = r
        return aligned