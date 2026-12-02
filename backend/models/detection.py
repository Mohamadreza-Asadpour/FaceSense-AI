"""Face detection with pluggable backends.

Primary backends (via DeepFace): "retinaface" (default), "mtcnn", "ssd".
Fallback backend "opencv": pure OpenCV Haar cascade — zero extra downloads,
useful in constrained environments. Haar confidence is derived from the
cascade's level weights passed through a sigmoid.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2


@dataclass
class DetectedFace:
    x: int
    y: int
    w: int
    h: int
    confidence: float


def iou(a, b) -> float:
    """Intersection-over-union between two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class FaceDetector:
    def __init__(self, backend: str = "retinaface"):
        self.backend = backend
        self._haar: cv2.CascadeClassifier | None = None

    def detect(self, image_rgb) -> list[DetectedFace]:
        faces = self._detect_haar(image_rgb) if self.backend == "opencv" else self._detect_deepface(image_rgb)
        # Drop spurious low-confidence boxes (rare with RetinaFace, more common
        # with the lighter SSD/MTCNN/Haar backends on cluttered backgrounds).
        return [f for f in faces if f.confidence >= 0.5]

    # -- DeepFace backends (RetinaFace / MTCNN / SSD) -----------------------
    def _detect_deepface(self, image_rgb) -> list[DetectedFace]:
        from deepface import DeepFace  # lazy import: heavy

        results = DeepFace.extract_faces(
            image_rgb, detector_backend=self.backend, enforce_detection=False
        )
        faces = []
        for r in results:
            region = r.get("region", {})
            faces.append(
                DetectedFace(
                    int(region.get("x", 0)),
                    int(region.get("y", 0)),
                    int(region.get("w", 0)),
                    int(region.get("h", 0)),
                    float(r.get("confidence", 0.0)),
                )
            )
        return faces

    # -- OpenCV Haar fallback ------------------------------------------------
    def _detect_haar(self, image_rgb) -> list[DetectedFace]:
        if self._haar is None:
            self._haar = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        rects, _, weights = self._haar.detectMultiScale3(
            gray, scaleFactor=1.12, minNeighbors=5, outputRejectLevels=True,
            minSize=(48, 48),
        )
        return [
            DetectedFace(int(x), int(y), int(w), int(h), _sigmoid(float(wt)))
            for (x, y, w, h), wt in zip(rects, weights or [])
        ]