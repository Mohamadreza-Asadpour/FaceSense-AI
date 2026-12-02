"""Face embedding (FaceNet) + cosine-similarity verification."""
from __future__ import annotations

import numpy as np

from config import settings


class FaceEmbedder:
    def __init__(self, model_name: str = "Facenet", detector_backend: str = "retinaface"):
        self.model_name = model_name
        self.detector_backend = detector_backend

    def embed_all(self, image_rgb) -> list[np.ndarray]:
        """FaceNet 128-D descriptors for every face in the image."""
        from deepface import DeepFace

        try:
            reps = DeepFace.represent(
                image_rgb, model_name=self.model_name,
                detector_backend=self.detector_backend, enforce_detection=False,
            )
        except ValueError:  # no face found
            return []
        return [np.asarray(r["embedding"], dtype=np.float32) for r in reps]

    @staticmethod
    def cosine(a, b) -> float:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom else 0.0

    def compare(self, image1, image2) -> dict:
        """Embed both images (dominant face) and verify identity."""
        ea, eb = self.embed_all(image1), self.embed_all(image2)
        if not ea:
            raise ValueError("No face detected in image 1.")
        if not eb:
            raise ValueError("No face detected in image 2.")
        a, b = ea[0], eb[0]
        sim = self.cosine(a, b)
        dist = float(np.linalg.norm(a - b))
        return {
            "similarity": sim,
            "distance": dist,
            "same_person": sim >= settings.cosine_threshold,
            "threshold": settings.cosine_threshold,
            "model": self.model_name,
        }