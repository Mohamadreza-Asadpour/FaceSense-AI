"""Central configuration for the FaceSense AI backend."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Detection backend: "retinaface" (default) | "mtcnn" | "ssd" | "opencv" (Haar)
    # RetinaFace has the strongest accuracy/recall of DeepFace's built-in detectors,
    # which is why it stays the default for detection, attributes AND embeddings.
    detector_backend: str = "retinaface"
    # Embedding model: "Facenet" | "Facenet512" | "VGG-Face" | "ArcFace" ...
    # Facenet512 (512-D) is materially more accurate than the original 128-D
    # Facenet for face-verification tasks, at a small extra inference cost.
    embedding_model: str = "Facenet512"
    # Cosine similarity >= threshold -> "Same Person".
    # 0.30 is DeepFace's documented verification threshold for Facenet512 cosine
    # distance (lower than Facenet's 0.40 because the larger embedding space
    # naturally produces smaller pairwise distances).
    cosine_threshold: float = 0.30
    max_upload_mb: int = 10
    allowed_extensions: tuple = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    cors_origins: tuple = ("*",)


settings = Settings()