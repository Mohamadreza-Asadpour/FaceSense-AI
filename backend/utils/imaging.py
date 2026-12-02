"""Image ingestion: validation + decoding of uploaded files."""
import os

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile

from config import settings


async def decode_upload(file: UploadFile) -> np.ndarray:
    """Validate and decode an uploaded image into a BGR ndarray."""
    name = file.filename or ""
    ext = os.path.splitext(name)[1].lower()
    if ext and ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported type '{ext}'. Allowed: {', '.join(settings.allowed_extensions)}",
        )
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Image exceeds the {settings.max_upload_mb} MB limit.")

    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)  # BGR
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode the uploaded file as an image.")
    return img


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """DeepFace / RetinaFace / MTCNN all expect RGB arrays."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else img