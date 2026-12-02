"""FaceSense AI — FastAPI backend.

Endpoints
---------
GET  /health             service + model status
POST /detect-face        bounding boxes + confidence per face
POST /analyze-emotion    FER-2013 emotion probabilities
POST /estimate-age       age estimation (+ range note)
POST /compare-faces      FaceNet embedding cosine similarity
POST /analyze            composite: detection + attributes + embeddings
POST /warmup             pre-load model weights (optional)

Run:  uvicorn main:app --reload   (from the backend/ directory)
"""
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from starlette.concurrency import run_in_threadpool

from config import settings
from models import (AttributeAnalyzer, DetectedFace, EMOTION_KEY_MAP, FaceDetector,
                    FaceEmbedder, normalize_scores)
from utils.imaging import bgr_to_rgb, decode_upload
from utils.schemas import (AgeResponse, AnalyzeResponse, Box, CompareResponse,
                           DetectFaceResponse, EmotionResponse, FaceInfo, GenderResponse,
                           HealthResponse, Step)

DESCRIPTION = """
Intelligent face analysis API — detection (RetinaFace / MTCNN / Haar),
emotion recognition (FER-2013), age & gender estimation, and identity
verification through FaceNet 128-D embeddings with cosine similarity.
"""

app = FastAPI(title="FaceSense AI", description=DESCRIPTION, version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = FaceDetector(settings.detector_backend)
analyzer = AttributeAnalyzer(settings.detector_backend)
embedder = FaceEmbedder(settings.embedding_model, settings.detector_backend)


# --------------------------------------------------------------------------- helpers
def _gender(attr: dict):
    """Robust gender extraction across DeepFace versions."""
    dominant = attr.get("dominant_gender")
    g, conf = attr.get("gender"), None
    if isinstance(g, dict) and dominant:
        key = {"Male": "Man", "Female": "Woman"}.get(dominant, dominant)
        conf = g.get(key, g.get(dominant))
        if conf is None:
            try:
                conf = max(g.values())
            except ValueError:
                conf = None
    if conf is not None:
        v = float(conf)
        conf = round(v / 100.0, 4) if v > 1.5 else round(v, 4)
    return dominant, conf


def _face_info(idx: int, face: DetectedFace, attr: dict | None, embedding=None) -> FaceInfo:
    attr = attr or {}
    scores = normalize_scores(attr.get("emotion"))
    dominant = attr.get("dominant_emotion")
    dom = EMOTION_KEY_MAP.get(dominant, dominant) if dominant else None
    age = attr.get("age")
    age = int(round(age)) if age is not None else None
    gender, gconf = _gender(attr)
    return FaceInfo(
        id=idx,
        box=Box(x=face.x, y=face.y, w=face.w, h=face.h),
        confidence=round(float(face.confidence), 4),
        emotion=dom,
        emotion_confidence=scores.get(dom) if dom else None,
        emotion_scores=scores or None,
        age=age,
        age_range=f"{max(0, age - 4)}–{age + 4} yrs" if age is not None else None,
        gender=gender,
        gender_confidence=gconf,
        embedding=embedding,
    )


def _build_faces(faces, attrs, embeddings=None) -> list[FaceInfo]:
    infos = []
    for i, f in enumerate(faces):
        attr = attrs[i] if i < len(attrs) else None
        emb = None
        if embeddings:
            if len(embeddings) == len(faces):
                emb = [round(float(v), 5) for v in embeddings[i]]
            elif i == 0:
                emb = [round(float(v), 5) for v in embeddings[0]]
        infos.append(_face_info(i + 1, f, attr, emb))
    return infos


def _raw_to_faces(raw) -> list[DetectedFace]:
    """DetectedFace list straight from a DeepFace.analyze result."""
    out = []
    for r in raw:
        reg = r.get("region", {})
        conf = r.get("face_confidence", 0.99)
        out.append(DetectedFace(int(reg.get("x", 0)), int(reg.get("y", 0)),
                                int(reg.get("w", 0)), int(reg.get("h", 0)), float(conf)))
    return out


# --------------------------------------------------------------------------- routes
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    return HealthResponse(status="online", detector=settings.detector_backend,
                          embedding_model=settings.embedding_model,
                          cosine_threshold=settings.cosine_threshold, version=app.version)


@app.post("/warmup", tags=["system"])
def warmup():
    """Force model weight loading so the first real request is fast."""
    import numpy as np
    t0 = time.perf_counter()
    dummy = np.zeros((96, 96, 3), dtype=np.uint8)
    detector.detect(dummy)
    analyzer.analyze(dummy)
    embedder.embed_all(dummy)
    return {"status": "warmed", "ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.post("/detect-face", response_model=DetectFaceResponse, tags=["analysis"])
async def detect_face(image: UploadFile = File(..., description="Image with one or more faces")):
    """Detect all faces and return bounding boxes with confidence scores."""
    t0 = time.perf_counter()
    img = bgr_to_rgb(await decode_upload(image))
    faces = await run_in_threadpool(detector.detect, img)
    return DetectFaceResponse(
        faces_detected=len(faces),
        faces=_build_faces(faces, [None] * len(faces)),
        detector=settings.detector_backend,
        processing_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


@app.post("/analyze-emotion", response_model=EmotionResponse, tags=["analysis"])
async def analyze_emotion(image: UploadFile = File(...)):
    """FER-2013 CNN emotion recognition — dominant emotion + all probabilities."""
    t0 = time.perf_counter()
    img = bgr_to_rgb(await decode_upload(image))
    raw = await run_in_threadpool(analyzer.analyze, img, ("emotion",))
    if not raw:
        raise HTTPException(status_code=400, detail="No face detected in the provided image.")
    faces = _raw_to_faces(raw)
    return EmotionResponse(faces_detected=len(faces), faces=_build_faces(faces, raw),
                           processing_ms=round((time.perf_counter() - t0) * 1000, 1))


@app.post("/estimate-age", response_model=AgeResponse, tags=["analysis"])
async def estimate_age(image: UploadFile = File(...)):
    """CNN age estimation. Note: an estimation with several years of error."""
    t0 = time.perf_counter()
    img = bgr_to_rgb(await decode_upload(image))
    raw = await run_in_threadpool(analyzer.analyze, img, ("age",))
    if not raw:
        raise HTTPException(status_code=400, detail="No face detected in the provided image.")
    faces = _raw_to_faces(raw)
    return AgeResponse(faces_detected=len(faces), faces=_build_faces(faces, raw),
                       processing_ms=round((time.perf_counter() - t0) * 1000, 1))


@app.post("/compare-faces", response_model=CompareResponse, tags=["analysis"])
async def compare_faces(
    image1: UploadFile = File(..., description="First face image"),
    image2: UploadFile = File(..., description="Second face image"),
):
    """FaceNet embeddings + cosine similarity -> Same / Different Person."""
    t0 = time.perf_counter()
    img1 = bgr_to_rgb(await decode_upload(image1))
    img2 = bgr_to_rgb(await decode_upload(image2))
    try:
        result = await run_in_threadpool(embedder.compare, img1, img2)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return CompareResponse(
        similarity=round(result["similarity"], 4),
        similarity_percent=round(result["similarity"] * 100, 1),
        distance=round(result["distance"], 4),
        threshold=result["threshold"],
        result="Same Person" if result["same_person"] else "Different Person",
        model=result["model"],
        processing_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


@app.post("/analyze", response_model=AnalyzeResponse, tags=["analysis"],
          summary="Full pipeline: detection + emotion + age + gender + embeddings")
async def analyze(image: UploadFile = File(...)):
    """Composite endpoint — one request returns everything, with per-step timings."""
    t_start = time.perf_counter()

    t = time.perf_counter()
    img = bgr_to_rgb(await decode_upload(image))
    ms_decode = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    faces = await run_in_threadpool(detector.detect, img)
    ms_detect = (time.perf_counter() - t) * 1000
    if not faces:
        raise HTTPException(status_code=400, detail="No face detected in the provided image.")

    t = time.perf_counter()
    attrs = await run_in_threadpool(analyzer.analyze, img)
    ms_attr = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    embeddings = await run_in_threadpool(embedder.embed_all, img)
    ms_emb = (time.perf_counter() - t) * 1000

    infos = _build_faces(faces, attrs, embeddings)
    first = infos[0]
    return AnalyzeResponse(
        faces_detected=len(infos),
        emotion=first.emotion,
        age=first.age,
        gender=first.gender,
        confidence=first.emotion_confidence,
        faces=infos,
        steps=[
            Step(name="decode", ms=round(ms_decode, 1)),
            Step(name="detection", ms=round(ms_detect, 1)),
            Step(name="attributes", ms=round(ms_attr, 1)),
            Step(name="embedding", ms=round(ms_emb, 1)),
        ],
        processing_ms=round((time.perf_counter() - t_start) * 1000, 1),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)