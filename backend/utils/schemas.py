"""Pydantic response models — the API contract shared with the frontend."""
from typing import List, Optional

from pydantic import BaseModel, Field


class Box(BaseModel):
    x: int
    y: int
    w: int
    h: int


class FaceInfo(BaseModel):
    id: int
    box: Box
    confidence: float = Field(..., description="Detector confidence, 0-1")
    emotion: Optional[str] = None
    emotion_confidence: Optional[float] = Field(None, description="Dominant emotion probability, 0-1")
    emotion_scores: Optional[dict] = Field(None, description="All 7 emotion probabilities, 0-1")
    age: Optional[int] = None
    age_range: Optional[str] = None
    gender: Optional[str] = None
    gender_confidence: Optional[float] = None
    embedding: Optional[List[float]] = Field(None, description="FaceNet 128-D descriptor")


class Step(BaseModel):
    name: str
    ms: float


class DetectFaceResponse(BaseModel):
    faces_detected: int
    faces: List[FaceInfo]
    detector: str
    processing_ms: float


class EmotionResponse(BaseModel):
    faces_detected: int
    faces: List[FaceInfo]
    processing_ms: float


class AgeResponse(BaseModel):
    faces_detected: int
    faces: List[FaceInfo]
    note: str = "Age is an estimation — deep models typically vary by ±4 years or more."
    processing_ms: float


class GenderResponse(BaseModel):
    faces_detected: int
    faces: List[FaceInfo]
    processing_ms: float


class CompareResponse(BaseModel):
    similarity: float
    similarity_percent: float
    distance: float
    threshold: float
    result: str          # "Same Person" | "Different Person"
    model: str
    processing_ms: float


class AnalyzeResponse(BaseModel):
    faces_detected: int
    emotion: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    confidence: Optional[float] = None
    faces: List[FaceInfo]
    steps: List[Step]
    processing_ms: float


class HealthResponse(BaseModel):
    status: str
    detector: str
    embedding_model: str
    cosine_threshold: float
    version: str