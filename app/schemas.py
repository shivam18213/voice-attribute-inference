from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

GenderLabel = Literal["male", "female", "unknown"]
AgeBracketLabel = Literal["18-30", "31-45", "46-60", "60+", "unknown"]
AudioQuality = Literal["good", "degraded", "insufficient"]


class GenderPrediction(BaseModel):
    prediction: GenderLabel
    confidence: float = Field(ge=0.0, le=1.0)


class AgeBracketPrediction(BaseModel):
    prediction: AgeBracketLabel
    confidence: float = Field(ge=0.0, le=1.0)


class AnalyzeResponse(BaseModel):
    contact_id: str
    gender: GenderPrediction
    age_bracket: AgeBracketPrediction
    processing_ms: int
    audio_quality: AudioQuality
