"""Pydantic request and response schemas for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Raw invoice or expense text to classify.",
        examples=["AWS monthly cloud hosting bill"],
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class TopPrediction(BaseModel):
    category: str
    confidence: float


class PredictionResponse(BaseModel):
    category: str
    confidence: float | None = None
    top_predictions: list[TopPrediction] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    categories: list[str] = Field(default_factory=list)

