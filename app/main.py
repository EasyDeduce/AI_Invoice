"""FastAPI application for invoice expense classification."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.model import InvoiceClassifier
from app.schemas import HealthResponse, PredictionRequest, PredictionResponse

classifier = InvoiceClassifier()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        classifier.load()
    except FileNotFoundError:
        # The API can still start so /health can explain the missing training step.
        pass
    yield


app = FastAPI(
    title="Invoice Expense Classification API",
    description="Classifies invoice text into expense categories using TF-IDF and Logistic Regression.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if classifier.is_loaded else "model_missing",
        model_loaded=classifier.is_loaded,
        model_path=str(classifier.model_path),
        categories=classifier.categories,
    )


@app.get("/categories", response_model=list[str])
def categories() -> list[str]:
    if not classifier.is_loaded:
        try:
            classifier.load()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return classifier.categories


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    try:
        prediction = classifier.predict(payload.text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return PredictionResponse(
        category=prediction.category,
        confidence=prediction.confidence,
        top_predictions=prediction.top_predictions,
    )

