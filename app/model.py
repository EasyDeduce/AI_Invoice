"""Model construction, loading, and inference helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from app.config import MODEL_PATH
from app.preprocessing import clean_text_batch


def build_pipeline() -> Pipeline:
    """Create the invoice category classifier pipeline."""
    return Pipeline(
        steps=[
            ("cleaner", FunctionTransformer(clean_text_batch, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=1,
                    max_features=6000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=10.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


@dataclass(frozen=True)
class Prediction:
    category: str
    confidence: float | None
    top_predictions: list[dict[str, float | str]]


class InvoiceClassifier:
    """Loads the trained sklearn pipeline and exposes prediction methods."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self.pipeline: Pipeline | None = None
        self.metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    @property
    def categories(self) -> list[str]:
        if "categories" in self.metadata:
            return list(self.metadata["categories"])
        if self.pipeline is None:
            return []
        classifier = self.pipeline.named_steps["classifier"]
        return [str(label) for label in classifier.classes_]

    def load(self, force: bool = False) -> None:
        if self.pipeline is not None and not force:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {self.model_path}. "
                "Run `python scripts/train_model.py` first."
            )

        bundle = joblib.load(self.model_path)
        if isinstance(bundle, dict) and "pipeline" in bundle:
            self.pipeline = bundle["pipeline"]
            self.metadata = {key: value for key, value in bundle.items() if key != "pipeline"}
        else:
            self.pipeline = bundle
            self.metadata = {}

    def predict(self, text: str) -> Prediction:
        if self.pipeline is None:
            self.load()

        assert self.pipeline is not None
        category = str(self.pipeline.predict([text])[0])
        confidence: float | None = None
        top_predictions: list[dict[str, float | str]] = []

        if hasattr(self.pipeline, "predict_proba"):
            probabilities = self.pipeline.predict_proba([text])[0]
            classes = self.pipeline.named_steps["classifier"].classes_
            ranked_indexes = probabilities.argsort()[::-1]
            for index in ranked_indexes[:3]:
                top_predictions.append(
                    {
                        "category": str(classes[index]),
                        "confidence": round(float(probabilities[index]), 4),
                    }
                )
            confidence = float(top_predictions[0]["confidence"]) if top_predictions else None

        return Prediction(
            category=category,
            confidence=confidence,
            top_predictions=top_predictions,
        )
