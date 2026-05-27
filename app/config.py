"""Shared configuration for paths and model metadata."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
ARTIFACT_DIR = ROOT_DIR / "artifacts"

TRAINING_DATA_PATH = Path(
    os.getenv("INVOICE_TRAINING_DATA", str(DATA_DIR / "training_data.csv"))
)
MODEL_PATH = Path(
    os.getenv("INVOICE_MODEL_PATH", str(ARTIFACT_DIR / "invoice_classifier.joblib"))
)
MODEL_VERSION = os.getenv("INVOICE_MODEL_VERSION", "tfidf-logreg-v1")

