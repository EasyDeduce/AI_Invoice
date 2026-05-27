"""Train and save the invoice expense classification model."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from app.config import MODEL_PATH, MODEL_VERSION, TRAINING_DATA_PATH
from app.model import build_pipeline


def load_training_data(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    required_columns = {"text", "category"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Training data is missing required column(s): {missing}")

    df = df[["text", "category"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["category"] != "")]

    if df["category"].nunique() < 2:
        raise ValueError("Training data must contain at least two categories.")
    return df


def _can_stratify(labels: pd.Series) -> bool:
    return labels.value_counts().min() >= 2


def train(
    data_path: Path = TRAINING_DATA_PATH,
    model_path: Path = MODEL_PATH,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    df = load_training_data(Path(data_path))
    stratify = df["category"] if _can_stratify(df["category"]) else None

    x_train, x_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    evaluation_pipeline = build_pipeline()
    evaluation_pipeline.fit(x_train, y_train)
    y_pred = evaluation_pipeline.predict(x_test)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "classification_report": classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0,
        ),
        "test_rows": int(len(x_test)),
    }

    final_pipeline = build_pipeline()
    final_pipeline.fit(df["text"], df["category"])

    bundle: dict[str, Any] = {
        "pipeline": final_pipeline,
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_rows": int(len(df)),
        "categories": sorted(df["category"].unique().tolist()),
        "metrics": metrics,
    }

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return {
        "model_path": str(model_path),
        "model_version": MODEL_VERSION,
        "training_rows": bundle["training_rows"],
        "categories": bundle["categories"],
        "metrics": metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the invoice expense classifier and save the model artifact."
    )
    parser.add_argument("--data", type=Path, default=TRAINING_DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train(
        data_path=args.data,
        model_path=args.model,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

