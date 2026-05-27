# Invoice Expense Classification API

This project is a small machine learning API that classifies invoice or expense text into a business expense category.

The assignment requirement is to expose `POST /predict`, accept raw invoice text, and return a predicted category. This implementation also includes a confidence score, a training script, sample training data, unit tests, Docker support, and Windows setup documentation.

## Supported Categories

- Logistics
- Office Supplies
- Cloud/Software
- Utilities
- Travel
- Inventory

## Tech Stack

- Python 3.11
- FastAPI for the HTTP API
- scikit-learn for the ML pipeline
- TF-IDF text features using character n-grams
- Logistic Regression classifier
- pandas for loading CSV training data
- joblib for saving and loading the trained model
- pytest for tests
- Docker for containerized execution

## Project Structure

```text
AI_INVOICE/
├── app/
│   ├── config.py             # Shared paths and environment variable settings
│   ├── main.py               # FastAPI app and API endpoints
│   ├── model.py              # ML pipeline creation, model loading, prediction logic
│   ├── preprocessing.py      # Text normalization used by training and inference
│   └── schemas.py            # Pydantic request/response models
├── artifacts/
│   └── .gitkeep              # Trained model output directory
├── data/
│   └── training_data.csv     # Sample invoice training data
├── scripts/
│   └── train_model.py        # Model training CLI
├── tests/
│   ├── test_api.py
│   └── test_preprocessing.py
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── WINDOWS_SETUP.md
└── VIDEO_WALKTHROUGH.md
```

## ML Approach

The model is intentionally simple and explainable for an assessment project.

1. Input text is normalized using `app/preprocessing.py`.
2. The cleaned text is converted into TF-IDF character n-gram features.
3. A Logistic Regression classifier predicts one of the supported categories.
4. The API returns the top predicted category and confidence score from `predict_proba`.

### Preprocessing

The preprocessing step:

- Converts text to lowercase
- Removes URLs
- Removes punctuation and symbols
- Normalizes repeated whitespace

Example:

```text
"AWS monthly CLOUD hosting bill #INV-1001"
```

becomes:

```text
"aws monthly cloud hosting bill inv 1001"
```

### Model Pipeline

The sklearn pipeline is defined in `app/model.py`:

```text
FunctionTransformer(clean_text_batch)
→ TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True)
→ LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000)
```

The trained artifact is saved by default at:

```text
artifacts/invoice_classifier.joblib
```

The artifact contains:

- Trained sklearn pipeline
- Model version
- Training timestamp
- Training row count
- Category list
- Evaluation metrics

## Data Format

Training data is stored in `data/training_data.csv`.

Required columns:

```csv
text,category
AWS monthly cloud hosting bill,Cloud/Software
Blue Dart courier charges for warehouse delivery,Logistics
```

To improve the model, add more labeled examples to the CSV and retrain.

## Quick Start

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts\train_model.py
uvicorn app.main:app --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

Interactive API docs:

```text
http://127.0.0.1:8000/docs
```

For a complete Windows setup guide, see `WINDOWS_SETUP.md`.

## Train the Model

Run:

```powershell
python scripts\train_model.py
```

Optional arguments:

```powershell
python scripts\train_model.py --data data\training_data.csv --model artifacts\invoice_classifier.joblib --test-size 0.25 --random-state 42
```

Example training output:

```json
{
  "model_path": "artifacts/invoice_classifier.joblib",
  "model_version": "tfidf-logreg-v1",
  "training_rows": 72,
  "categories": [
    "Cloud/Software",
    "Inventory",
    "Logistics",
    "Office Supplies",
    "Travel",
    "Utilities"
  ],
  "metrics": {
    "accuracy": 0.8889,
    "test_rows": 18
  }
}
```

Accuracy may vary slightly if the data or random seed changes.

## Run the API

```powershell
uvicorn app.main:app --reload
```

Production-style local command:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API Endpoints

### Health Check

```http
GET /health
```

Example response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": "artifacts/invoice_classifier.joblib",
  "categories": [
    "Cloud/Software",
    "Inventory",
    "Logistics",
    "Office Supplies",
    "Travel",
    "Utilities"
  ]
}
```

### Categories

```http
GET /categories
```

Returns the category labels supported by the loaded model.

### Predict

```http
POST /predict
```

Request:

```json
{
  "text": "AWS monthly cloud hosting bill"
}
```

Response:

```json
{
  "category": "Cloud/Software",
  "confidence": 0.68,
  "top_predictions": [
    {
      "category": "Cloud/Software",
      "confidence": 0.68
    },
    {
      "category": "Utilities",
      "confidence": 0.11
    },
    {
      "category": "Office Supplies",
      "confidence": 0.08
    }
  ]
}
```

## API Usage Examples

PowerShell:

```powershell
$body = @{ text = "Blue Dart courier charges for warehouse delivery" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -Body $body -ContentType "application/json"
```

curl:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"text\":\"AWS monthly cloud hosting bill\"}"
```

## Run Tests

Install development dependencies:

```powershell
pip install -r requirements-dev.txt
```

Run tests:

```powershell
pytest
```

The tests cover:

- Text preprocessing
- API request validation
- Training a temporary model
- Predicting a known invoice category through the FastAPI endpoint

## Docker

Build the image:

```powershell
docker build -t invoice-classifier .
```

Run the container:

```powershell
docker run --rm -p 8000:8000 invoice-classifier
```

The Docker build trains the sample model inside the image.

## Configuration

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `INVOICE_MODEL_PATH` | `artifacts/invoice_classifier.joblib` | Path where the API loads the trained model |
| `INVOICE_TRAINING_DATA` | `data/training_data.csv` | CSV file used by the training script |
| `INVOICE_MODEL_VERSION` | `tfidf-logreg-v1` | Version label saved into the model artifact |

Example:

```powershell
$env:INVOICE_MODEL_PATH = "artifacts\custom_model.joblib"
uvicorn app.main:app --reload
```

## Error Handling

- Blank `text` values return HTTP `422`.
- If the API starts before training, `/health` returns `model_missing`.
- If `/predict` is called before a model exists, the API returns HTTP `503` with instructions to run the training script.

## Improvement Ideas

Useful next steps for a production version:

- Add more real labeled invoice samples.
- Track experiment metrics with MLflow or Weights & Biases.
- Add confidence thresholds for manual review.
- Add authentication if the API is exposed outside a private network.
- Add CI to run tests automatically on every pull request.
- Add monitoring for prediction drift and low-confidence requests.
