# Video Walkthrough Script and Demo Steps

Use this as a 5 to 7 minute walkthrough for the project submission.

## Recording Checklist

Before recording:

```powershell
cd C:\PROJECTS\AI_INVOICE
.\.venv\Scripts\Activate.ps1
python scripts\train_model.py
pytest
```

Start the API:

```powershell
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Walkthrough Flow

1. Show the assignment objective.
2. Show the project structure.
3. Explain the training data.
4. Explain preprocessing and ML pipeline.
5. Train the model.
6. Run tests.
7. Start the FastAPI server.
8. Call `/predict` with sample invoice text.
9. Show README and Windows setup guide.
10. Close with possible improvements.

## Script

### 1. Introduction

Hello, this is my invoice expense classification project. The goal is to build a small machine learning API that accepts invoice text and predicts the correct expense category.

The required categories are Logistics, Office Supplies, Cloud or Software, Utilities, Travel, and Inventory.

I implemented this using Python, FastAPI, scikit-learn, TF-IDF character n-gram features, and Logistic Regression.

### 2. Project Structure

Here is the project folder.

The `app` folder contains the FastAPI application, schemas, preprocessing code, and model loading logic.

The `data` folder contains sample labeled invoice training data.

The `scripts` folder contains the training script.

The `tests` folder contains unit tests for preprocessing and the prediction endpoint.

The `artifacts` folder is where the trained model is saved.

### 3. Training Data

The training data is stored in `data/training_data.csv`.

It has two required columns: `text` and `category`.

Each row is a short invoice or expense description with the correct label.

To improve the classifier, I can add more real invoice examples to this file and retrain the model.

### 4. ML Pipeline

The machine learning pipeline is defined in `app/model.py`.

First, invoice text is cleaned by lowercasing it, removing URLs, removing punctuation, and normalizing whitespace.

Then the text is converted into TF-IDF features using character n-grams, which works well for short invoice descriptions and small datasets.

Finally, Logistic Regression predicts the category.

This approach is simple, explainable, quick to train, and appropriate for a small text classification assessment.

### 5. Train the Model

Now I will train the model.

```powershell
python scripts\train_model.py
```

This reads the CSV training data, evaluates the model, then trains a final model on all available sample data.

The output model is saved to `artifacts\invoice_classifier.joblib`.

### 6. Run Tests

Next I will run the tests.

```powershell
pytest
```

The tests verify text preprocessing, API validation, temporary model training, and prediction through the FastAPI endpoint.

### 7. Start the API

Now I will start the API server.

```powershell
uvicorn app.main:app --reload
```

The API is available at `http://127.0.0.1:8000`.

FastAPI also provides interactive Swagger documentation at `/docs`.

### 8. Demo Prediction

In Swagger UI, I will open `POST /predict` and send this request:

```json
{
  "text": "AWS monthly cloud hosting bill"
}
```

The expected result is:

```json
{
  "category": "Cloud/Software"
}
```

This implementation also returns a confidence score and the top three predictions.

Now I will test another example:

```json
{
  "text": "Blue Dart courier charges for warehouse delivery"
}
```

The expected category is `Logistics`.

### 9. Documentation

The README explains the project architecture, API endpoints, ML approach, training command, testing command, Docker usage, and configuration options.

The Windows setup guide explains how to install dependencies, train the model, run tests, and start the API from scratch on Windows.

### 10. Closing

This completes the invoice expense classification API.

The solution satisfies the main requirements: Python API, machine learning model, preprocessing, README, sample training data, setup instructions, and API examples.

It also includes bonus items: confidence scores, Docker setup, a training script, and unit tests.

For future improvements, I would add more real invoice data, track experiments, add confidence thresholds for manual review, and add CI for automated test runs.

## Exact Demo Commands

Use these commands during recording if you want a terminal-only demo.

```powershell
cd C:\PROJECTS\AI_INVOICE
.\.venv\Scripts\Activate.ps1
python scripts\train_model.py
pytest
uvicorn app.main:app --reload
```

In another terminal:

```powershell
$body = @{ text = "AWS monthly cloud hosting bill" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -Body $body -ContentType "application/json"
```

```powershell
$body = @{ text = "Blue Dart courier charges for warehouse delivery" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -Body $body -ContentType "application/json"
```
