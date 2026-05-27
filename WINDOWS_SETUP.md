# Windows Setup Guide

This guide explains how to set up, train, test, and run the invoice classification API from scratch on Windows.

## 1. Prerequisites

Install:

- Python 3.11
- PowerShell
- Git, optional but recommended for GitHub submission
- Docker Desktop, optional for container testing

Check Python:

```powershell
python --version
```

Expected result:

```text
Python 3.11.x
```

## 2. Open the Project Folder

```powershell
cd C:\PROJECTS\AI_INVOICE
```

If the project is cloned somewhere else, replace the path with your own folder.

## 3. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this for the current PowerShell session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

You should see `(.venv)` at the start of the terminal prompt.

## 4. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For tests, also install:

```powershell
pip install -r requirements-dev.txt
```

## 5. Train the Model

```powershell
python scripts\train_model.py
```

This reads:

```text
data\training_data.csv
```

and creates:

```text
artifacts\invoice_classifier.joblib
```

The model must be trained before calling `/predict`.

## 6. Run the API

```powershell
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

This page lets you test the API from the browser.

## 7. Test the Prediction Endpoint

In a new PowerShell window, run:

```powershell
$body = @{ text = "AWS monthly cloud hosting bill" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -Body $body -ContentType "application/json"
```

Expected category:

```text
Cloud/Software
```

Another example:

```powershell
$body = @{ text = "Blue Dart courier charges for warehouse delivery" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -Body $body -ContentType "application/json"
```

Expected category:

```text
Logistics
```

## 8. Run Unit Tests

```powershell
pytest
```

The tests train a temporary model and verify the API behavior.

## 9. Run with Docker

Build:

```powershell
docker build -t invoice-classifier .
```

Run:

```powershell
docker run --rm -p 8000:8000 invoice-classifier
```

Open:

```text
http://127.0.0.1:8000/docs
```

## 10. Fresh Machine Checklist

Use this sequence when setting up on a new Windows machine:

```powershell
cd C:\PROJECTS\AI_INVOICE
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python scripts\train_model.py
pytest
uvicorn app.main:app --reload
```

## 11. Common Issues

### Activation Script Is Blocked

Run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Module Not Found

Make sure the virtual environment is active and dependencies are installed:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

### Model Missing

If `/health` returns `model_missing`, train the model:

```powershell
python scripts\train_model.py
```

### Port 8000 Already in Use

Run on another port:

```powershell
uvicorn app.main:app --reload --port 8001
```

Then open:

```text
http://127.0.0.1:8001/docs
```
