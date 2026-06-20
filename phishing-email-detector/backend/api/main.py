"""
FastAPI Backend for Phishing Email Detection System
Provides REST API endpoints for prediction, training, and analytics.
"""

import os
import io
import csv
import json
import time
import asyncio
from pathlib import Path
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, EmailStr, field_validator
from loguru import logger
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from backend.services.predictor import PhishingPredictor
from backend.database.models import get_db
from backend.ml.trainer import PhishingModelTrainer


# ─── Rate Limiter ─────────────────────────────────────────────────────────────

limiter = Limiter(key_func=get_remote_address)


# ─── Global Predictor (loaded on startup) ─────────────────────────────────────

predictor = PhishingPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    logger.info("Starting Phishing Detection API...")
    loaded = predictor.load("latest")
    if loaded:
        logger.success("Model loaded successfully.")
    else:
        logger.warning("No pre-trained model found. Train one via POST /train")
    yield
    logger.info("API shutting down.")


# ─── App Setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Phishing Email Detection API",
    description="AI-powered phishing email detection with NLP and machine learning.",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Schemas ──────────────────────────────────────────────────────────────────

class EmailInput(BaseModel):
    subject: Optional[str] = ""
    sender: Optional[str] = ""
    body: str
    urls: Optional[str] = ""

    @field_validator("body")
    @classmethod
    def body_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("Email body cannot be empty")
        return v


class BatchEmailInput(BaseModel):
    emails: List[EmailInput]


class TrainRequest(BaseModel):
    dataset_path: str
    version: Optional[str] = None


# ─── Health ───────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    """System health check."""
    return {
        "status": "healthy",
        "model_ready": predictor.is_ready,
        "model_info": predictor.get_model_info(),
        "timestamp": time.time()
    }


# ─── Prediction ───────────────────────────────────────────────────────────────

@app.post("/predict", tags=["Prediction"])
@limiter.limit("60/minute")
async def predict(request: Request, email: EmailInput):
    """
    Analyze a single email and classify it as Safe or Phishing.

    Returns confidence score, risk level, and explanation reasons.
    """
    if not predictor.is_ready:
        raise HTTPException(503, "Model not loaded. Train a model first via POST /train")

    try:
        result = predictor.predict(email.model_dump())
        # Log to DB
        db = get_db()
        db.log_prediction(email.model_dump(), result)
        return result
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(500, f"Prediction failed: {str(e)}")


@app.post("/batch-predict", tags=["Prediction"])
@limiter.limit("10/minute")
async def batch_predict(request: Request, batch: BatchEmailInput):
    """Analyze multiple emails at once. Max 1000 emails per request."""
    if not predictor.is_ready:
        raise HTTPException(503, "Model not loaded.")
    if len(batch.emails) > 1000:
        raise HTTPException(400, "Max 1000 emails per batch request.")

    emails = [e.model_dump() for e in batch.emails]
    results = predictor.predict_batch(emails)

    summary = {
        "total": len(results),
        "phishing": sum(1 for r in results if r.get("prediction") == "Phishing"),
        "safe": sum(1 for r in results if r.get("prediction") == "Safe"),
        "errors": sum(1 for r in results if r.get("prediction") == "Error"),
    }
    return {"summary": summary, "results": results}


@app.post("/upload-csv", tags=["Batch Processing"])
@limiter.limit("5/minute")
async def upload_csv_batch(request: Request, file: UploadFile = File(...)):
    """
    Upload a CSV file with emails for batch prediction.
    Expected columns: subject, sender, email_text (or body), url
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files are accepted.")

    content = await file.read()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8", errors="ignore")))
    emails = []
    for row in reader:
        emails.append({
            "subject": row.get("subject", ""),
            "sender": row.get("sender", ""),
            "body": row.get("email_text", row.get("body", "")),
            "urls": row.get("url", row.get("urls", "")),
        })

    if not emails:
        raise HTTPException(400, "No valid emails found in CSV.")

    results = predictor.predict_batch(emails)

    # Build downloadable CSV response
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=[
        "subject", "sender", "prediction", "confidence", "risk_score", "risk_level", "reasons"
    ])
    writer.writeheader()
    for email, result in zip(emails, results):
        writer.writerow({
            "subject": email.get("subject", ""),
            "sender": email.get("sender", ""),
            "prediction": result.get("prediction", "Error"),
            "confidence": result.get("confidence", ""),
            "risk_score": result.get("risk_score", ""),
            "risk_level": result.get("risk_level", ""),
            "reasons": "; ".join(result.get("reasons", [])),
        })

    output.seek(0)
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode()),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=phishing_results.csv"}
    )


# ─── Training ─────────────────────────────────────────────────────────────────

@app.post("/train", tags=["Training"])
async def train_model(req: TrainRequest):
    """
    Trigger model training on a dataset.
    Provide path to a CSV dataset file.
    """
    path = Path(req.dataset_path)
    if not path.exists():
        raise HTTPException(404, f"Dataset not found: {req.dataset_path}")

    trainer = PhishingModelTrainer()
    try:
        df = trainer.load_dataset(str(path))
        X, y = trainer.prepare_features(df)
        results = trainer.train_all_models(X, y)
        save_path = trainer.save_model(req.version)

        # Update global predictor
        global predictor
        predictor = PhishingPredictor()
        predictor.load("latest")

        # Log to DB
        db = get_db()
        for name, data in results.items():
            if "metrics" in data:
                m = data["metrics"]
                db.log_training_run({
                    "model_name": name,
                    "accuracy": m.get("accuracy"),
                    "precision": m.get("precision"),
                    "recall": m.get("recall"),
                    "f1": m.get("f1"),
                    "roc_auc": m.get("roc_auc"),
                    "dataset_size": len(df),
                    "version": req.version or "auto",
                })

        metrics_summary = {
            name: {
                k: round(v, 4) for k, v in data["metrics"].items()
                if isinstance(v, float)
            }
            for name, data in results.items() if "metrics" in data
        }

        return {
            "status": "success",
            "best_model": trainer.best_model_name,
            "best_f1": round(trainer.best_score, 4),
            "save_path": save_path,
            "all_results": metrics_summary
        }
    except Exception as e:
        logger.error(f"Training error: {e}")
        raise HTTPException(500, f"Training failed: {str(e)}")


# ─── Metrics & Analytics ──────────────────────────────────────────────────────

@app.get("/metrics", tags=["Analytics"])
async def get_metrics():
    """Return prediction statistics from the database."""
    db = get_db()
    return db.get_stats()


@app.get("/model-info", tags=["Analytics"])
async def model_info():
    """Return information about the currently loaded model."""
    return predictor.get_model_info()


@app.get("/feature-importance", tags=["Analytics"])
async def feature_importance():
    """Return top feature importances from the trained model."""
    if not predictor.is_ready:
        raise HTTPException(503, "Model not loaded.")
    importances = predictor.trainer.get_feature_importance()
    return {"features": importances}


@app.get("/training-history", tags=["Analytics"])
async def training_history():
    """Return history of all training runs."""
    db = get_db()
    return {"history": db.get_training_history()}


# ─── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.api.main:app", host="0.0.0.0", port=8000, reload=True)
