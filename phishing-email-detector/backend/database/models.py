"""
Database Models using SQLAlchemy
Handles Emails, Predictions, and Training Runs.
"""

from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, Float, String,
    Text, DateTime, Boolean, JSON, ForeignKey
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from loguru import logger

Base = declarative_base()


class Email(Base):
    __tablename__ = "emails"

    id = Column(Integer, primary_key=True, autoincrement=True)
    sender = Column(String(255), nullable=True)
    subject = Column(String(512), nullable=True)
    body = Column(Text, nullable=True)
    prediction = Column(String(50), nullable=True)
    confidence = Column(Float, nullable=True)
    risk_score = Column(Integer, nullable=True)
    risk_level = Column(String(50), nullable=True)
    reasons = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    predictions = relationship("Prediction", back_populates="email")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    email_id = Column(Integer, ForeignKey("emails.id"))
    model_name = Column(String(100))
    probability = Column(Float)
    result = Column(String(50))
    created_at = Column(DateTime, default=datetime.utcnow)

    email = relationship("Email", back_populates="predictions")


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(100))
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1 = Column(Float)
    roc_auc = Column(Float)
    dataset_size = Column(Integer)
    version = Column(String(50))
    trained_at = Column(DateTime, default=datetime.utcnow)


# ─── Database Manager ─────────────────────────────────────────────────────────

class DatabaseManager:
    def __init__(self, db_url: str = "sqlite:///phishing_detector.db"):
        self.engine = create_engine(db_url, echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        logger.info(f"Database initialized: {db_url}")

    def get_session(self):
        return self.Session()

    def log_prediction(self, email_data: dict, result: dict) -> int:
        """Store a prediction result in the database."""
        session = self.get_session()
        try:
            email = Email(
                sender=email_data.get("sender", ""),
                subject=email_data.get("subject", ""),
                body=email_data.get("body", "")[:5000],
                prediction=result.get("prediction"),
                confidence=result.get("confidence"),
                risk_score=result.get("risk_score"),
                risk_level=result.get("risk_level"),
                reasons=result.get("reasons", []),
            )
            session.add(email)
            session.flush()

            pred = Prediction(
                email_id=email.id,
                model_name=result.get("model_used", "unknown"),
                probability=result.get("phishing_probability", 0.0),
                result=result.get("prediction"),
            )
            session.add(pred)
            session.commit()
            return email.id
        except Exception as e:
            session.rollback()
            logger.error(f"DB log error: {e}")
            return -1
        finally:
            session.close()

    def log_training_run(self, run_data: dict):
        """Store a training run result."""
        session = self.get_session()
        try:
            run = TrainingRun(**run_data)
            session.add(run)
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"DB training log error: {e}")
        finally:
            session.close()

    def get_stats(self) -> dict:
        """Return dashboard statistics."""
        session = self.get_session()
        try:
            total = session.query(Email).count()
            phishing = session.query(Email).filter(Email.prediction == "Phishing").count()
            safe = session.query(Email).filter(Email.prediction == "Safe").count()
            recent = session.query(Email).order_by(Email.created_at.desc()).limit(10).all()
            return {
                "total_emails": total,
                "phishing_emails": phishing,
                "safe_emails": safe,
                "recent": [
                    {
                        "id": e.id, "subject": e.subject, "prediction": e.prediction,
                        "confidence": e.confidence, "risk_score": e.risk_score,
                        "created_at": e.created_at.isoformat()
                    } for e in recent
                ]
            }
        finally:
            session.close()

    def get_training_history(self) -> list[dict]:
        """Return all training run records."""
        session = self.get_session()
        try:
            runs = session.query(TrainingRun).order_by(TrainingRun.trained_at.desc()).all()
            return [
                {
                    "id": r.id, "model_name": r.model_name, "accuracy": r.accuracy,
                    "precision": r.precision, "recall": r.recall, "f1": r.f1,
                    "roc_auc": r.roc_auc, "dataset_size": r.dataset_size,
                    "version": r.version, "trained_at": r.trained_at.isoformat()
                } for r in runs
            ]
        finally:
            session.close()


# Singleton
_db_manager: DatabaseManager = None

def get_db() -> DatabaseManager:
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager
