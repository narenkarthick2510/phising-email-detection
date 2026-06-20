"""
Machine Learning Pipeline
Trains, evaluates, and selects the best phishing detection model.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, confusion_matrix, classification_report
)
from sklearn.calibration import CalibratedClassifierCV

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

from loguru import logger

from backend.preprocessing.text_preprocessor import EmailPreprocessor
from backend.features.feature_extractor import EmailFeatureExtractor


MODELS_DIR = Path("models/saved")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ─── Text Feature Pipeline ───────────────────────────────────────────────────

def build_text_features(text_col: str = "processed_text"):
    """Build TF-IDF and Bag-of-Words feature union for text."""
    return FeatureUnion([
        ("tfidf_word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), max_features=15000,
            min_df=2, sublinear_tf=True
        )),
        ("tfidf_char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), max_features=10000,
            min_df=2, sublinear_tf=True
        )),
    ])


# ─── Model Definitions ────────────────────────────────────────────────────────

def get_models() -> dict:
    """Return dictionary of all ML models to train."""
    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Naive Bayes": ComplementNB(alpha=0.1),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=20, min_samples_split=5,
            random_state=42, n_jobs=-1, class_weight="balanced"
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42
        ),
        "SVM": CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=2000, random_state=42, class_weight="balanced")
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, n_jobs=-1
        )
    if HAS_LGB:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, n_jobs=-1, verbose=-1
        )
    return models


# ─── Main Trainer ─────────────────────────────────────────────────────────────

class PhishingModelTrainer:
    """
    End-to-end training pipeline for phishing email detection.
    Trains multiple models, evaluates them, and saves the best one.
    """

    def __init__(self):
        self.preprocessor = EmailPreprocessor()
        self.feature_extractor = EmailFeatureExtractor()
        self.label_encoder = LabelEncoder()
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0.0
        self.training_results = {}
        self.tfidf_vectorizer = None
        self.feature_names = []

    def load_dataset(self, csv_path: str) -> pd.DataFrame:
        """Load email dataset from CSV file."""
        df = pd.read_csv(csv_path)
        logger.info(f"Loaded dataset: {len(df)} rows, columns: {list(df.columns)}")
        # Normalize column names
        col_map = {
            "text": "email_text", "message": "email_text",
            "Email Text": "email_text", "label": "label", "Label": "label"
        }
        df.rename(columns=col_map, inplace=True)
        if "email_text" not in df.columns:
            # Try to find a text column
            for col in df.columns:
                if "text" in col.lower() or "body" in col.lower() or "message" in col.lower():
                    df["email_text"] = df[col]
                    break
        return df

    def prepare_features(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Prepare combined text + handcrafted features.
        Returns (X, y) arrays.
        """
        logger.info("Preprocessing text...")
        df["processed_text"] = df.apply(
            lambda r: self.preprocessor.preprocess(
                str(r.get("email_text", "")) + " " + str(r.get("subject", ""))
            ), axis=1
        )

        logger.info("Extracting handcrafted features...")
        hand_features = []
        for _, row in df.iterrows():
            feats = self.feature_extractor.extract({
                "body": str(row.get("email_text", "")),
                "subject": str(row.get("subject", "")),
                "sender": str(row.get("sender", "")),
                "urls": str(row.get("url", "")),
            })
            hand_features.append(feats)

        hand_df = pd.DataFrame(hand_features).fillna(0)
        self.feature_names = list(hand_df.columns)

        logger.info("Building TF-IDF features...")
        self.tfidf_vectorizer = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), max_features=20000,
            min_df=2, sublinear_tf=True
        )
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(df["processed_text"])

        from scipy.sparse import hstack, csr_matrix
        hand_sparse = csr_matrix(hand_df.values)
        X = hstack([tfidf_matrix, hand_sparse])

        # Encode labels
        label_col = "label" if "label" in df.columns else df.columns[-1]
        y_raw = df[label_col].str.lower().str.strip()
        # Map various label formats
        label_map = {
            "phishing": 1, "spam": 1, "1": 1, "true": 1,
            "safe": 0, "legitimate": 0, "ham": 0, "0": 0, "false": 0
        }
        y = y_raw.map(label_map).fillna(0).astype(int).values

        logger.info(f"Features shape: {X.shape}, Label distribution: {np.bincount(y)}")
        return X, y

    def train_all_models(self, X, y) -> dict:
        """Train all models and return metrics comparison."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        models = get_models()
        results = {}

        for name, model in models.items():
            logger.info(f"Training {name}...")
            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred.astype(float)

                metrics = {
                    "accuracy": accuracy_score(y_test, y_pred),
                    "precision": precision_score(y_test, y_pred, zero_division=0),
                    "recall": recall_score(y_test, y_pred, zero_division=0),
                    "f1": f1_score(y_test, y_pred, zero_division=0),
                    "roc_auc": roc_auc_score(y_test, y_prob),
                    "log_loss": log_loss(y_test, y_prob) if hasattr(model, "predict_proba") else None,
                    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
                    "classification_report": classification_report(y_test, y_pred, output_dict=True),
                }
                results[name] = {"model": model, "metrics": metrics}

                logger.info(
                    f"  {name}: Acc={metrics['accuracy']:.4f}, "
                    f"F1={metrics['f1']:.4f}, AUC={metrics['roc_auc']:.4f}"
                )

                # Track best
                if metrics["f1"] > self.best_score:
                    self.best_score = metrics["f1"]
                    self.best_model = model
                    self.best_model_name = name

            except Exception as e:
                logger.error(f"Failed to train {name}: {e}")

        self.training_results = results
        logger.success(f"Best model: {self.best_model_name} (F1={self.best_score:.4f})")
        return results

    def get_feature_importance(self) -> list[dict]:
        """Extract top feature importances from the best model."""
        if self.best_model is None:
            return []

        model = self.best_model
        tfidf_names = self.tfidf_vectorizer.get_feature_names_out().tolist() if self.tfidf_vectorizer else []
        all_names = tfidf_names + self.feature_names

        importances = None
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0]) if model.coef_.ndim > 1 else np.abs(model.coef_)

        if importances is None or len(importances) != len(all_names):
            return []

        top_indices = np.argsort(importances)[::-1][:30]
        return [
            {"feature": all_names[i], "importance": float(importances[i])}
            for i in top_indices
        ]

    def save_model(self, version: str = None) -> str:
        """Save best model, vectorizer, and metadata."""
        if self.best_model is None:
            raise ValueError("No model trained yet.")

        version = version or datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = MODELS_DIR / f"v_{version}"
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        joblib.dump(self.best_model, save_dir / "model.joblib")
        # Save vectorizer
        joblib.dump(self.tfidf_vectorizer, save_dir / "tfidf_vectorizer.joblib")
        # Save metadata
        metadata = {
            "version": version,
            "model_name": self.best_model_name,
            "f1_score": self.best_score,
            "feature_names": self.feature_names,
            "trained_at": datetime.now().isoformat(),
            "metrics": {
                k: {m: v for m, v in metrics["metrics"].items() if m not in ["confusion_matrix", "classification_report"]}
                for k, metrics in self.training_results.items()
                if "metrics" in metrics
            }
        }
        with open(save_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # Also save as "latest"
        latest_dir = MODELS_DIR / "latest"
        if latest_dir.exists():
            import shutil
            shutil.rmtree(latest_dir)
        import shutil
        shutil.copytree(save_dir, latest_dir)

        logger.success(f"Model saved to {save_dir}")
        return str(save_dir)

    def load_model(self, version: str = "latest") -> bool:
        """Load a saved model version."""
        load_dir = MODELS_DIR / version
        if not load_dir.exists():
            logger.error(f"Model directory {load_dir} not found.")
            return False

        self.best_model = joblib.load(load_dir / "model.joblib")
        self.tfidf_vectorizer = joblib.load(load_dir / "tfidf_vectorizer.joblib")
        with open(load_dir / "metadata.json") as f:
            meta = json.load(f)
        self.best_model_name = meta.get("model_name", "Unknown")
        self.best_score = meta.get("f1_score", 0.0)
        self.feature_names = meta.get("feature_names", [])
        logger.info(f"Loaded model: {self.best_model_name} (v{meta.get('version')})")
        return True
