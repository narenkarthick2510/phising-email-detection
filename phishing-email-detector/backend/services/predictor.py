"""
Prediction Service
Handles single/batch email predictions with confidence scores,
risk scoring, and explainable AI output.
"""

import re
import numpy as np
from typing import Optional
from scipy.sparse import hstack, csr_matrix
from loguru import logger

from backend.preprocessing.text_preprocessor import EmailPreprocessor
from backend.features.feature_extractor import (
    EmailFeatureExtractor, PHISHING_KEYWORDS, URL_SHORTENERS
)
from backend.ml.trainer import PhishingModelTrainer


# ─── Risk Scoring ─────────────────────────────────────────────────────────────

def compute_risk_score(confidence: float, features: dict) -> int:
    """
    Compute a 0-100 risk score based on model confidence and extracted features.
    """
    base = confidence * 70  # max 70 from model confidence

    # Bonus points for high-risk indicators
    bonus = 0
    if features.get("has_shortened_url"):       bonus += 8
    if features.get("has_ip_url"):              bonus += 10
    if features.get("has_suspicious_tld"):      bonus += 7
    if features.get("phishing_keyword_count", 0) >= 3: bonus += 6
    if features.get("sender_display_name_mismatch"): bonus += 5
    if features.get("url_count", 0) > 5:        bonus += 4
    if features.get("exclamation_count", 0) > 5: bonus += 3
    if features.get("caps_word_count", 0) > 5:   bonus += 3
    if features.get("has_at_symbol_url"):        bonus += 4

    return min(100, int(base + bonus))


def get_risk_level(score: int) -> str:
    if score <= 20:   return "Safe"
    if score <= 40:   return "Low Risk"
    if score <= 60:   return "Moderate Risk"
    if score <= 80:   return "High Risk"
    return "Critical"


# ─── Explainability ───────────────────────────────────────────────────────────

def explain_prediction(email: dict, features: dict, prediction: int, confidence: float) -> list[str]:
    """
    Generate human-readable reasons for the prediction.
    Returns list of explanation strings.
    """
    reasons = []
    body = email.get("body", "")
    subject = email.get("subject", "")
    sender = email.get("sender", "")
    combined = f"{subject} {body}".lower()

    if prediction == 1:  # Phishing
        if features.get("has_shortened_url"):
            reasons.append("Shortened URL detected (common in phishing attacks)")
        if features.get("has_ip_url"):
            reasons.append("URL uses IP address instead of domain name")
        if features.get("has_suspicious_tld"):
            reasons.append("Suspicious top-level domain detected (.tk, .ml, etc.)")
        if features.get("sender_display_name_mismatch"):
            reasons.append("Sender display name doesn't match their email domain")
        if features.get("sender_is_free_provider"):
            reasons.append("Sender uses a free email provider (unusual for official communications)")
        if features.get("has_at_symbol_url"):
            reasons.append("URL contains @ symbol (redirect technique used in phishing)")

        # Find specific phishing keywords
        found_keywords = [kw for kw in PHISHING_KEYWORDS if kw in combined][:5]
        if found_keywords:
            reasons.append(f"Phishing keywords found: {', '.join(found_keywords)}")

        if features.get("urgent_word_count", 0) >= 2:
            reasons.append("Multiple urgency indicators detected (pressure tactics)")
        if features.get("exclamation_count", 0) > 5:
            reasons.append(f"Excessive exclamation marks ({features['exclamation_count']})")
        if features.get("caps_word_count", 0) > 5:
            reasons.append(f"Many ALL-CAPS words detected (alarm tactic)")
        if features.get("url_count", 0) > 5:
            reasons.append(f"High number of URLs ({features['url_count']})")
        if features.get("money_word_count", 0) >= 2:
            reasons.append("Financial/money-related keywords detected")

        if confidence > 0.95:
            reasons.insert(0, f"High-confidence phishing detection ({confidence*100:.1f}%)")

        if not reasons:
            reasons.append("Statistical patterns match known phishing emails")

    else:  # Safe
        reasons.append("No suspicious URLs or redirect techniques detected")
        if not features.get("sender_is_free_provider"):
            reasons.append("Sender domain appears legitimate")
        if features.get("phishing_keyword_count", 0) == 0:
            reasons.append("No phishing keywords detected")
        if features.get("https_ratio", 0) == 1.0 and features.get("url_count", 0) > 0:
            reasons.append("All links use secure HTTPS protocol")
        if confidence > 0.90:
            reasons.append(f"High confidence legitimate email ({confidence*100:.1f}%)")

    return reasons[:7]  # Cap at 7 reasons


# ─── Predictor ────────────────────────────────────────────────────────────────

class PhishingPredictor:
    """
    Main prediction service. Wraps the trained model and provides
    full prediction pipeline with explanations and risk scores.
    """

    def __init__(self):
        self.trainer = PhishingModelTrainer()
        self.preprocessor = EmailPreprocessor()
        self.feature_extractor = EmailFeatureExtractor()
        self._model_loaded = False

    def load(self, version: str = "latest") -> bool:
        success = self.trainer.load_model(version)
        self._model_loaded = success
        return success

    @property
    def is_ready(self) -> bool:
        return self._model_loaded and self.trainer.best_model is not None

    def predict(self, email: dict) -> dict:
        """
        Predict a single email.

        Args:
            email: dict with keys: subject, sender, body, urls

        Returns:
            Prediction result dict
        """
        if not self.is_ready:
            raise RuntimeError("Model not loaded. Call load() first or train a model.")

        # Preprocess text
        text = str(email.get("body", "")) + " " + str(email.get("subject", ""))
        processed = self.preprocessor.preprocess(text)

        # Extract handcrafted features
        features = self.feature_extractor.extract(email)
        feature_names = list(features.keys())
        hand_arr = np.array([list(features.values())])

        # TF-IDF transform
        tfidf_vec = self.trainer.tfidf_vectorizer.transform([processed])
        hand_sparse = csr_matrix(hand_arr)
        X = hstack([tfidf_vec, hand_sparse])

        # Predict
        model = self.trainer.best_model
        prediction_idx = model.predict(X)[0]
        probability = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None

        # Confidence = probability of predicted class
        if probability is not None:
            confidence = float(probability[prediction_idx])
        else:
            confidence = 0.9 if prediction_idx == 1 else 0.85

        label = "Phishing" if prediction_idx == 1 else "Safe"
        risk_score = compute_risk_score(
            confidence if prediction_idx == 1 else 1 - confidence,
            features
        ) if prediction_idx == 1 else compute_risk_score(0.0, features)

        # Override: low probability phishing = adjust risk score
        if prediction_idx == 0 and probability is not None:
            phish_prob = float(probability[1])
            risk_score = compute_risk_score(phish_prob, features)

        risk_level = get_risk_level(risk_score)
        reasons = explain_prediction(email, features, prediction_idx, confidence)

        return {
            "prediction": label,
            "confidence": round(confidence * 100, 2),
            "phishing_probability": round(float(probability[1]) * 100, 2) if probability is not None else None,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "reasons": reasons,
            "features": features,
            "model_used": self.trainer.best_model_name,
        }

    def predict_batch(self, emails: list[dict]) -> list[dict]:
        """Predict a batch of emails."""
        logger.info(f"Batch predicting {len(emails)} emails")
        results = []
        for email in emails:
            try:
                result = self.predict(email)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to predict email: {e}")
                results.append({"prediction": "Error", "error": str(e)})
        return results

    def get_model_info(self) -> dict:
        """Return information about the loaded model."""
        if not self.is_ready:
            return {"status": "not_loaded"}
        return {
            "model_name": self.trainer.best_model_name,
            "f1_score": self.trainer.best_score,
            "status": "ready",
            "feature_count": len(self.feature_extractor.get_feature_names()),
        }
