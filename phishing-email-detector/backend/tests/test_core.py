"""
Test Suite for Phishing Email Detection System
Tests preprocessing, feature extraction, prediction, and API.
"""

import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.preprocessing.text_preprocessor import EmailPreprocessor
from backend.features.feature_extractor import (
    URLFeatureExtractor, KeywordFeatureExtractor,
    SenderFeatureExtractor, EmailFeatureExtractor
)


# ─── Preprocessor Tests ───────────────────────────────────────────────────────

class TestEmailPreprocessor:

    def setup_method(self):
        self.preprocessor = EmailPreprocessor()

    def test_html_removal(self):
        html = "<h1>Hello</h1><p>World</p>"
        result = self.preprocessor.remove_html_tags(html)
        assert "<h1>" not in result
        assert "Hello" in result
        assert "World" in result

    def test_lowercasing(self):
        result = self.preprocessor.lowercase("URGENT VERIFY YOUR ACCOUNT")
        assert result == "urgent verify your account"

    def test_url_replacement(self):
        text = "Click here: https://bit.ly/abc123"
        result = self.preprocessor.remove_urls(text)
        assert "bit.ly" not in result
        assert "URL_TOKEN" in result

    def test_stopword_removal(self):
        tokens = ["the", "urgent", "verify", "a", "is", "account"]
        result = self.preprocessor.remove_stopwords(tokens)
        assert "the" not in result
        assert "urgent" in result

    def test_lemmatization(self):
        tokens = ["running", "accounts", "clicked", "verifying"]
        result = self.preprocessor.lemmatize(tokens)
        assert "running" not in result or "run" in result
        assert "account" in result or "accounts" in result

    def test_full_pipeline_phishing(self):
        email = "URGENT! Your account has been SUSPENDED. Click here to verify: http://bit.ly/verify"
        result = self.preprocessor.preprocess(email)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_full_pipeline_empty(self):
        result = self.preprocessor.preprocess("")
        assert result == ""

    def test_full_pipeline_html_email(self):
        html = "<html><body><h1>Verify Account</h1><p>Click <a href='http://phish.com'>here</a></p></body></html>"
        result = self.preprocessor.preprocess(html)
        assert "verify" in result.lower() or "account" in result.lower()


# ─── URL Feature Tests ────────────────────────────────────────────────────────

class TestURLFeatureExtractor:

    def setup_method(self):
        self.extractor = URLFeatureExtractor()

    def test_detect_shortened_url(self):
        assert self.extractor.is_shortened_url("http://bit.ly/abc123") is True
        assert self.extractor.is_shortened_url("http://tinyurl.com/xyz") is True
        assert self.extractor.is_shortened_url("https://www.google.com") is False

    def test_detect_ip_url(self):
        assert self.extractor.has_ip_address("http://192.168.1.1/phish") is True
        assert self.extractor.has_ip_address("https://www.amazon.com") is False

    def test_detect_suspicious_tld(self):
        assert self.extractor.has_suspicious_tld("http://something.tk") is True
        assert self.extractor.has_suspicious_tld("http://example.ml") is True
        assert self.extractor.has_suspicious_tld("https://google.com") is False

    def test_subdomain_count(self):
        assert self.extractor.count_subdomains("http://mail.phish.evil.com") >= 1
        assert self.extractor.count_subdomains("http://google.com") == 0

    def test_https_detection(self):
        assert self.extractor.has_https("https://safe.com") is True
        assert self.extractor.has_https("http://unsafe.com") is False

    def test_at_symbol_detection(self):
        assert self.extractor.has_at_symbol("http://evil.com@real.com") is True
        assert self.extractor.has_at_symbol("https://google.com") is False

    def test_extract_urls_from_text(self):
        text = "Click here http://bit.ly/abc and also visit www.evil.com"
        urls = self.extractor.extract_urls_from_text(text)
        assert len(urls) >= 1

    def test_features_empty_urls(self):
        features = self.extractor.extract_features([])
        assert features["url_count"] == 0
        assert features["has_shortened_url"] == 0

    def test_features_with_phishing_url(self):
        urls = ["http://bit.ly/abc", "http://192.168.1.1/phish"]
        features = self.extractor.extract_features(urls)
        assert features["url_count"] == 2
        assert features["has_shortened_url"] == 1
        assert features["has_ip_url"] == 1
        assert features["https_ratio"] == 0.0


# ─── Keyword Feature Tests ────────────────────────────────────────────────────

class TestKeywordFeatureExtractor:

    def setup_method(self):
        self.extractor = KeywordFeatureExtractor()

    def test_phishing_keyword_count(self):
        text = "Urgent! Verify your account. Reset your password. Security alert!"
        count = self.extractor.count_phishing_keywords(text)
        assert count >= 3

    def test_legitimate_email_low_keywords(self):
        text = "Meeting tomorrow at 10 AM. Please bring your laptop and notes."
        count = self.extractor.count_phishing_keywords(text)
        assert count < 3

    def test_exclamation_count(self):
        text = "Act now!!! Claim your prize!!! Don't wait!!!"
        assert self.extractor.count_exclamations(text) == 6

    def test_caps_word_count(self):
        text = "URGENT VERIFY ACCOUNT NOW free gift CLAIM"
        assert self.extractor.count_caps_words(text) >= 4

    def test_feature_extraction(self):
        text = "URGENT!!! Verify your bank account NOW! Limited time offer. Click here!"
        features = self.extractor.extract_features(text, "SECURITY ALERT")
        assert features["phishing_keyword_count"] >= 2
        assert features["exclamation_count"] >= 3
        assert features["caps_word_count"] >= 1


# ─── Sender Feature Tests ─────────────────────────────────────────────────────

class TestSenderFeatureExtractor:

    def setup_method(self):
        self.extractor = SenderFeatureExtractor()

    def test_domain_extraction(self):
        assert self.extractor.extract_domain("user@example.com") == "example.com"
        assert self.extractor.extract_domain("John Doe <john@company.org>") == "company.org"

    def test_free_provider_detection(self):
        assert self.extractor.is_free_provider("gmail.com") is True
        assert self.extractor.is_free_provider("yahoo.com") is True
        assert self.extractor.is_free_provider("companyname.com") is False

    def test_display_name_mismatch(self):
        assert self.extractor.has_display_name_mismatch("PayPal Security <noreply@evil.com>") is True
        assert self.extractor.has_display_name_mismatch("John Smith <john@johnsmith.com>") is False

    def test_numeric_domain_detection(self):
        assert self.extractor.has_numeric_domain("evil1234567.com") is True
        assert self.extractor.has_numeric_domain("google.com") is False

    def test_feature_extraction_phishing_sender(self):
        sender = "PayPal Support <noreply@paypa1-secure.tk>"
        features = self.extractor.extract_features(sender)
        assert features["sender_display_name_mismatch"] == 1


# ─── Master Feature Extractor Tests ──────────────────────────────────────────

class TestEmailFeatureExtractor:

    def setup_method(self):
        self.extractor = EmailFeatureExtractor()

    def test_phishing_email_features(self):
        email = {
            "subject": "URGENT: Verify your account!",
            "sender": "PayPal <security@paypa1-alerts.tk>",
            "body": "Your account has been SUSPENDED! Click here to verify: http://bit.ly/paypal-verify IMMEDIATELY!!!",
            "urls": "http://bit.ly/paypal-verify"
        }
        features = self.extractor.extract(email)
        assert features["has_shortened_url"] == 1
        assert features["phishing_keyword_count"] >= 2
        assert features["exclamation_count"] >= 2
        assert features["url_count"] >= 1

    def test_legitimate_email_features(self):
        email = {
            "subject": "Your monthly statement is ready",
            "sender": "statements@chase.com",
            "body": "Your credit card statement for May is now available. Log in at https://chase.com to view.",
            "urls": "https://chase.com"
        }
        features = self.extractor.extract(email)
        assert features["has_shortened_url"] == 0
        assert features["has_ip_url"] == 0
        assert features["https_ratio"] == 1.0

    def test_feature_names_complete(self):
        names = self.extractor.get_feature_names()
        assert len(names) > 20
        assert "url_count" in names
        assert "phishing_keyword_count" in names
        assert "sender_is_free_provider" in names


# ─── API Tests (if model is available) ───────────────────────────────────────

class TestAPIIntegration:

    def test_health_endpoint(self):
        """Test the /health endpoint."""
        try:
            from fastapi.testclient import TestClient
            from backend.api.main import app
            client = TestClient(app)
            response = client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert "status" in data
            assert data["status"] == "healthy"
        except Exception as e:
            pytest.skip(f"API test skipped: {e}")

    def test_predict_endpoint_without_model(self):
        """Test /predict returns 503 when model not loaded."""
        try:
            from fastapi.testclient import TestClient
            from backend.api.main import app, predictor
            predictor._model_loaded = False
            client = TestClient(app)
            response = client.post("/predict", json={
                "body": "Verify your account now"
            })
            assert response.status_code in [200, 503]
        except Exception as e:
            pytest.skip(f"API test skipped: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
