"""
Feature Engineering Module
Extracts URL features, keyword features, sender features, and structural features from emails.
"""

import re
import math
from urllib.parse import urlparse
from typing import Optional
import numpy as np
from loguru import logger


# ─── Phishing Keywords ───────────────────────────────────────────────────────

PHISHING_KEYWORDS = [
    "urgent", "verify", "account suspended", "update password", "bank account",
    "click here", "limited time", "security alert", "reset password",
    "payment failed", "confirm identity", "verify account", "unusual activity",
    "unauthorized access", "immediate action", "your account", "free gift",
    "congratulations", "winner", "prize", "claim now", "act now", "expire",
    "suspended", "terminated", "locked", "confirm", "validate", "reactivate",
    "login", "credential", "social security", "credit card", "billing",
    "invoice", "refund", "transaction", "wire transfer"
]

SUSPICIOUS_TLDS = [
    ".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".club",
    ".online", ".site", ".info", ".biz", ".pw", ".cc", ".ws"
]

URL_SHORTENERS = [
    "bit.ly", "tinyurl.com", "ow.ly", "goo.gl", "t.co", "is.gd",
    "buff.ly", "adf.ly", "short.link", "rebrand.ly", "cutt.ly",
    "tiny.cc", "bl.ink", "snip.ly", "clck.ru", "shorturl.at"
]

FREE_EMAIL_PROVIDERS = [
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com",
    "mail.com", "protonmail.com", "icloud.com", "live.com", "msn.com"
]


# ─── URL Feature Extractor ───────────────────────────────────────────────────

class URLFeatureExtractor:
    """Extracts security-relevant features from URLs found in emails."""

    def extract_urls_from_text(self, text: str) -> list[str]:
        """Find all URLs in email text."""
        pattern = re.compile(
            r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
            re.IGNORECASE
        )
        return pattern.findall(text)

    def is_shortened_url(self, url: str) -> bool:
        try:
            domain = urlparse(url).netloc.lower()
            return any(shortener in domain for shortener in URL_SHORTENERS)
        except Exception:
            return False

    def has_ip_address(self, url: str) -> bool:
        """Check if URL uses IP address instead of domain name."""
        ip_pattern = re.compile(r"https?://(\d{1,3}\.){3}\d{1,3}")
        return bool(ip_pattern.match(url))

    def has_suspicious_tld(self, url: str) -> bool:
        try:
            netloc = urlparse(url).netloc.lower()
            return any(netloc.endswith(tld) for tld in SUSPICIOUS_TLDS)
        except Exception:
            return False

    def count_subdomains(self, url: str) -> int:
        try:
            netloc = urlparse(url).netloc
            parts = netloc.split(".")
            return max(0, len(parts) - 2)
        except Exception:
            return 0

    def has_https(self, url: str) -> bool:
        return url.lower().startswith("https://")

    def url_length(self, url: str) -> int:
        return len(url)

    def domain_length(self, url: str) -> int:
        try:
            return len(urlparse(url).netloc)
        except Exception:
            return 0

    def has_at_symbol(self, url: str) -> bool:
        """@ in URL can redirect to malicious site."""
        return "@" in url

    def count_special_chars(self, url: str) -> int:
        return sum(1 for c in url if c in "-.@?=&#%!")

    def extract_features(self, urls: list[str]) -> dict:
        """Aggregate URL features across all URLs in an email."""
        if not urls:
            return {
                "url_count": 0,
                "avg_url_length": 0,
                "max_url_length": 0,
                "avg_domain_length": 0,
                "has_shortened_url": 0,
                "has_ip_url": 0,
                "has_suspicious_tld": 0,
                "max_subdomain_count": 0,
                "https_ratio": 0,
                "has_at_symbol_url": 0,
                "avg_special_chars": 0,
            }

        shortened = [self.is_shortened_url(u) for u in urls]
        ip_urls = [self.has_ip_address(u) for u in urls]
        suspicious_tld = [self.has_suspicious_tld(u) for u in urls]
        subdomains = [self.count_subdomains(u) for u in urls]
        https_flags = [self.has_https(u) for u in urls]
        at_symbols = [self.has_at_symbol(u) for u in urls]
        lengths = [self.url_length(u) for u in urls]
        domain_lengths = [self.domain_length(u) for u in urls]
        special_chars = [self.count_special_chars(u) for u in urls]

        return {
            "url_count": len(urls),
            "avg_url_length": np.mean(lengths),
            "max_url_length": max(lengths),
            "avg_domain_length": np.mean(domain_lengths),
            "has_shortened_url": int(any(shortened)),
            "has_ip_url": int(any(ip_urls)),
            "has_suspicious_tld": int(any(suspicious_tld)),
            "max_subdomain_count": max(subdomains),
            "https_ratio": sum(https_flags) / len(urls),
            "has_at_symbol_url": int(any(at_symbols)),
            "avg_special_chars": np.mean(special_chars),
        }


# ─── Keyword Feature Extractor ───────────────────────────────────────────────

class KeywordFeatureExtractor:
    """Detects phishing-related keywords and patterns in email text."""

    def count_phishing_keywords(self, text: str) -> int:
        text_lower = text.lower()
        return sum(1 for kw in PHISHING_KEYWORDS if kw in text_lower)

    def count_urgent_words(self, text: str) -> int:
        urgent = ["urgent", "immediately", "asap", "right now", "expire", "deadline", "hurry"]
        text_lower = text.lower()
        return sum(1 for w in urgent if w in text_lower)

    def count_action_words(self, text: str) -> int:
        actions = ["click", "verify", "confirm", "update", "login", "submit", "download", "open"]
        text_lower = text.lower()
        return sum(1 for w in actions if w in text_lower)

    def count_money_words(self, text: str) -> int:
        money = ["$", "€", "£", "dollar", "euro", "payment", "transfer", "refund", "prize", "win"]
        text_lower = text.lower()
        return sum(1 for w in money if w in text_lower)

    def count_exclamations(self, text: str) -> int:
        return text.count("!")

    def count_caps_words(self, text: str) -> int:
        words = text.split()
        return sum(1 for w in words if w.isupper() and len(w) > 2)

    def extract_features(self, text: str, subject: str = "") -> dict:
        combined = f"{subject} {text}"
        return {
            "phishing_keyword_count": self.count_phishing_keywords(combined),
            "urgent_word_count": self.count_urgent_words(combined),
            "action_word_count": self.count_action_words(combined),
            "money_word_count": self.count_money_words(combined),
            "exclamation_count": self.count_exclamations(combined),
            "caps_word_count": self.count_caps_words(combined),
            "subject_has_urgent": int(self.count_urgent_words(subject) > 0),
            "subject_has_action": int(self.count_action_words(subject) > 0),
        }


# ─── Sender Feature Extractor ────────────────────────────────────────────────

class SenderFeatureExtractor:
    """Analyzes email sender for spoofing and suspicious indicators."""

    def extract_domain(self, sender: str) -> str:
        match = re.search(r"@([\w.\-]+)", sender)
        return match.group(1).lower() if match else ""

    def is_free_provider(self, domain: str) -> bool:
        return domain in FREE_EMAIL_PROVIDERS

    def has_display_name_mismatch(self, sender: str) -> bool:
        """Check if display name claims to be a company but domain doesn't match."""
        trusted = ["paypal", "amazon", "apple", "microsoft", "google", "bank", "chase", "wells"]
        display_name = re.sub(r"<.*>", "", sender).lower()
        domain = self.extract_domain(sender)
        for brand in trusted:
            if brand in display_name and brand not in domain:
                return True
        return False

    def has_numeric_domain(self, domain: str) -> bool:
        """Domains with many numbers are suspicious."""
        return sum(c.isdigit() for c in domain) > 3

    def domain_length(self, domain: str) -> int:
        return len(domain)

    def has_hyphen_domain(self, domain: str) -> bool:
        return "-" in domain.split(".")[0] if domain else False

    def extract_features(self, sender: str) -> dict:
        domain = self.extract_domain(sender)
        return {
            "sender_is_free_provider": int(self.is_free_provider(domain)),
            "sender_display_name_mismatch": int(self.has_display_name_mismatch(sender)),
            "sender_numeric_domain": int(self.has_numeric_domain(domain)),
            "sender_domain_length": self.domain_length(domain),
            "sender_has_hyphen": int(self.has_hyphen_domain(domain)),
            "sender_has_at": int("@" in sender),
        }


# ─── Structural Feature Extractor ────────────────────────────────────────────

class StructuralFeatureExtractor:
    """Extracts email structural characteristics."""

    def count_links(self, text: str) -> int:
        return len(re.findall(r"https?://\S+|www\.\S+", text, re.IGNORECASE))

    def count_images(self, html: str) -> int:
        return len(re.findall(r"<img\s", html, re.IGNORECASE))

    def count_attachments_mentioned(self, text: str) -> int:
        keywords = ["attachment", "attached", "see attached", "enclosed", "download"]
        return sum(1 for kw in keywords if kw in text.lower())

    def text_length(self, text: str) -> int:
        return len(text)

    def word_count(self, text: str) -> int:
        return len(text.split())

    def char_diversity(self, text: str) -> float:
        """Ratio of unique chars to total chars (low = repetitive/spammy)."""
        if not text:
            return 0.0
        return len(set(text)) / len(text)

    def extract_features(self, body: str, subject: str = "") -> dict:
        return {
            "body_length": self.text_length(body),
            "body_word_count": self.word_count(body),
            "link_count": self.count_links(body),
            "image_count": self.count_images(body),
            "attachment_mentions": self.count_attachments_mentioned(body),
            "char_diversity": self.char_diversity(body),
            "subject_length": self.text_length(subject),
            "subject_word_count": self.word_count(subject),
        }


# ─── Master Feature Extractor ────────────────────────────────────────────────

class EmailFeatureExtractor:
    """
    Combines all feature extractors into a single pipeline.
    Returns a flat feature dictionary for ML models.
    """

    def __init__(self):
        self.url_extractor = URLFeatureExtractor()
        self.keyword_extractor = KeywordFeatureExtractor()
        self.sender_extractor = SenderFeatureExtractor()
        self.structural_extractor = StructuralFeatureExtractor()

    def extract(self, email: dict) -> dict:
        """
        Extract all features from an email dictionary.

        Args:
            email: dict with keys: subject, sender, body, urls (optional)

        Returns:
            Flat feature dict
        """
        body = email.get("body", "")
        subject = email.get("subject", "")
        sender = email.get("sender", "")
        raw_urls_text = email.get("urls", "")

        # Extract URLs from body + any explicit url field
        urls_in_body = self.url_extractor.extract_urls_from_text(body)
        urls_explicit = re.findall(r"https?://\S+|www\.\S+", raw_urls_text)
        all_urls = list(set(urls_in_body + urls_explicit))

        features = {}
        features.update(self.url_extractor.extract_features(all_urls))
        features.update(self.keyword_extractor.extract_features(body, subject))
        features.update(self.sender_extractor.extract_features(sender))
        features.update(self.structural_extractor.extract_features(body, subject))

        return features

    def get_feature_names(self) -> list[str]:
        """Return list of all feature names."""
        dummy = {"body": "", "subject": "", "sender": "", "urls": ""}
        return list(self.extract(dummy).keys())
