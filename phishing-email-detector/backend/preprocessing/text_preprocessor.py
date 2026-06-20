"""
Email Preprocessing Module
Handles text cleaning, tokenization, stopword removal, and lemmatization.
"""

import re
import string
from typing import Optional
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from loguru import logger

# Download required NLTK data
def download_nltk_data():
    resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'punkt_tab']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            logger.warning(f"Could not download {resource}: {e}")

download_nltk_data()


class EmailPreprocessor:
    """
    Comprehensive email text preprocessor.
    Cleans, tokenizes, removes stopwords, and lemmatizes email content.
    """

    def __init__(self, language: str = "english"):
        self.language = language
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words(language))
        # Keep some important words that are usually stopwords
        self.stop_words -= {"not", "no", "never", "your", "our", "you", "we", "us"}
        logger.info("EmailPreprocessor initialized")

    def remove_html_tags(self, text: str) -> str:
        """Strip all HTML tags from email body."""
        try:
            soup = BeautifulSoup(text, "lxml")
            return soup.get_text(separator=" ")
        except Exception:
            return re.sub(r"<[^>]+>", " ", text)

    def remove_urls(self, text: str) -> str:
        """Remove URLs but record their presence (handled by feature extractor)."""
        url_pattern = re.compile(
            r"https?://\S+|www\.\S+|ftp://\S+", re.IGNORECASE
        )
        return url_pattern.sub(" URL_TOKEN ", text)

    def remove_email_addresses(self, text: str) -> str:
        """Replace email addresses with token."""
        email_pattern = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Z|a-z]{2,}\b")
        return email_pattern.sub(" EMAIL_TOKEN ", text)

    def remove_special_characters(self, text: str) -> str:
        """Remove punctuation and special symbols, keep meaningful tokens."""
        # Keep alphanumerics, spaces, and underscores (for tokens)
        text = re.sub(r"[^\w\s]", " ", text)
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def lowercase(self, text: str) -> str:
        """Convert text to lowercase."""
        return text.lower()

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text into words."""
        try:
            return word_tokenize(text)
        except Exception:
            return text.split()

    def remove_stopwords(self, tokens: list[str]) -> list[str]:
        """Remove common stopwords from token list."""
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]

    def lemmatize(self, tokens: list[str]) -> list[str]:
        """Lemmatize tokens to their root form."""
        return [self.lemmatizer.lemmatize(token) for token in tokens]

    def preprocess(self, text: str, keep_tokens: bool = False) -> str | list[str]:
        """
        Full preprocessing pipeline.

        Args:
            text: Raw email text
            keep_tokens: If True, return list of tokens; else joined string

        Returns:
            Cleaned text string or list of tokens
        """
        if not text or not isinstance(text, str):
            return [] if keep_tokens else ""

        # Step 1: Remove HTML
        text = self.remove_html_tags(text)
        # Step 2: Remove URLs (replace with token)
        text = self.remove_urls(text)
        # Step 3: Remove email addresses
        text = self.remove_email_addresses(text)
        # Step 4: Lowercase
        text = self.lowercase(text)
        # Step 5: Remove special characters
        text = self.remove_special_characters(text)
        # Step 6: Tokenize
        tokens = self.tokenize(text)
        # Step 7: Remove stopwords
        tokens = self.remove_stopwords(tokens)
        # Step 8: Lemmatize
        tokens = self.lemmatize(tokens)

        if keep_tokens:
            return tokens
        return " ".join(tokens)

    def preprocess_subject(self, subject: str) -> str:
        """Lighter preprocessing for email subject (preserve more context)."""
        if not subject:
            return ""
        subject = self.lowercase(subject)
        subject = self.remove_special_characters(subject)
        return subject.strip()

    def preprocess_batch(self, texts: list[str]) -> list[str]:
        """Process a batch of emails efficiently."""
        logger.info(f"Preprocessing batch of {len(texts)} emails")
        return [self.preprocess(text) for text in texts]


class EmailParser:
    """
    Parses raw email files (.eml) into structured components.
    """

    def parse_eml(self, raw_email: str) -> dict:
        """Extract subject, sender, body from raw .eml content."""
        import email as email_lib
        try:
            msg = email_lib.message_from_string(raw_email)
            subject = msg.get("Subject", "")
            sender = msg.get("From", "")
            body = ""
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain":
                        body += part.get_payload(decode=True).decode("utf-8", errors="ignore")
            else:
                body = msg.get_payload(decode=True).decode("utf-8", errors="ignore")
            return {"subject": subject, "sender": sender, "body": body}
        except Exception as e:
            logger.error(f"Failed to parse .eml: {e}")
            return {"subject": "", "sender": "", "body": raw_email}

    def parse_csv_row(self, row: dict) -> dict:
        """Normalize a CSV row into standard email dict."""
        return {
            "subject": str(row.get("subject", "") or ""),
            "sender": str(row.get("sender", "") or ""),
            "body": str(row.get("email_text", row.get("body", "")) or ""),
            "urls": str(row.get("url", "") or ""),
            "label": str(row.get("label", "") or "").strip().lower()
        }
