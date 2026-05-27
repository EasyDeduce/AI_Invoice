"""Text preprocessing used consistently during training and prediction."""

from __future__ import annotations

import re

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_NON_WORD_PATTERN = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_invoice_text(text: str) -> str:
    """Normalize invoice text before vectorization."""
    normalized = str(text or "").lower()
    normalized = _URL_PATTERN.sub(" ", normalized)
    normalized = _NON_WORD_PATTERN.sub(" ", normalized)
    normalized = _WHITESPACE_PATTERN.sub(" ", normalized).strip()
    return normalized


def clean_text_batch(texts: list[str]) -> list[str]:
    """Apply invoice text cleanup to a batch of texts."""
    return [clean_invoice_text(text) for text in texts]

