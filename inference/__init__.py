"""Stable, model-independent interface for Sign2Speech inference."""

from .service import translate
from .types import TranslateOptions, TranslationResult

__all__ = ["TranslateOptions", "TranslationResult", "translate"]
