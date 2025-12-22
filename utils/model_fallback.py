"""
Model fallback mechanism for handling rate limits.
"""

from typing import List, Optional
from openai import RateLimitError


# List of free models ordered by preference (less popular = better rate limits)
FREE_MODELS = [
    "meta-llama/llama-3.2-3b-instruct:free",
    "google/gemini-flash-1.5-8b:free",
    "mistralai/mistral-7b-instruct:free",
    "google/gemini-2.0-flash-exp:free",  # Most popular, worst rate limits
]

# Fallback models if all free models fail
FALLBACK_MODELS = [
    "openai/gpt-4o-mini",  # Paid but very reliable
    "anthropic/claude-3-haiku",  # Paid alternative
]


def get_model_with_fallback(
    preferred_model: str,
    failed_models: Optional[List[str]] = None
) -> str:
    """
    Get a model with fallback mechanism.
    
    Args:
        preferred_model: The preferred model to use
        failed_models: List of models that have failed (rate limited)
        
    Returns:
        A model name that hasn't failed yet
    """
    failed_models = failed_models or []
    
    # Try preferred model first if not failed
    if preferred_model not in failed_models:
        return preferred_model
    
    # Try other free models
    for model in FREE_MODELS:
        if model not in failed_models:
            return model
    
    # If all free models failed, suggest paid models
    for model in FALLBACK_MODELS:
        if model not in failed_models:
            print(f"⚠️  All free models rate limited. Consider using: {model}")
            return model
    
    # Last resort: return preferred model anyway
    return preferred_model


def is_rate_limit_error(error: Exception) -> bool:
    """Check if error is a rate limit error."""
    if isinstance(error, RateLimitError):
        return True
    error_str = str(error).lower()
    return "rate" in error_str or "429" in error_str or "limit" in error_str

