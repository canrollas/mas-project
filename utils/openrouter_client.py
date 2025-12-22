"""
OpenRouter client setup utility.
"""

import os
from openai import OpenAI
from typing import Optional
from dotenv import load_dotenv
load_dotenv()

def get_openrouter_client(
    api_key: Optional[str] = None,
    site_url: Optional[str] = None,
    site_name: Optional[str] = None
) -> OpenAI:
    """
    Get OpenRouter client instance.
    
    Args:
        api_key: OpenRouter API key (defaults to OPENROUTER_API_KEY env var)
        site_url: Optional site URL for rankings
        site_name: Optional site name for rankings
        
    Returns:
        OpenAI client configured for OpenRouter
    """
    api_key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found in environment variables")
    
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    
    # Store metadata for embedding calls
    client._openrouter_metadata = {
        "HTTP-Referer": site_url or os.getenv("OPENROUTER_SITE_URL", ""),
        "X-Title": site_name or os.getenv("OPENROUTER_SITE_NAME", "BDI Multi-Agent System")
    }
    
    return client

