"""
Embedding calculation using OpenRouter API.
"""

import numpy as np
from typing import List, Union
from utils.openrouter_client import get_openrouter_client
from utils.retry import retry_with_backoff
from openai import OpenAI


class EmbeddingCalculator:
    """Calculates embeddings for text using OpenRouter API."""
    
    def __init__(
        self, 
        model_name: str = "openai/text-embedding-3-small",
        client: OpenAI = None
    ):
        """
        Initialize the embedding calculator.
        
        Args:
            model_name: OpenRouter embedding model name
            client: Optional OpenRouter client (creates one if not provided)
        """
        self.client = client or get_openrouter_client()
        self.model_name = model_name
    
    def encode(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Encode text(s) into embeddings.
        
        Args:
            text: Single string or list of strings
            
        Returns:
            numpy array of embeddings
        """
        if isinstance(text, str):
            text = [text]
        
        # Get metadata from client if available
        extra_headers = getattr(self.client, '_openrouter_metadata', {})
        
        def make_request():
            return self.client.embeddings.create(
                model=self.model_name,
                input=text,
                encoding_format="float",
                extra_headers=extra_headers
            )
        
        # Retry with exponential backoff for rate limits
        response = retry_with_backoff(make_request)
        
        embeddings = [item.embedding for item in response.data]
        embeddings_array = np.array(embeddings)
        
        return embeddings_array[0] if len(embeddings_array) == 1 else embeddings_array
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """
        Encode a batch of texts efficiently.
        
        Args:
            texts: List of strings to encode
            
        Returns:
            numpy array of embeddings
        """
        return self.encode(texts)

