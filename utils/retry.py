"""
Retry utility with exponential backoff for handling rate limits.
"""

import time
from typing import Callable, TypeVar, Any
from openai import RateLimitError, APIError

T = TypeVar('T')


def retry_with_backoff(
    func: Callable[[], T],
    max_retries: int = 3,
    initial_delay: float = 5.0,
    max_delay: float = 120.0,
    backoff_factor: float = 2.5,
    exceptions: tuple = (RateLimitError, APIError),
    silent: bool = False
) -> T:
    """
    Retry a function with exponential backoff.
    
    Args:
        func: Function to retry
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        backoff_factor: Factor to multiply delay by on each retry
        exceptions: Tuple of exceptions to catch and retry on
        
    Returns:
        Result of the function call
        
    Raises:
        Last exception if all retries fail
    """
    delay = initial_delay
    last_exception = None
    
    for attempt in range(max_retries):
        try:
            return func()
        except exceptions as e:
            last_exception = e
            if attempt < max_retries - 1:
                # Check if error message contains rate limit info
                error_msg = str(e)
                if not silent:
                    if "rate" in error_msg.lower() or "429" in error_msg:
                        print(f"⏳ Rate limit - waiting {delay:.0f}s... ({attempt + 1}/{max_retries})")
                    else:
                        print(f"⚠️  API error - retrying in {delay:.0f}s... ({attempt + 1}/{max_retries})")
                
                time.sleep(min(delay, max_delay))
                delay *= backoff_factor
            else:
                if not silent:
                    print(f"❌ Max retries reached. Last error: {e}")
                raise
    
    # Should never reach here, but just in case
    if last_exception:
        raise last_exception

