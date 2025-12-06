"""
API Client for the CSE 476 LLM endpoint.

Handles all communication with the provided LLM API.
"""

import os
import time
import requests
from typing import Optional, Dict, Any, List


class LLMClient:
    """Client for interacting with the CSE 476 LLM API."""

    def __init__(
        self,
        api_key: str = "cse476",
        api_base: str = "http://10.4.58.53:41701/v1",
        model: str = "bens_model",
        default_timeout: int = 60,
        retry_attempts: int = 3,
        retry_delay: float = 1.0
    ):
        self.api_key = api_key
        self.api_base = api_base
        self.model = model
        self.default_timeout = default_timeout
        self.retry_attempts = retry_attempts
        self.retry_delay = retry_delay
        self.call_count = 0

    def chat(
        self,
        prompt: str,
        system: str = "You are a helpful assistant.",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Send a chat completion request to the API.

        Args:
            prompt: The user message/prompt
            system: System message for the model
            temperature: Sampling temperature (0.0 = deterministic)
            max_tokens: Maximum tokens in response
            timeout: Request timeout in seconds

        Returns:
            Dict with keys: ok, text, raw, status, error
        """
        url = f"{self.api_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        timeout = timeout or self.default_timeout

        for attempt in range(self.retry_attempts):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
                self.call_count += 1

                if resp.status_code == 200:
                    data = resp.json()
                    text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                    return {
                        "ok": True,
                        "text": text,
                        "raw": data,
                        "status": resp.status_code,
                        "error": None
                    }
                else:
                    error_text = resp.text
                    try:
                        error_text = str(resp.json())
                    except:
                        pass

                    # Retry on server errors
                    if resp.status_code >= 500 and attempt < self.retry_attempts - 1:
                        time.sleep(self.retry_delay * (attempt + 1))
                        continue

                    return {
                        "ok": False,
                        "text": None,
                        "raw": None,
                        "status": resp.status_code,
                        "error": error_text
                    }

            except requests.RequestException as e:
                if attempt < self.retry_attempts - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                    continue
                return {
                    "ok": False,
                    "text": None,
                    "raw": None,
                    "status": -1,
                    "error": str(e)
                }

        return {
            "ok": False,
            "text": None,
            "raw": None,
            "status": -1,
            "error": "Max retries exceeded"
        }

    def reset_call_count(self):
        """Reset the API call counter."""
        self.call_count = 0

    def get_call_count(self) -> int:
        """Get the current API call count."""
        return self.call_count
