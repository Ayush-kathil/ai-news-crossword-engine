"""LLM client abstraction with bounded retries, timeouts, and deterministic mock support."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, TypeVar

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from src.core.config import AppConfig
from src.core.exceptions import ConfigurationError, LLMClientError
from src.core.logging import get_logger

T = TypeVar("T", bound=BaseModel)
logger = get_logger("llm_client")


class LLMClient(ABC):
    """Abstract interface for structured and text LLM generation."""

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        system_prompt: str = "",
        temperature: float = 0.2,
    ) -> T:
        """Generate a response validated against *response_model*."""


class DeterministicMockLLMClient(LLMClient):
    """Deterministic mock LLM client for automated unit/integration/acceptance tests."""

    def __init__(
        self,
        handlers: dict[type[BaseModel], Callable[[str, str], BaseModel]] | None = None,
    ) -> None:
        self._handlers: dict[type[BaseModel], Callable[[str, str], BaseModel]] = (
            handlers or {}
        )
        self.calls: list[dict[str, Any]] = []

    def register_handler(
        self,
        response_model: type[T],
        handler: Callable[[str, str], T],
    ) -> None:
        """Register a deterministic handler for a given Pydantic response model."""
        self._handlers[response_model] = handler  # type: ignore[assignment]

    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        system_prompt: str = "",
        temperature: float = 0.2,
    ) -> T:
        self.calls.append(
            {
                "response_model": response_model.__name__,
                "system_prompt": system_prompt,
                "prompt": prompt,
                "temperature": temperature,
            }
        )
        handler = self._handlers.get(response_model)
        if handler is None:
            raise LLMClientError(
                f"No deterministic mock handler registered for {response_model.__name__}."
            )
        result = handler(prompt, system_prompt)
        if not isinstance(result, response_model):
            return response_model.model_validate(result)
        return result


class OpenAICompatibleLLMClient(LLMClient):
    """OpenAI Chat Completions client using httpx with bounded retries and timeouts."""

    def __init__(
        self,
        api_key: SecretStr,
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._base_url = base_url.rstrip("/")

    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        system_prompt: str = "",
        temperature: float = 0.2,
    ) -> T:
        schema_json = json.dumps(response_model.model_json_schema())
        full_system = (
            f"{system_prompt}\n\n"
            f"Respond ONLY with valid JSON matching this JSON schema:\n{schema_json}"
        ).strip()

        payload = {
            "model": self._model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": full_system},
                {"role": "user", "content": prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(
                        f"{self._base_url}/chat/completions",
                        json=payload,
                        headers=headers,
                    )
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                return response_model.model_validate(parsed)
            except (httpx.HTTPError, KeyError, IndexError, json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                logger.warning(
                    "LLM request attempt %d/%d failed for %s: %s",
                    attempt,
                    self._max_retries,
                    response_model.__name__,
                    type(exc).__name__,
                )
                if attempt < self._max_retries:
                    time.sleep(min(2.0 * attempt, 5.0))

        raise LLMClientError(
            f"OpenAI request failed after {self._max_retries} attempts: {type(last_error).__name__}"
        ) from last_error


class GeminiLLMClient(LLMClient):
    """Google Gemini REST client using httpx with bounded retries and timeouts."""

    def __init__(
        self,
        api_key: SecretStr,
        model: str = "gemini-2.0-flash",
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._max_retries = max_retries

    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        system_prompt: str = "",
        temperature: float = 0.2,
    ) -> T:
        schema_json = json.dumps(response_model.model_json_schema())
        combined_prompt = (
            f"{system_prompt}\n\n"
            f"Respond ONLY with valid JSON matching this JSON schema:\n{schema_json}\n\n"
            f"User request:\n{prompt}"
        ).strip()

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:generateContent"
        )
        payload = {
            "contents": [{"parts": [{"text": combined_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        headers = {
            "x-goog-api-key": self._api_key.get_secret_value(),
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                content = response.json()["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(content)
                return response_model.model_validate(parsed)
            except (httpx.HTTPError, KeyError, IndexError, json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                logger.warning(
                    "Gemini request attempt %d/%d failed for %s: %s",
                    attempt,
                    self._max_retries,
                    response_model.__name__,
                    type(exc).__name__,
                )
                if attempt < self._max_retries:
                    time.sleep(min(2.0 * attempt, 5.0))

        raise LLMClientError(
            f"Gemini request failed after {self._max_retries} attempts: {type(last_error).__name__}"
        ) from last_error


def build_llm_client(config: AppConfig) -> LLMClient:
    """Factory returning the configured LLMClient implementation."""
    if config.llm_provider == "mock":
        return DeterministicMockLLMClient()
    if config.llm_provider == "openai":
        if config.openai_api_key is None:
            raise ConfigurationError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        return OpenAICompatibleLLMClient(
            api_key=config.openai_api_key,
            model=config.llm_model,
            timeout_seconds=config.request_timeout_seconds,
            max_retries=config.max_retries,
        )
    if config.llm_provider == "gemini":
        if config.gemini_api_key is None:
            raise ConfigurationError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        return GeminiLLMClient(
            api_key=config.gemini_api_key,
            model=config.llm_model,
            timeout_seconds=config.request_timeout_seconds,
            max_retries=config.max_retries,
        )
    raise ConfigurationError(f"Unsupported LLM provider: {config.llm_provider}")
