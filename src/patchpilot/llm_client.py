"""Unified Gemini & OpenAI client enforcing Pydantic structured outputs."""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel

from patchpilot.config import get_api_key
from patchpilot.models import ProjectConfig

T = TypeVar("T", bound=BaseModel)


class LLMClientError(RuntimeError):
    """Raised when an LLM request fails or returns an unparseable response."""


def _actionable_error(provider: str, model_name: str, exc: Exception) -> str:
    """Translate common provider failures into a useful next step."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    try:
        status = int(status)
    except (TypeError, ValueError):
        status = None

    prefix = f"LLM request failed for provider={provider!r}, model={model_name!r}."
    error_text = f"{type(exc).__name__} {exc}".lower()
    is_rate_limit = status == 429 or any(
        marker in error_text
        for marker in ("rate limit", "ratelimit", "resource_exhausted", "quota")
    )
    if is_rate_limit:
        return (
            f"{prefix} The provider rate limit or quota was reached. Wait briefly, "
            "check the provider's quota, then retry."
        )
    if status in {401, 403}:
        return (
            f"{prefix} The provider rejected the credentials or model access. Check "
            f"the {provider} API key and that the account can use {model_name!r}."
        )
    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
        return f"{prefix} The request timed out. Check the network and retry."
    if isinstance(exc, ConnectionError) or "connection" in type(exc).__name__.lower():
        return f"{prefix} Could not connect to the provider. Check the network and retry."
    return f"{prefix} Check the provider status, model name, and request details: {exc}"


def _resolve_model_name(provider: str, configured_model: str) -> str:
    """Return `configured_model` or a sensible default for `provider`."""
    cleaned = configured_model.strip()
    if cleaned:
        return cleaned
    return "gemini-2.5-flash" if provider == "gemini" else "gpt-4o-mini"


def _call_gemini(
    api_key: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
) -> T:
    """Call Google Gemini with strict JSON schema output."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=response_model,
        ),
    )
    if getattr(response, "parsed", None) is not None and isinstance(
        response.parsed, response_model
    ):
        return response.parsed

    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        raise LLMClientError("Gemini returned an empty response.")
    return response_model.model_validate_json(raw_text)


def _call_openai(
    api_key: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
) -> T:
    """Call OpenAI Chat Completions with Pydantic structured output parsing."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    completion = client.chat.completions.parse(
        model=model_name,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=response_model,
    )
    message = completion.choices[0].message
    if message.parsed is not None:
        return message.parsed

    content = (message.content or "").strip()
    if not content:
        raise LLMClientError("OpenAI returned an empty response.")
    return response_model.model_validate_json(content)


def generate_structured(
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    config: ProjectConfig | None = None,
) -> T:
    """Send a prompt to the configured LLM and return a validated Pydantic model."""
    cfg = config or ProjectConfig()
    provider = cfg.llm_provider.strip().lower()
    api_key = get_api_key(provider)
    model_name = _resolve_model_name(provider, cfg.model_name)

    try:
        if provider == "gemini":
            return _call_gemini(
                api_key, model_name, system_prompt, user_prompt, response_model
            )
        if provider == "openai":
            return _call_openai(
                api_key, model_name, system_prompt, user_prompt, response_model
            )
    except LLMClientError:
        raise
    except Exception as exc:
        raise LLMClientError(_actionable_error(provider, model_name, exc)) from exc

    raise LLMClientError(
        f"Unsupported llm_provider: {cfg.llm_provider!r}. Expected 'gemini' or 'openai'."
    )
