"""Unified Gemini & OpenAI client enforcing Pydantic structured outputs."""

from __future__ import annotations

import json
import os
import re
from typing import TypeVar

from pydantic import BaseModel

from patchpilot.config import get_api_key, get_base_url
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
    """Return `configured_model`, env override, or a sensible default for `provider`."""
    cleaned = configured_model.strip()
    if provider == "gemini":
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        if env_model and cleaned in {"", "gemini-2.5-flash", "gemini-3.5-flash-lite"}:
            return env_model
        return cleaned or "gemini-3.5-flash-lite"

    if provider == "local":
        env_model = (os.getenv("LOCAL_LLM_MODEL") or os.getenv("OPENAI_MODEL") or "").strip()
        if env_model and cleaned in {"", "gemini-2.5-flash", "gemini-3.5-flash-lite", "qwen2.5-coder:7b"}:
            return env_model
        if cleaned and cleaned not in {"gemini-2.5-flash", "gemini-3.5-flash-lite"}:
            return cleaned
        return env_model or "qwen2.5-coder:7b"

    env_model = os.getenv("OPENAI_MODEL", "").strip()
    if env_model and cleaned in {"", "gemini-2.5-flash", "gemini-3.5-flash-lite", "gpt-4o-mini"}:
        return env_model
    return cleaned or "gpt-4o-mini"


def _strip_json_fences(raw_text: str) -> str:
    """Strip `<think>` blocks, markdown code fences, and surrounding prose from JSON."""
    cleaned = re.sub(
        r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE
    ).strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if match:
        cleaned = match.group(1).strip()
    if not cleaned.startswith(("{", "[")):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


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
    base_url: str | None = None,
) -> T:
    """Call OpenAI or an OpenAI-compatible local LLM with structured JSON parsing."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        completion = client.chat.completions.parse(
            model=model_name,
            temperature=0.0,
            messages=messages,
            response_format=response_model,
        )
        message = completion.choices[0].message
        if message.parsed is not None:
            return message.parsed
        content = _strip_json_fences(message.content or "")
        if content:
            return response_model.model_validate_json(content)
    except Exception:
        # Cloud OpenAI always supports `.parse`; only fall back for local endpoints.
        if not base_url:
            raise

    schema_json = json.dumps(response_model.model_json_schema(), indent=2)
    fallback_system = (
        f"{system_prompt}\n\n"
        "Respond ONLY with valid JSON matching this JSON schema:\n"
        f"{schema_json}"
    )
    fallback = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        messages=[
            {"role": "system", "content": fallback_system},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw = _strip_json_fences(fallback.choices[0].message.content or "")
    if not raw:
        raise LLMClientError("Local LLM returned an empty response.")
    return response_model.model_validate_json(raw)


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
    base_url = get_base_url(provider)

    try:
        if provider == "gemini":
            return _call_gemini(
                api_key, model_name, system_prompt, user_prompt, response_model
            )
        if provider in {"openai", "local"}:
            if base_url:
                return _call_openai(
                    api_key,
                    model_name,
                    system_prompt,
                    user_prompt,
                    response_model,
                    base_url=base_url,
                )
            return _call_openai(
                api_key, model_name, system_prompt, user_prompt, response_model
            )
    except LLMClientError:
        raise
    except Exception as exc:
        raise LLMClientError(_actionable_error(provider, model_name, exc)) from exc

    raise LLMClientError(
        f"Unsupported llm_provider: {cfg.llm_provider!r}. Expected 'gemini', 'openai', or 'local'."
    )
