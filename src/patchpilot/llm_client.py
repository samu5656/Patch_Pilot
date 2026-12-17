"""Unified Gemini & OpenAI client enforcing Pydantic structured outputs."""

from __future__ import annotations

import contextvars
import json
import os
import re
import time
from contextlib import contextmanager
from typing import Iterator, TypeVar

from pydantic import BaseModel, Field

from patchpilot.config import get_api_key, get_base_url
from patchpilot.models import ProjectConfig

T = TypeVar("T", bound=BaseModel)


class LLMUsageStats(BaseModel):
    """Aggregated token, call-count, latency, and estimated cost metrics."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    providers_used: list[str] = Field(default_factory=list)


_ACTIVE_USAGE_TRACKER: contextvars.ContextVar[LLMUsageStats | None] = (
    contextvars.ContextVar("patchpilot_llm_usage", default=None)
)

# Rough per-1M-token USD pricing estimates for common cloud models; local is $0.
_MODEL_PRICE_PER_1M: dict[str, tuple[float, float]] = {
    "gemini": (0.10, 0.40),
    "openai": (0.15, 0.60),
    "local": (0.0, 0.0),
}


@contextmanager
def track_llm_usage() -> Iterator[LLMUsageStats]:
    """Context manager accumulating LLM token/latency metrics for all nested calls."""
    stats = LLMUsageStats()
    token = _ACTIVE_USAGE_TRACKER.set(stats)
    try:
        yield stats
    finally:
        _ACTIVE_USAGE_TRACKER.reset(token)


def _record_usage(
    provider: str,
    prompt_tokens: int,
    completion_tokens: int,
    elapsed_seconds: float,
) -> None:
    """Record metrics into the active `track_llm_usage()` context, if any."""
    tracker = _ACTIVE_USAGE_TRACKER.get()
    if tracker is None:
        return
    tracker.calls += 1
    tracker.prompt_tokens += max(0, prompt_tokens)
    tracker.completion_tokens += max(0, completion_tokens)
    tracker.total_tokens += max(0, prompt_tokens) + max(0, completion_tokens)
    tracker.latency_seconds = round(tracker.latency_seconds + max(0.0, elapsed_seconds), 4)
    in_price, out_price = _MODEL_PRICE_PER_1M.get(provider, (0.0, 0.0))
    call_cost = (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0
    tracker.estimated_cost_usd = round(tracker.estimated_cost_usd + call_cost, 6)
    if provider not in tracker.providers_used:
        tracker.providers_used.append(provider)


def _estimate_tokens(text: str) -> int:
    """Fallback character-based token estimate when provider usage is omitted."""
    return max(1, len(text) // 4) if text else 0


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
        result = response.parsed
        raw_text = (getattr(response, "text", None) or result.model_dump_json()).strip()
    else:
        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise LLMClientError("Gemini returned an empty response.")
        result = response_model.model_validate_json(raw_text)

    usage = getattr(response, "usage_metadata", None)
    prompt_toks = int(getattr(usage, "prompt_token_count", 0) or 0)
    comp_toks = int(getattr(usage, "candidates_token_count", 0) or 0)
    if not prompt_toks and not comp_toks:
        prompt_toks = _estimate_tokens(f"{system_prompt}\n{user_prompt}")
        comp_toks = _estimate_tokens(raw_text)
    _record_usage("gemini", prompt_toks, comp_toks, 0.0)
    return result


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

    provider_label = "local" if base_url else "openai"
    try:
        completion = client.chat.completions.parse(
            model=model_name,
            temperature=0.0,
            messages=messages,
            response_format=response_model,
        )
        message = completion.choices[0].message
        usage = getattr(completion, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        if message.parsed is not None:
            if not p_tok and not c_tok:
                p_tok = _estimate_tokens(f"{system_prompt}\n{user_prompt}")
                c_tok = _estimate_tokens(message.parsed.model_dump_json())
            _record_usage(provider_label, p_tok, c_tok, 0.0)
            return message.parsed
        content = _strip_json_fences(message.content or "")
        if content:
            if not p_tok and not c_tok:
                p_tok = _estimate_tokens(f"{system_prompt}\n{user_prompt}")
                c_tok = _estimate_tokens(content)
            _record_usage(provider_label, p_tok, c_tok, 0.0)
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
    fb_usage = getattr(fallback, "usage", None)
    p_tok = int(getattr(fb_usage, "prompt_tokens", 0) or 0) or _estimate_tokens(
        f"{fallback_system}\n{user_prompt}"
    )
    c_tok = int(getattr(fb_usage, "completion_tokens", 0) or 0) or _estimate_tokens(raw)
    _record_usage(provider_label, p_tok, c_tok, 0.0)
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

    start = time.perf_counter()
    try:
        if provider == "gemini":
            result = _call_gemini(
                api_key, model_name, system_prompt, user_prompt, response_model
            )
        elif provider in {"openai", "local"}:
            if base_url:
                result = _call_openai(
                    api_key,
                    model_name,
                    system_prompt,
                    user_prompt,
                    response_model,
                    base_url=base_url,
                )
            else:
                result = _call_openai(
                    api_key, model_name, system_prompt, user_prompt, response_model
                )
        else:
            raise LLMClientError(
                f"Unsupported llm_provider: {cfg.llm_provider!r}. Expected 'gemini', 'openai', or 'local'."
            )
    except LLMClientError:
        raise
    except Exception as exc:
        raise LLMClientError(_actionable_error(provider, model_name, exc)) from exc

    tracker = _ACTIVE_USAGE_TRACKER.get()
    if tracker is not None:
        elapsed = time.perf_counter() - start
        tracker.latency_seconds = round(tracker.latency_seconds + elapsed, 4)
    return result
