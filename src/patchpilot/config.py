"""Configuration, environment secret loading, and Git cleanliness checks."""

from __future__ import annotations

import os
import subprocess
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

from patchpilot.models import ProjectConfig


class ConfigError(RuntimeError):
    """Raised when repository configuration or required environment setup is invalid."""


class MissingAPIKeyError(ConfigError):
    """Raised when the configured LLM provider API key is missing."""


class GitDirtyError(ConfigError):
    """Raised when a Git repository has uncommitted changes and `allow_dirty=False`."""


def _is_placeholder_secret(value: str) -> bool:
    """Detect common template values so they are not sent to provider APIs."""
    normalized = value.strip().lower()
    return (
        not normalized
        or normalized.startswith(("your_", "your-", "replace_me", "replace-me"))
        or normalized in {"changeme", "change_me", "example", "placeholder"}
    )


def load_env_files(repo_path: Path | None = None) -> None:
    """Load environment variables from `<repo_path>/.env` and current working `.env`."""
    if repo_path is not None:
        repo_env = repo_path.resolve() / ".env"
        if repo_env.is_file():
            load_dotenv(dotenv_path=repo_env, override=False)
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        load_dotenv(dotenv_path=cwd_env, override=False)


_DEFAULT_GEMINI_MODELS = {"", "gemini-2.5-flash", "gemini-3.5-flash-lite"}
_DEFAULT_OPENAI_MODELS = {"", "gpt-4o-mini", "qwen2.5-coder:7b"}


def _apply_env_model_override(cfg: ProjectConfig, has_explicit_model: bool) -> ProjectConfig:
    """Apply GEMINI_MODEL / OPENAI_MODEL / LOCAL_LLM_MODEL when no custom model overrides them."""
    provider = cfg.llm_provider.strip().lower()
    if provider == "gemini":
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        defaults = _DEFAULT_GEMINI_MODELS
    elif provider == "local":
        env_model = (os.getenv("LOCAL_LLM_MODEL") or os.getenv("OPENAI_MODEL") or "").strip()
        defaults = _DEFAULT_OPENAI_MODELS | _DEFAULT_GEMINI_MODELS
        if not env_model and (not has_explicit_model or cfg.model_name.strip() in _DEFAULT_GEMINI_MODELS):
            return cfg.model_copy(update={"model_name": "qwen2.5-coder:7b"})
    else:
        env_model = os.getenv("OPENAI_MODEL", "").strip()
        defaults = _DEFAULT_OPENAI_MODELS

    if not env_model:
        return cfg

    if not has_explicit_model or cfg.model_name.strip() in defaults:
        return cfg.model_copy(update={"model_name": env_model})
    return cfg


def load_config(repo_path: str | Path = ".") -> ProjectConfig:
    """Load `.patchpilot.toml` from `repo_path`, falling back to `ProjectConfig` defaults."""
    root = Path(repo_path).resolve()
    load_env_files(root)

    toml_path = root / ".patchpilot.toml"
    if not toml_path.is_file():
        cfg = ProjectConfig()
        env_provider = os.getenv("PATCHPILOT_PROVIDER", "").strip().lower()
        if env_provider in {"gemini", "openai", "local"}:
            cfg = cfg.model_copy(update={"llm_provider": env_provider})
        return _apply_env_model_override(cfg, has_explicit_model=False)

    try:
        with toml_path.open("rb") as fh:
            raw = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {toml_path}: {exc}") from exc

    section = raw.get("patchpilot", raw)
    cfg = ProjectConfig.model_validate(section)
    if not (isinstance(section, dict) and "llm_provider" in section):
        env_provider = os.getenv("PATCHPILOT_PROVIDER", "").strip().lower()
        if env_provider in {"gemini", "openai", "local"}:
            cfg = cfg.model_copy(update={"llm_provider": env_provider})
    has_explicit = isinstance(section, dict) and "model_name" in section
    return _apply_env_model_override(cfg, has_explicit_model=has_explicit)


def write_default_config(
    repo_path: str | Path,
    config: ProjectConfig | None = None,
    force: bool = False,
) -> Path:
    """Write `.patchpilot.toml` inside `repo_path` and return the created file path."""
    root = Path(repo_path).resolve()
    target = root / ".patchpilot.toml"
    if target.exists() and not force:
        raise FileExistsError(f"{target} already exists (pass force=True to overwrite).")

    cfg = config or ProjectConfig()
    excludes = ", ".join(f'"{entry}"' for entry in cfg.exclude_dirs)
    content = (
        "[patchpilot]\n"
        f'llm_provider = "{cfg.llm_provider}"\n'
        f'model_name = "{cfg.model_name}"\n'
        f'test_command = "{cfg.test_command}"\n'
        f"max_retries = {cfg.max_retries}\n"
        f'sandbox_mode = "{cfg.sandbox_mode}"\n'
        f'sandbox_image = "{cfg.sandbox_image}"\n'
        f"exclude_dirs = [{excludes}]\n"
    )
    target.write_text(content, encoding="utf-8")
    return target


def _normalize_base_url(raw_url: str) -> str:
    """Ensure a local LLM base URL has an HTTP(S) scheme and `/v1` API path."""
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    parsed = urlsplit(cleaned)
    if not parsed.path or parsed.path == "/":
        cleaned = f"{cleaned.rstrip('/')}/v1"
    return cleaned.rstrip("/")


def get_base_url(provider: str, repo_path: str | Path | None = None) -> str | None:
    """Return custom/local OpenAI-compatible base URL when configured."""
    load_env_files(Path(repo_path) if repo_path is not None else None)
    normalized = provider.strip().lower()
    if normalized == "local":
        raw = (
            os.getenv("LOCAL_LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "http://localhost:11434/v1"
        )
        return _normalize_base_url(raw)
    if normalized == "openai":
        raw = os.getenv("OPENAI_BASE_URL") or ""
        base = _normalize_base_url(raw)
        return base or None
    return None


def get_api_key(provider: str, repo_path: str | Path | None = None) -> str:
    """Return the API key for `provider` or raise a clear `MissingAPIKeyError`."""
    load_env_files(Path(repo_path) if repo_path is not None else None)
    normalized = provider.strip().lower()

    if normalized == "gemini":
        key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if _is_placeholder_secret(key):
            raise MissingAPIKeyError(
                "A usable Gemini API key is not configured. Set GEMINI_API_KEY (or "
                "GOOGLE_API_KEY) in the repository's `.env` file or your environment. "
                "Replace the example placeholder with a real key before running PatchPilot."
            )
        return key

    if normalized == "local":
        key = (os.getenv("LOCAL_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
        return "local" if _is_placeholder_secret(key) else key

    if normalized == "openai":
        key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if get_base_url("openai", repo_path=repo_path):
            return "local" if _is_placeholder_secret(key) else key
        if _is_placeholder_secret(key):
            raise MissingAPIKeyError(
                "A usable OpenAI API key is not configured. Set OPENAI_API_KEY in the "
                "repository's `.env` file or your environment. Replace the example "
                "placeholder with a real key before running PatchPilot."
            )
        return key

    raise ConfigError(
        f"Unsupported llm_provider: {provider!r}. Expected 'gemini', 'openai', or 'local'."
    )


def ensure_clean_git(repo_path: str | Path, allow_dirty: bool = False) -> None:
    """Ensure `repo_path` has no uncommitted Git changes unless `allow_dirty=True`."""
    if allow_dirty:
        return

    root = Path(repo_path).resolve()
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return

    status = subprocess.run(
        ["git", "status", "--porcelain", "--", "."],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if status.returncode == 0 and status.stdout.strip():
        raise GitDirtyError(
            "Git working tree has uncommitted changes. Commit/stash your changes, "
            "use --dry-run, or pass --allow-dirty."
        )
