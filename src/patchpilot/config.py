"""Configuration, environment secret loading, and Git cleanliness checks."""

from __future__ import annotations

import os
import subprocess
import tomllib
from pathlib import Path

from dotenv import load_dotenv

from patchpilot.models import ProjectConfig


class ConfigError(RuntimeError):
    """Raised when repository configuration or required environment setup is invalid."""


class MissingAPIKeyError(ConfigError):
    """Raised when the configured LLM provider API key is missing."""


class GitDirtyError(ConfigError):
    """Raised when a Git repository has uncommitted changes and `allow_dirty=False`."""


def load_env_files(repo_path: Path | None = None) -> None:
    """Load environment variables from `<repo_path>/.env` and current `.env`."""
    if repo_path is not None:
        repo_env = repo_path.resolve() / ".env"
        if repo_env.is_file():
            load_dotenv(repo_env, override=False)
    load_dotenv(override=False)


def load_config(repo_path: str | Path = ".") -> ProjectConfig:
    """Load `.patchpilot.toml` from `repo_path`, falling back to `ProjectConfig` defaults."""
    root = Path(repo_path).resolve()
    load_env_files(root)

    toml_path = root / ".patchpilot.toml"
    if not toml_path.is_file():
        return ProjectConfig()

    try:
        with toml_path.open("rb") as fh:
            raw = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {toml_path}: {exc}") from exc

    section = raw.get("patchpilot", raw)
    return ProjectConfig.model_validate(section)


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
        f"exclude_dirs = [{excludes}]\n"
    )
    target.write_text(content, encoding="utf-8")
    return target


def get_api_key(provider: str, repo_path: str | Path | None = None) -> str:
    """Return the API key for `provider` or raise a clear `MissingAPIKeyError`."""
    load_env_files(Path(repo_path) if repo_path is not None else None)
    normalized = provider.strip().lower()

    if normalized == "gemini":
        key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if not key:
            raise MissingAPIKeyError(
                "Missing GEMINI_API_KEY. Copy `.env.example` to `.env` or export "
                "GEMINI_API_KEY before running PatchPilot with provider='gemini'."
            )
        return key

    if normalized == "openai":
        key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not key:
            raise MissingAPIKeyError(
                "Missing OPENAI_API_KEY. Copy `.env.example` to `.env` or export "
                "OPENAI_API_KEY before running PatchPilot with provider='openai'."
            )
        return key

    raise ConfigError(
        f"Unsupported llm_provider: {provider!r}. Expected 'gemini' or 'openai'."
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
