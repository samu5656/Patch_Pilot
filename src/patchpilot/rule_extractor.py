"""Stage 1: Changelog loader, HTML cleaner, and structured LLM rule extractor."""

from __future__ import annotations

import json
import logging
import re
import warnings
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

from patchpilot.llm_client import generate_structured
from patchpilot.models import MigrationRule, ProjectConfig, RuleSet

logger = logging.getLogger(__name__)

_MAX_CHANGELOG_CHARS = 60_000
_NOISE_TAGS = ("script", "style", "nav", "footer", "header", "aside", "noscript")

_EXTRACTION_SYSTEM_PROMPT = """\
You are a senior software migration analyst.
Extract ONLY concrete, breaking API changes from the provided changelog or migration guide.

For each breaking change, produce a MigrationRule with:
- rule_id: Sequential ID like "RULE-001", "RULE-002".
- old_symbol: Exact deprecated function, class, or method name (e.g. "charge_card").
- new_symbol: Exact replacement symbol name (e.g. "create_payment").
- transformation_logic: Clear step-by-step instructions covering changed arguments,
  renamed parameters, unit conversions, and return value changes for callers.
- source_quote: Exact verbatim sentence or snippet from the changelog justifying the rule.

Do not invent rules that are not supported by the text. If there are no breaking changes,
return an empty rules list.
"""


class ChangelogTruncatedWarning(UserWarning):
    """The changelog exceeded the supported prompt size and was truncated."""


def clean_html_to_text(html: str) -> str:
    """Strip navigation/script boilerplate from HTML and normalize whitespace."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_NOISE_TAGS):
        tag.decompose()

    raw_text = soup.get_text(separator="\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def _looks_like_missing_file_path(source: str) -> bool:
    """Return True when a single-line input looks like an explicit file path."""
    if "\n" in source or len(source) > 260:
        return False
    suffix = Path(source).suffix.lower()
    return suffix in {".txt", ".md", ".rst", ".html", ".htm"}


def load_changelog_text(changelog_source: str) -> str:
    """Load and clean changelog text from an HTTP(S) URL, local file, or raw string."""
    stripped = changelog_source.strip()
    if not stripped:
        raise ValueError("Changelog input is empty.")

    if stripped.startswith(("http://", "https://")):
        logger.info("[Stage 1: Extractor] Fetching changelog URL: %s", stripped)
        response = httpx.get(stripped, timeout=20.0, follow_redirects=True)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        body = response.text
        if "html" in content_type or "<html" in body.lower():
            return clean_html_to_text(body)
        return body.strip()

    candidate_path = Path(stripped)
    if candidate_path.is_file():
        logger.info("[Stage 1: Extractor] Reading changelog file: %s", candidate_path)
        text = candidate_path.read_text(encoding="utf-8")
        if candidate_path.suffix.lower() in {".html", ".htm"}:
            return clean_html_to_text(text)
        return text.strip()

    if _looks_like_missing_file_path(stripped):
        raise FileNotFoundError(f"Changelog file not found: {stripped}")

    if "<html" in stripped.lower() or "<body" in stripped.lower():
        return clean_html_to_text(stripped)
    return stripped


def save_rules_artifact(rules: list[MigrationRule], repo_path: str | Path) -> Path:
    """Persist extracted rules to `<repo_path>/.patchpilot/rules.json`."""
    out_dir = Path(repo_path).resolve() / ".patchpilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "rules.json"
    payload = [rule.model_dump() for rule in rules]
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_file


def extract_rules(
    changelog_source: str,
    config: ProjectConfig | None = None,
    repo_path: str | Path | None = None,
) -> list[MigrationRule]:
    """Extract structured `MigrationRule` objects from a changelog URL, file, or text."""
    text = load_changelog_text(changelog_source)
    if not text.strip():
        raise ValueError("Cleaned changelog text is empty.")

    if len(text) > _MAX_CHANGELOG_CHARS:
        warning_message = (
            f"Changelog has {len(text):,} characters; PatchPilot sends only the first "
            f"{_MAX_CHANGELOG_CHARS:,} characters to the model. Later release notes "
            "may be missed. Split the changelog into smaller sections and scan each one."
        )
        warnings.warn(warning_message, ChangelogTruncatedWarning, stacklevel=2)
        logger.warning(
            "[Stage 1: Extractor] %s",
            warning_message,
        )
        text = text[:_MAX_CHANGELOG_CHARS]

    user_prompt = (
        "Extract all breaking API migration rules from the following changelog:\n\n"
        f"---\n{text}\n---"
    )
    rule_set = generate_structured(
        system_prompt=_EXTRACTION_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=RuleSet,
        config=config,
    )

    save_root = Path(repo_path) if repo_path is not None else Path.cwd()
    save_rules_artifact(rule_set.rules, save_root)
    return rule_set.rules
