"""Shared Pydantic data contracts passed between all PatchPilot modules.

This file is frozen after Phase 0 so Developer A and Developer B can build
their modules independently without merge conflicts.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


DEFAULT_EXCLUDE_DIRS: list[str] = [
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    ".pytest_cache",
    ".patchpilot",
]


class MigrationRule(BaseModel):
    """A single breaking API change extracted from a changelog."""

    rule_id: str = Field(description="Short unique rule identifier, e.g. RULE-001.")
    old_symbol: str = Field(description="Deprecated function, method, or symbol name.")
    new_symbol: str = Field(description="Replacement function, method, or symbol name.")
    transformation_logic: str = Field(
        description="Plain-English instructions describing how calls and return values must change."
    )
    source_quote: str = Field(
        description="Exact quote from the changelog justifying this migration rule."
    )


class RuleSet(BaseModel):
    """Container returned by LLM structured output for extracted rules."""

    rules: list[MigrationRule] = Field(default_factory=list)


class ImpactReport(BaseModel):
    """Deterministic AST + NetworkX blast-radius report for a repository."""

    direct_files: list[str] = Field(
        default_factory=list,
        description="Source files directly calling a deprecated symbol.",
    )
    downstream_files: list[str] = Field(
        default_factory=list,
        description="Source files importing or calling direct_files.",
    )
    test_files: list[str] = Field(
        default_factory=list,
        description="Test files connected to direct or downstream files.",
    )
    graph_edges: list[tuple[str, str]] = Field(
        default_factory=list,
        description="Directed (caller, callee) file edges for visualization.",
    )
    symbol_locations: dict[str, list[int]] = Field(
        default_factory=dict,
        description="Mapping of relative file path to 1-based line numbers calling target symbols.",
    )
    warnings: list[str] = Field(default_factory=list)
    reasons: dict[str, str] = Field(default_factory=dict)


class PatchResult(BaseModel):
    """Result of surgically patching one file."""

    file_path: str
    original_code: str
    updated_code: str
    unified_diff: str = ""
    rule_ids_cited: list[str] = Field(default_factory=list)
    explanation: str = ""


class TestResult(BaseModel):
    """Outcome of executing the target repository's test suite."""

    passed: bool
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    failing_files: list[str] = Field(default_factory=list)


class ProjectConfig(BaseModel):
    """Runtime settings loaded from .patchpilot.toml and defaults."""

    llm_provider: str = "gemini"
    model_name: str = "gemini-3.5-flash-lite"
    test_command: str = ""
    exclude_dirs: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDE_DIRS))
    max_retries: int = 3
    sandbox_mode: str = "local"
    sandbox_image: str = "patchpilot-sandbox:latest"
