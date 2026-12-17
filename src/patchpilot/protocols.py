"""Lightweight Protocol interfaces enabling mock-friendly parallel development.

Developer B's test runner and CLI depend on these signatures rather than
concrete AI implementations, allowing full testing with fake functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from patchpilot.models import ImpactReport, MigrationRule, PatchResult, ProjectConfig, TestResult


class RuleExtractorFn(Protocol):
    """Extracts structured migration rules from a changelog path, URL, or text."""

    def __call__(
        self,
        changelog_source: str,
        config: ProjectConfig | None = None,
    ) -> list[MigrationRule]: ...


class ImpactAnalyzerFn(Protocol):
    """Analyzes a repository AST to locate direct and downstream affected files."""

    def __call__(
        self,
        repo_path: str,
        target_symbols: list[str],
        exclude_dirs: list[str] | None = None,
    ) -> ImpactReport: ...


class PatchFileFn(Protocol):
    """Patches a single source file using migration rules and optional error context."""

    def __call__(
        self,
        file_path: str,
        rules: list[MigrationRule],
        error_context: str | None = None,
        config: ProjectConfig | None = None,
    ) -> PatchResult: ...


@dataclass
class ParsedFileFacts:
    """Language-agnostic imports and symbol/endpoint references for one source file."""

    rel_path: str
    imported_targets: set[str] = field(default_factory=set)
    calls_by_line: dict[int, set[str]] = field(default_factory=dict)
    call_reasons_by_line: dict[int, str] = field(default_factory=dict)
    dynamic_import_reasons: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    skipped: bool = False


class LanguageAnalyzer(Protocol):
    """Static analyzer extracting imports and call sites for a set of file extensions."""

    extensions: tuple[str, ...]

    def is_test_file(self, rel_path: str) -> bool: ...

    def parse_file(self, full_path: Path, rel_path: Path) -> ParsedFileFacts | None: ...


class TestRunnerFn(Protocol):
    """Executes the target repository's test suite and returns structured results."""

    def __call__(
        self,
        repo_path: str,
        test_command: str | None = None,
        sandbox_mode: str = "local",
        timeout: int = 60,
    ) -> TestResult: ...
