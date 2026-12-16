"""Stage 3: Constrained surgical AI code editor with AST syntax guardrails."""

from __future__ import annotations

import ast
import difflib
import json
import logging
from pathlib import Path

from pydantic import BaseModel, Field

from patchpilot.llm_client import generate_structured
from patchpilot.models import MigrationRule, PatchResult, ProjectConfig

logger = logging.getLogger(__name__)


class PatchSyntaxError(RuntimeError):
    """Raised when LLM-generated code fails Python AST syntax validation."""


class _LLMPatchPayload(BaseModel):
    """Structured output returned by the LLM before local diff & syntax checks."""

    updated_code: str = Field(description="Full updated Python file content.")
    rule_ids_cited: list[str] = Field(
        default_factory=list,
        description="List of rule_id values applied in this edit.",
    )
    explanation: str = Field(
        description="Concise explanation of the exact changes made and why."
    )


_EDITOR_SYSTEM_PROMPT = """\
You are a surgical Python code migration assistant.
Your job is to update ONLY the code required to satisfy the provided MigrationRule
objects or resolve the provided test error traceback.

Strict Rules:
1. Modify ONLY the lines required by the migration rules or traceback.
2. Do NOT rename unrelated variables or functions, do NOT reformat untouched code,
   and do NOT remove or alter unrelated comments and docstrings.
3. Return the complete updated Python file in `updated_code` with valid Python syntax.
4. Cite every applied rule ID in `rule_ids_cited` and write a concise `explanation`.

Multi-file migration rules:
- Each request edits exactly the single target file named in the user prompt.
- Apply the relevant part of every rule that affects this file, including related
  imports, argument conversions, and return-value handling.
- Keep this file compatible with the replacement API described by the rules; do not
  assume other files have already been edited and do not claim the whole repository
  migration is complete.
- Never return edits for another file. Other files are patched in separate requests.
"""


def compute_unified_diff(
    file_path: str, original_code: str, updated_code: str
) -> str:
    """Compute a unified diff string between `original_code` and `updated_code`."""
    name = Path(file_path).name
    return "".join(
        difflib.unified_diff(
            original_code.splitlines(keepends=True),
            updated_code.splitlines(keepends=True),
            fromfile=f"a/{name}",
            tofile=f"b/{name}",
        )
    )


def _validate_python_syntax(code: str, file_path: str) -> None:
    """Validate that `code` parses as syntactically valid Python."""
    ast.parse(code, filename=file_path)


def _build_editor_prompt(
    file_path: str,
    original_code: str,
    rules: list[MigrationRule],
    error_context: str | None = None,
    syntax_feedback: str | None = None,
) -> str:
    """Construct the user prompt containing rules, file content, and optional errors."""
    rules_json = json.dumps([r.model_dump() for r in rules], indent=2)
    sections = [
        f"Target file: {file_path}",
        f"Migration Rules:\n```json\n{rules_json}\n```",
    ]
    if error_context:
        sections.append(f"Test Failure Traceback / Error Context:\n```\n{error_context}\n```")
    if syntax_feedback:
        sections.append(f"Fix Required From Previous Attempt:\n{syntax_feedback}")
    sections.append(f"Current File Content:\n```python\n{original_code}\n```")
    return "\n\n".join(sections)


def patch_file(
    file_path: str,
    rules: list[MigrationRule],
    error_context: str | None = None,
    config: ProjectConfig | None = None,
) -> PatchResult:
    """Surgically rewrite `file_path` according to `rules` and optional `error_context`.

    Validates generated Python with `ast.parse()` (retrying once on SyntaxError)
    before returning a `PatchResult` with a deterministic `difflib` unified diff.
    """
    target = Path(file_path)
    if not target.is_file():
        raise FileNotFoundError(f"Target file does not exist: {file_path}")

    original_code = target.read_text(encoding="utf-8")
    syntax_feedback: str | None = None
    payload: _LLMPatchPayload | None = None

    for attempt in range(2):
        user_prompt = _build_editor_prompt(
            file_path=str(target),
            original_code=original_code,
            rules=rules,
            error_context=error_context,
            syntax_feedback=syntax_feedback,
        )
        logger.info(
            "[Stage 3: Editor] Patching %s (attempt %d/2)",
            target.name,
            attempt + 1,
        )
        candidate = generate_structured(
            system_prompt=_EDITOR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=_LLMPatchPayload,
            config=config,
        )
        try:
            _validate_python_syntax(candidate.updated_code, str(target))
            payload = candidate
            break
        except SyntaxError as exc:
            syntax_feedback = (
                f"Your previous `updated_code` failed ast.parse() with SyntaxError: "
                f"{exc.msg} (line {exc.lineno}). Return valid Python syntax."
            )
            logger.warning(
                "[Stage 3: Editor] SyntaxError on %s (attempt %d/2): %s",
                target.name,
                attempt + 1,
                exc.msg,
            )
            if attempt == 1:
                raise PatchSyntaxError(
                    f"AI generated invalid Python syntax for {target} after retry: {exc.msg}"
                ) from exc

    assert payload is not None
    diff_text = compute_unified_diff(str(target), original_code, payload.updated_code)

    return PatchResult(
        file_path=str(target),
        original_code=original_code,
        updated_code=payload.updated_code,
        unified_diff=diff_text,
        rule_ids_cited=payload.rule_ids_cited,
        explanation=payload.explanation,
    )


def apply_patch(patch: PatchResult) -> None:
    """Write `patch.updated_code` to `patch.file_path` on disk."""
    target = Path(patch.file_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(patch.updated_code, encoding="utf-8")


def snapshot_files(paths: list[str | Path]) -> dict[str, str]:
    """Capture original text contents of existing files for rollback."""
    snapshots: dict[str, str] = {}
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_file():
            snapshots[str(path)] = path.read_text(encoding="utf-8")
    return snapshots


def restore_files(snapshots: dict[str, str]) -> None:
    """Restore file contents previously captured by `snapshot_files`."""
    for raw_path, original_content in snapshots.items():
        Path(raw_path).write_text(original_content, encoding="utf-8")
