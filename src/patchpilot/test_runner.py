"""Subprocess/Docker test runner and Knowledge-Graph-guided self-healing loop.

This module executes the target repository's test suite and, when tests fail,
uses `ImpactReport` from `code_graph.py` to locate and patch connected
downstream files until tests pass or `max_retries` is exhausted.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from patchpilot.models import (
    DEFAULT_EXCLUDE_DIRS,
    ImpactReport,
    MigrationRule,
    PatchResult,
    TestResult,
)
from patchpilot.protocols import PatchFileFn

logger = logging.getLogger(__name__)

DEFAULT_SANDBOX_IMAGE = "patchpilot-sandbox:latest"

# Matches Python (`file.py:123:`, `FAILED file.py::test`) and JS/TS (`FAIL file.test.ts`, `(file.ts:12:5)`).
_TRACE_PATTERNS = [
    re.compile(r'File "([^"]+\.(?:py|js|jsx|ts|tsx))", line \d+'),
    re.compile(r"(?:FAILED|ERROR|FAIL)\s+([^\s:]+\.(?:py|js|jsx|ts|tsx))(?:::|\s|$)"),
    re.compile(r"(?:^|[\s(])([^\s:<>\"'|()]+\.(?:py|js|jsx|ts|tsx)):\d+(?::\d+)?"),
]


def _has_python_tests(root: Path) -> bool:
    """Return True if `root` contains Python test files outside excluded dirs."""
    exclude_set = set(DEFAULT_EXCLUDE_DIRS)
    for path in root.rglob("*.py"):
        rel = path.relative_to(root)
        if any(part in exclude_set for part in rel.parts[:-1]):
            continue
        name = path.name
        if name.startswith("test_") or name.endswith("_test.py"):
            return True
        if any(part in {"tests", "test"} for part in rel.parts[:-1]):
            return True
    return False


def detect_default_test_command(repo_path: str | Path) -> list[str] | None:
    """Return auto-detected `['npm', 'test']` for JS/TS repos without Python tests."""
    root = Path(repo_path).resolve()
    if (root / "package.json").is_file() and not _has_python_tests(root):
        return ["npm", "test"]
    return None


def _build_command(
    test_command: str | None,
    sandbox_mode: str,
    root: Path,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    python_executable: str | None = None,
) -> list[str]:
    """Build the argv list for local or Docker test execution."""
    active_python = python_executable or sys.executable
    if test_command and test_command.strip():
        parts = shlex.split(test_command.strip())
    else:
        detected = detect_default_test_command(root)
        if detected is not None:
            parts = detected
        elif sandbox_mode == "docker":
            parts = ["python", "-m", "pytest"]
        else:
            parts = [active_python, "-m", "pytest"]

    if sandbox_mode == "local" and parts:
        if parts[0] == "pytest":
            parts = [active_python, "-m", "pytest", *parts[1:]]
        elif python_executable and parts[0] in {"python", "python3"}:
            parts = [python_executable, *parts[1:]]
        elif parts[0] == "npm" and os.name == "nt":
            resolved_npm = shutil.which("npm.cmd") or shutil.which("npm")
            if resolved_npm:
                parts = [resolved_npm, *parts[1:]]

    if sandbox_mode == "docker":
        mount_path = root.resolve().as_posix()
        image = (sandbox_image or DEFAULT_SANDBOX_IMAGE).strip() or DEFAULT_SANDBOX_IMAGE
        return [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "-v",
            f"{mount_path}:/app",
            "-w",
            "/app",
            image,
            *parts,
        ]
    return parts


def _normalize_trace_path(raw_path: str, root: Path) -> str | None:
    """Normalize a path found in pytest output into a repo-relative POSIX path."""
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        return None

    resolved_root = root.resolve()
    candidate = Path(cleaned)
    if candidate.is_absolute():
        try:
            rel = candidate.resolve().relative_to(resolved_root)
            return rel.as_posix() if (resolved_root / rel).is_file() else None
        except ValueError:
            return None

    rel_candidate = (resolved_root / cleaned).resolve()
    try:
        rel = rel_candidate.relative_to(resolved_root)
    except ValueError:
        return None
    return rel.as_posix() if rel_candidate.is_file() else None


def extract_failing_files(output: str, repo_path: str) -> list[str]:
    """Extract unique repo-relative `.py` file paths referenced in test output."""
    root = Path(repo_path).resolve()
    found: list[str] = []
    seen: set[str] = set()

    for line in output.splitlines():
        for pattern in _TRACE_PATTERNS:
            for match in pattern.findall(line):
                rel_posix = _normalize_trace_path(match, root)
                if rel_posix and rel_posix not in seen:
                    seen.add(rel_posix)
                    found.append(rel_posix)
    return found


def run_tests(
    repo_path: str,
    test_command: str | None = None,
    sandbox_mode: str = "local",
    timeout: int = 60,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    python_executable: str | None = None,
) -> TestResult:
    """Execute the target repository's test suite and return a structured `TestResult`.

    Args:
        repo_path: Path to the repository under test.
        test_command: Custom test command; defaults to `sys.executable -m pytest`.
        sandbox_mode: `"local"` (default subprocess) or `"docker"` (`--network none`).
        timeout: Maximum seconds allowed before aborting the test command.
        sandbox_image: Docker image used when `sandbox_mode == "docker"`.
        python_executable: Optional Python binary (e.g. from an isolated temp venv).
    """
    root = Path(repo_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path does not exist: {repo_path}")
    if sandbox_mode not in {"local", "docker"}:
        raise ValueError(f"Unsupported sandbox_mode: {sandbox_mode!r}")

    resolved_image = (sandbox_image or DEFAULT_SANDBOX_IMAGE).strip() or DEFAULT_SANDBOX_IMAGE
    argv = _build_command(
        test_command,
        sandbox_mode,
        root,
        sandbox_image=resolved_image,
        python_executable=python_executable,
    )
    logger.info("[Stage 4: Verifier] Running tests: %s", " ".join(argv))

    run_env: dict[str, str] | None = None
    if python_executable and sandbox_mode == "local":
        run_env = os.environ.copy()
        bin_dir = str(Path(python_executable).resolve().parent)
        run_env["PATH"] = bin_dir + os.pathsep + run_env.get("PATH", "")

    try:
        completed = subprocess.run(
            argv,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=run_env,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = (exc.stderr or "") + f"\nTest command timed out after {timeout}s."
        return TestResult(
            passed=False,
            exit_code=124,
            stdout=stdout,
            stderr=stderr.strip(),
            failing_files=extract_failing_files(f"{stdout}\n{stderr}", str(root)),
        )
    except FileNotFoundError as exc:
        return TestResult(
            passed=False,
            exit_code=127,
            stdout="",
            stderr=f"Failed to launch test command ({argv[0]}): {exc}",
            failing_files=[],
        )

    combined = f"{completed.stdout}\n{completed.stderr}"
    stderr_text = completed.stderr
    if sandbox_mode == "docker" and completed.returncode in {125, 127}:
        hint = (
            f"Ensure Docker daemon is running and sandbox image {resolved_image!r} is built "
            f"(e.g. `docker build -f Dockerfile.sandbox -t {resolved_image} .`)."
        )
        stderr_text = f"{stderr_text.rstrip()}\n{hint}".strip()

    failing_files = (
        [] if completed.returncode == 0 else extract_failing_files(combined, str(root))
    )
    return TestResult(
        passed=completed.returncode == 0,
        exit_code=completed.returncode,
        stdout=completed.stdout,
        stderr=stderr_text,
        failing_files=failing_files,
    )


def _select_candidate_file(
    failing_files: list[str],
    impact: ImpactReport,
    already_patched: set[str],
) -> str | None:
    """Choose the best file to patch using Knowledge Graph blast-radius priority."""
    buckets = [
        impact.downstream_files,
        impact.direct_files,
        impact.test_files,
    ]
    for bucket in buckets:
        bucket_set = set(bucket)
        # Prefer failing files in this Knowledge Graph bucket not yet patched.
        for failing in failing_files:
            if failing in bucket_set and failing not in already_patched:
                return failing
        for failing in failing_files:
            if failing in bucket_set:
                return failing

    # Fallback if traceback formatting didn't expose a path: walk downstream then direct.
    for bucket in (impact.downstream_files, impact.direct_files):
        for path in bucket:
            if path not in already_patched:
                return path
    return impact.downstream_files[0] if impact.downstream_files else (
        impact.direct_files[0] if impact.direct_files else None
    )


def _restore_backups(root: Path, backups: dict[str, str]) -> None:
    """Restore any files modified during `run_and_heal` back to their pre-loop contents."""
    for rel_posix, original_text in backups.items():
        (root / rel_posix).write_text(original_text, encoding="utf-8")


def run_and_heal(
    repo_path: str,
    impact: ImpactReport,
    rules: list[MigrationRule],
    patch_fn: PatchFileFn,
    test_command: str | None = None,
    max_retries: int = 3,
    sandbox_mode: str = "local",
    timeout: int = 60,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    python_executable: str | None = None,
) -> tuple[TestResult, list[PatchResult]]:
    """Run tests and iteratively heal Knowledge Graph failures up to `max_retries`.

    Any files edited by this loop are snapshotted beforehand and automatically
    restored if tests still fail after exhausting `max_retries`.
    """
    root = Path(repo_path).resolve()
    applied_patches: list[PatchResult] = []
    backups: dict[str, str] = {}
    already_patched: set[str] = set()

    last_result = run_tests(
        str(root),
        test_command=test_command,
        sandbox_mode=sandbox_mode,
        timeout=timeout,
        sandbox_image=sandbox_image,
        python_executable=python_executable,
    )
    if last_result.passed:
        return last_result, applied_patches

    # Pytest exit code 5 means no tests were collected; retrying LLM edits won't help.
    if last_result.exit_code == 5:
        logger.warning(
            "[Stage 4: Verifier] Pytest collected 0 tests (exit code 5); skipping self-heal."
        )
        return last_result, applied_patches

    for attempt in range(1, max_retries + 1):
        candidate_rel = _select_candidate_file(
            last_result.failing_files, impact, already_patched
        )
        if not candidate_rel:
            logger.warning(
                "[Stage 4: Verifier] Attempt %d/%d: no candidate file found in ImpactReport.",
                attempt,
                max_retries,
            )
            break

        target_path = root / candidate_rel
        if not target_path.is_file():
            logger.warning("Candidate file does not exist: %s", target_path)
            break

        error_context = (
            f"Attempt {attempt} test failure (exit_code={last_result.exit_code}):\n"
            f"STDOUT:\n{last_result.stdout}\n"
            f"STDERR:\n{last_result.stderr}"
        ).strip()

        logger.info(
            "[Stage 4: Verifier] Attempt %d/%d: healing %s",
            attempt,
            max_retries,
            candidate_rel,
        )

        try:
            patch_result = patch_fn(
                str(target_path),
                rules,
                error_context=error_context,
            )
        except Exception:
            _restore_backups(root, backups)
            raise

        if candidate_rel not in backups:
            backups[candidate_rel] = target_path.read_text(encoding="utf-8")

        target_path.write_text(patch_result.updated_code, encoding="utf-8")
        applied_patches.append(patch_result)
        already_patched.add(candidate_rel)

        last_result = run_tests(
            str(root),
            test_command=test_command,
            sandbox_mode=sandbox_mode,
            timeout=timeout,
            sandbox_image=sandbox_image,
            python_executable=python_executable,
        )
        if last_result.passed:
            return last_result, applied_patches

    # Tests remained red after max_retries; roll back edits made during healing.
    if backups:
        logger.warning(
            "[Stage 4: Verifier] Exhausted %d retries; rolling back %d file(s).",
            max_retries,
            len(backups),
        )
        _restore_backups(root, backups)

    return last_result, applied_patches
