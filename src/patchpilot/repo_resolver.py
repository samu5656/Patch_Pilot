"""Remote Git repository cloning, workspace lifecycle, and stack auto-detection."""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from patchpilot.models import DEFAULT_EXCLUDE_DIRS

logger = logging.getLogger(__name__)

_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:[\\/]")
_SCP_SSH_RE = re.compile(r"^[a-zA-Z0-9._-]+@[a-zA-Z0-9._-]+:.+")
_REMOTE_SCHEMES = ("https://", "http://", "ssh://", "git://", "file://")

_KNOWN_MANIFESTS = (
    "pyproject.toml",
    "requirements.txt",
    "setup.py",
    "setup.cfg",
    "Pipfile",
    "poetry.lock",
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "tsconfig.json",
)


class RepoResolutionError(RuntimeError):
    """Raised when a local or remote repository target cannot be resolved or cloned."""


@dataclass
class ProjectProfile:
    """Auto-detected languages, dependency manifests, and test runner info."""

    languages: list[str] = field(default_factory=list)
    manifests: list[str] = field(default_factory=list)
    suggested_test_command: str | None = None


@dataclass
class ResolvedRepo:
    """Resolved local repository ready for PatchPilot analysis and patching."""

    path: Path
    source: str
    is_temporary: bool
    profile: ProjectProfile = field(default_factory=ProjectProfile)


def is_remote_repo_url(target: str) -> bool:
    """Return True if `target` is a remote Git URL (HTTPS, SSH, git://, file://)."""
    cleaned = target.strip()
    if not cleaned or _WINDOWS_DRIVE_RE.match(cleaned):
        return False
    if cleaned.startswith(_REMOTE_SCHEMES):
        return True
    return bool(_SCP_SSH_RE.match(cleaned))


def _remove_readonly(func, path: str, _exc_info) -> None:
    """Clear read-only bits (common inside `.git/objects/pack` on Windows) before delete."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def cleanup_temp_dir(path: Path) -> None:
    """Delete a temporary cloned directory safely across Windows and POSIX."""
    if not path.exists():
        return
    try:
        shutil.rmtree(path, onexc=lambda fn, p, exc: _remove_readonly(fn, p, exc))
    except TypeError:
        # Fallback for older Python <3.12 signatures if ever run outside 3.11+.
        shutil.rmtree(path, onerror=_remove_readonly)


def detect_project_profile(repo_path: str | Path) -> ProjectProfile:
    """Inspect files in `repo_path` to detect languages, manifests, and test runner."""
    root = Path(repo_path).resolve()
    if not root.is_dir():
        return ProjectProfile()

    manifests = [name for name in _KNOWN_MANIFESTS if (root / name).is_file()]
    exclude_set = set(DEFAULT_EXCLUDE_DIRS)

    has_py_files = False
    has_py_tests = False
    has_js_files = False
    has_ts_files = False

    for item in root.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(root)
        if any(part in exclude_set for part in rel.parts[:-1]):
            continue

        suffix = item.suffix.lower()
        if suffix == ".py":
            has_py_files = True
            if (
                item.name.startswith("test_")
                or item.name.endswith("_test.py")
                or any(part in {"tests", "test"} for part in rel.parts[:-1])
            ):
                has_py_tests = True
        elif suffix in {".js", ".jsx", ".mjs", ".cjs"}:
            has_js_files = True
        elif suffix in {".ts", ".tsx"}:
            has_ts_files = True

    languages: list[str] = []
    if has_py_files or any(
        m in manifests for m in ("pyproject.toml", "requirements.txt", "setup.py", "Pipfile")
    ):
        languages.append("python")
    if has_ts_files or "tsconfig.json" in manifests:
        languages.append("typescript")
    if has_js_files or ("package.json" in manifests and "typescript" not in languages):
        languages.append("javascript")

    suggested_test: str | None = None
    if has_py_tests or (
        "python" in languages and "package.json" not in manifests
    ):
        suggested_test = "pytest"
    elif "package.json" in manifests:
        suggested_test = "npm test"

    return ProjectProfile(
        languages=languages,
        manifests=manifests,
        suggested_test_command=suggested_test,
    )


_TRANSIENT_CLONE_MARKERS = (
    "rpc failed",
    "early eof",
    "unexpected disconnect",
    "invalid index-pack",
    "schannel",
    "http/2",
    "curl 56",
    "curl 18",
    "connection reset",
    "timed out",
    "tls",
)


def _is_transient_clone_error(error_text: str) -> bool:
    """Return True if git clone output indicates a transient network/TLS drop."""
    lowered = error_text.lower()
    return any(marker in lowered for marker in _TRANSIENT_CLONE_MARKERS)


def clone_remote_repo(
    repo_url: str,
    *,
    depth: int | None = None,
    dest_parent: Path | None = None,
) -> Path:
    """Clone `repo_url` into a temporary workspace directory and return its path."""
    temp_root = Path(
        tempfile.mkdtemp(
            prefix="patchpilot_repo_",
            dir=str(dest_parent) if dest_parent is not None else None,
        )
    ).resolve()
    clone_dir = temp_root / "repo"
    cleaned_url = repo_url.strip()

    logger.info("[Repo Resolver] Cloning %s into %s", repo_url, clone_dir)
    last_err = ""
    for attempt in range(3):
        if clone_dir.exists():
            cleanup_temp_dir(clone_dir)

        cmd = ["git", "-c", "http.postBuffer=524288000"]
        if attempt > 0:
            # Fall back to HTTP/1.1 + shallow single-branch after Windows schannel/pack drops.
            cmd.extend(["-c", "http.version=HTTP/1.1"])
        cmd.append("clone")

        effective_depth = depth if (depth is not None and depth > 0) else (1 if attempt > 0 else None)
        if effective_depth is not None:
            cmd.extend(["--depth", str(effective_depth), "--single-branch"])
        cmd.extend([cleaned_url, str(clone_dir)])

        completed = subprocess.run(cmd, capture_output=True, text=True)
        if completed.returncode == 0:
            return clone_dir

        last_err = (completed.stderr or completed.stdout or "").strip()
        if not _is_transient_clone_error(last_err):
            break
        logger.warning(
            "[Repo Resolver] Transient git clone failure (attempt %d/3) for %s: %s",
            attempt + 1,
            repo_url,
            last_err,
        )

    cleanup_temp_dir(temp_root)
    raise RepoResolutionError(f"Failed to clone {repo_url!r}: {last_err}")


@contextmanager
def resolve_repo(
    target: str | Path,
    *,
    shallow: bool = False,
) -> Iterator[ResolvedRepo]:
    """Resolve a local path or remote Git URL into a local `ResolvedRepo`.

    When `target` is a remote URL, clones it into a temporary workspace (using a
    shallow clone when `shallow=True` for read-only scans) and automatically cleans
    up the temporary directory when the context exits.
    """
    target_str = str(target).strip()
    if not target_str:
        raise RepoResolutionError("Repository target cannot be empty.")

    if is_remote_repo_url(target_str):
        clone_dir = clone_remote_repo(target_str, depth=1 if shallow else None)
        temp_root = clone_dir.parent
        try:
            profile = detect_project_profile(clone_dir)
            yield ResolvedRepo(
                path=clone_dir,
                source=target_str,
                is_temporary=True,
                profile=profile,
            )
        finally:
            cleanup_temp_dir(temp_root)
        return

    local_path = Path(target_str).expanduser().resolve()
    if not local_path.exists():
        raise RepoResolutionError(f"Repository path not found: {local_path}")
    if not local_path.is_dir():
        raise RepoResolutionError(f"Repository path is not a directory: {local_path}")

    profile = detect_project_profile(local_path)
    yield ResolvedRepo(
        path=local_path,
        source=target_str,
        is_temporary=False,
        profile=profile,
    )
