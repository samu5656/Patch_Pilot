"""Layer 3: Isolated temporary test environment provisioning for arbitrary repos."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal

from pydantic import BaseModel, Field

from patchpilot.repo_resolver import cleanup_temp_dir

logger = logging.getLogger(__name__)


class EnvSetupError(RuntimeError):
    """Raised when setting up an isolated test environment fails fatally."""


class EnvSetupResult(BaseModel):
    """Result of preparing an isolated Python/Node environment for test execution."""

    prepared: bool = False
    ecosystem: Literal["python", "node", "mixed", "none"] = "none"
    python_executable: str | None = None
    env_dir: str | None = None
    installed_steps: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _venv_python_path(venv_dir: Path) -> Path:
    """Return the platform-specific Python interpreter inside `venv_dir`."""
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _run_install_step(
    cmd: list[str],
    *,
    cwd: Path,
    timeout: int,
) -> tuple[bool, str]:
    """Execute a setup/install command cleanly and return `(ok, error_or_output)`."""
    try:
        completed = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"Timed out after {timeout}s running: {' '.join(cmd)}"
    except FileNotFoundError as exc:
        return False, f"Executable not found for {' '.join(cmd)}: {exc}"

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        tail = "\n".join(detail.splitlines()[-10:])
        return False, f"Command exited {completed.returncode} ({' '.join(cmd)}): {tail}"
    return True, (completed.stdout or "").strip()


def prepare_isolated_test_env(
    repo_path: str | Path,
    *,
    timeout: int = 180,
) -> EnvSetupResult:
    """Create a temporary isolated virtualenv / node_modules setup for `repo_path`.

    Python virtualenvs are created in a temporary directory outside `repo_path` so
    `git status` inside the target repository remains clean for Stage 5 PR commits.
    """
    root = Path(repo_path).resolve()
    if not root.is_dir():
        raise EnvSetupError(f"Repository path does not exist: {root}")

    req_files = sorted(root.glob("requirements*.txt"))
    has_pyproject = (root / "pyproject.toml").is_file()
    has_setup = (root / "setup.py").is_file() or (root / "setup.cfg").is_file()
    has_python_manifests = bool(req_files or has_pyproject or has_setup or list(root.glob("*.py")))
    has_package_json = (root / "package.json").is_file()

    if not has_python_manifests and not has_package_json:
        return EnvSetupResult(prepared=False, ecosystem="none")

    ecosystem: Literal["python", "node", "mixed", "none"]
    if has_python_manifests and has_package_json:
        ecosystem = "mixed"
    elif has_python_manifests:
        ecosystem = "python"
    else:
        ecosystem = "node"

    installed_steps: list[str] = []
    warnings: list[str] = []
    env_root: Path | None = None
    python_exe: str | None = None

    if has_python_manifests:
        env_root = Path(tempfile.mkdtemp(prefix="patchpilot_env_"))
        venv_dir = env_root / "venv"
        logger.info("[Stage 4: Env] Creating isolated venv at %s", venv_dir)
        ok, msg = _run_install_step(
            [sys.executable, "-m", "venv", str(venv_dir)],
            cwd=root,
            timeout=timeout,
        )
        candidate_py = _venv_python_path(venv_dir)
        if not ok or not candidate_py.is_file():
            cleanup_temp_dir(env_root)
            raise EnvSetupError(f"Failed to create isolated Python virtualenv: {msg}")

        python_exe = str(candidate_py)
        installed_steps.append(f"venv:{venv_dir}")

        # Ensure pytest is available inside the isolated venv even if omitted from manifests.
        ok, msg = _run_install_step(
            [python_exe, "-m", "pip", "install", "--quiet", "pytest"],
            cwd=root,
            timeout=timeout,
        )
        if ok:
            installed_steps.append("pip install pytest")
        else:
            warnings.append(f"Could not pre-install pytest in isolated venv: {msg}")

        for req_file in req_files:
            ok, msg = _run_install_step(
                [python_exe, "-m", "pip", "install", "--quiet", "-r", str(req_file)],
                cwd=root,
                timeout=timeout,
            )
            if ok:
                installed_steps.append(f"pip install -r {req_file.name}")
            else:
                warnings.append(f"Failed installing {req_file.name}: {msg}")

        if has_pyproject or has_setup:
            ok, msg = _run_install_step(
                [python_exe, "-m", "pip", "install", "--quiet", "-e", "."],
                cwd=root,
                timeout=timeout,
            )
            if ok:
                installed_steps.append("pip install -e .")
            else:
                warnings.append(f"Failed editable install (`pip install -e .`): {msg}")

    if has_package_json and not (root / "node_modules").exists():
        npm_bin = shutil.which("npm.cmd" if os.name == "nt" else "npm") or shutil.which("npm")
        if npm_bin:
            subcmd = "ci" if (root / "package-lock.json").is_file() else "install"
            cmd = [npm_bin, subcmd, "--no-audit", "--no-fund"]
            ok, msg = _run_install_step(cmd, cwd=root, timeout=timeout)
            if ok:
                installed_steps.append(f"npm {subcmd}")
            else:
                warnings.append(f"Failed Node dependency install (`npm {subcmd}`): {msg}")
        else:
            warnings.append("`package.json` detected, but `npm` was not found on PATH.")

    return EnvSetupResult(
        prepared=True,
        ecosystem=ecosystem,
        python_executable=python_exe,
        env_dir=str(env_root) if env_root else None,
        installed_steps=installed_steps,
        warnings=warnings,
    )


def cleanup_isolated_env(env_result: EnvSetupResult | None) -> None:
    """Remove any temporary environment created by `prepare_isolated_test_env`."""
    if env_result and env_result.env_dir:
        cleanup_temp_dir(Path(env_result.env_dir))


@contextmanager
def isolated_test_env(
    repo_path: str | Path,
    *,
    enabled: bool = False,
    timeout: int = 180,
) -> Iterator[EnvSetupResult]:
    """Context manager yielding an `EnvSetupResult` when `enabled=True`, else empty."""
    if not enabled:
        yield EnvSetupResult(prepared=False, ecosystem="none")
        return

    result = prepare_isolated_test_env(repo_path, timeout=timeout)
    try:
        yield result
    finally:
        cleanup_isolated_env(result)
