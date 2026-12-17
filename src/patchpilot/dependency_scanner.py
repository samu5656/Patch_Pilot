"""Layer 2: Dependency manifest parsing, registry checks, and auto-changelog discovery."""

from __future__ import annotations

import ast
import configparser
import difflib
import json
import logging
import os
import re
import tomllib
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from patchpilot.models import DEFAULT_EXCLUDE_DIRS, PatchResult
from patchpilot.rule_extractor import clean_html_to_text

logger = logging.getLogger(__name__)

HttpGetFn = Callable[[str, dict[str, str] | None], tuple[int, str]]

_IMPORT_ALIASES: dict[str, str] = {
    "bs4": "beautifulsoup4",
    "cv2": "opencv-python",
    "dotenv": "python-dotenv",
    "github": "pygithub",
    "google": "google-genai",
    "jose": "python-jose",
    "jwt": "pyjwt",
    "pil": "pillow",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
}

_VERSION_NUM_RE = re.compile(r"v?(\d+)(?:\.(\d+))?(?:\.(\d+))?")
_PEP508_RE = re.compile(
    r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(.*)$"
)
_JS_IMPORT_RE = re.compile(
    r"""(?:from\s+|import\s*\(|require\s*\(\s*)["']([^"'\n]+)["']"""
)
_GITHUB_REPO_RE = re.compile(
    r"https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)"
)
_UPPER_BOUND_RE = re.compile(r"<\s*=?(\d+(?:\.\d+){0,2})")


class DeclaredDependency(BaseModel):
    """A dependency declared inside a project manifest."""

    name: str
    ecosystem: Literal["pypi", "npm"]
    current_spec: str = ""
    current_version: str | None = None
    manifest_file: str = ""
    is_dev: bool = False
    is_imported: bool = False


class DependencyAdvisory(BaseModel):
    """Version comparison and upstream release-note summary for one dependency."""

    package: str
    ecosystem: Literal["pypi", "npm"]
    manifest_file: str
    current_spec: str = ""
    current_version: str | None = None
    latest_version: str | None = None
    update_type: Literal[
        "major", "minor", "patch", "unpinned", "up_to_date", "unknown"
    ] = "unknown"
    is_imported: bool = False
    changelog_url: str | None = None
    release_notes: str = ""


class DependencyDiscoveryReport(BaseModel):
    """Full Layer 2 discovery output including synthetic changelog text."""

    dependencies: list[DeclaredDependency] = Field(default_factory=list)
    advisories: list[DependencyAdvisory] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    synthetic_changelog: str = ""


def _normalize_py_name(name: str) -> str:
    """Normalize a Python package or import name per PEP 503."""
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def _extract_version_tuple(version_str: str | None) -> tuple[int, int, int] | None:
    """Extract numeric (major, minor, patch) from a version or constraint string."""
    if not version_str:
        return None
    match = _VERSION_NUM_RE.search(version_str)
    if not match:
        return None
    return (
        int(match.group(1)),
        int(match.group(2) or 0),
        int(match.group(3) or 0),
    )


def _extract_pinned_version(spec: str) -> str | None:
    """Return a clean version string from a constraint like `==0.28.1` or `^1.2.3`."""
    cleaned = spec.strip()
    if not cleaned or cleaned in {"*", "latest"}:
        return None
    # Skip constraints that only declare an upper bound like `<2.0` without a lower/base pin.
    if cleaned.startswith("<"):
        return None
    match = _VERSION_NUM_RE.search(cleaned)
    if not match:
        return None
    parts = [match.group(1)]
    if match.group(2) is not None:
        parts.append(match.group(2))
    if match.group(3) is not None:
        parts.append(match.group(3))
    return ".".join(parts)


def classify_version_change(
    current_spec: str,
    current_version: str | None,
    latest_version: str | None,
) -> Literal["major", "minor", "patch", "unpinned", "up_to_date", "unknown"]:
    """Classify the upgrade gap between the declared constraint and latest release."""
    if not latest_version:
        return "unknown"
    latest_tuple = _extract_version_tuple(latest_version)
    if latest_tuple is None:
        return "unknown"
    if not current_version:
        return "unpinned"
    current_tuple = _extract_version_tuple(current_version)
    if current_tuple is None:
        return "unpinned"

    # Respect upper bounds like `openai>=0.28,<1.0` or `pydantic>=1.0,<2.0`.
    for bound in _UPPER_BOUND_RE.findall(current_spec):
        bound_tuple = _extract_version_tuple(bound)
        if bound_tuple and latest_tuple >= bound_tuple:
            return "major"

    if latest_tuple <= current_tuple:
        return "up_to_date"

    cur_maj, cur_min, cur_pat = current_tuple
    lat_maj, lat_min, lat_pat = latest_tuple
    if lat_maj > cur_maj:
        return "major"
    if cur_maj == 0 and lat_min > cur_min:
        # In 0.x semver, minor increments commonly introduce breaking API changes.
        return "major"
    if lat_min > cur_min:
        return "minor"
    if lat_pat > cur_pat:
        return "patch"
    return "up_to_date"


def _parse_pep508_line(raw_line: str) -> tuple[str, str] | None:
    """Parse one PEP 508 dependency string into `(name, version_spec)`."""
    line = raw_line.split(";", 1)[0].strip()
    if not line:
        return None
    if "@" in line and not line.startswith(("-", "git+")):
        pkg_part = line.split("@", 1)[0].strip()
        line = pkg_part
    match = _PEP508_RE.match(line)
    if not match:
        return None
    return match.group(1), match.group(2).strip()


def _parse_requirements_txt(path: Path, rel_name: str, is_dev: bool) -> list[DeclaredDependency]:
    """Parse a pip requirements file into `DeclaredDependency` records."""
    deps: list[DeclaredDependency] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return deps

    for raw in lines:
        stripped = raw.split("#", 1)[0].strip()
        if not stripped or stripped.startswith(("-", "git+", "http://", "https://")):
            continue
        parsed = _parse_pep508_line(stripped)
        if not parsed:
            continue
        name, spec = parsed
        deps.append(
            DeclaredDependency(
                name=name,
                ecosystem="pypi",
                current_spec=spec,
                current_version=_extract_pinned_version(spec),
                manifest_file=rel_name,
                is_dev=is_dev,
            )
        )
    return deps


def _parse_pyproject_toml(path: Path) -> list[DeclaredDependency]:
    """Parse PEP 621 and Poetry dependencies from `pyproject.toml`."""
    deps: list[DeclaredDependency] = []
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return deps

    project = data.get("project", {})
    if isinstance(project, dict):
        for entry in project.get("dependencies", []) or []:
            if not isinstance(entry, str):
                continue
            parsed = _parse_pep508_line(entry)
            if parsed:
                name, spec = parsed
                deps.append(
                    DeclaredDependency(
                        name=name,
                        ecosystem="pypi",
                        current_spec=spec,
                        current_version=_extract_pinned_version(spec),
                        manifest_file="pyproject.toml",
                        is_dev=False,
                    )
                )
        opt = project.get("optional-dependencies", {})
        if isinstance(opt, dict):
            for group_deps in opt.values():
                if not isinstance(group_deps, list):
                    continue
                for entry in group_deps:
                    if not isinstance(entry, str):
                        continue
                    parsed = _parse_pep508_line(entry)
                    if parsed:
                        name, spec = parsed
                        deps.append(
                            DeclaredDependency(
                                name=name,
                                ecosystem="pypi",
                                current_spec=spec,
                                current_version=_extract_pinned_version(spec),
                                manifest_file="pyproject.toml",
                                is_dev=True,
                            )
                        )

    poetry = data.get("tool", {}).get("poetry", {})
    if isinstance(poetry, dict):
        for section, dev_flag in (("dependencies", False), ("dev-dependencies", True)):
            mapping = poetry.get(section, {})
            if isinstance(mapping, dict):
                for name, raw_spec in mapping.items():
                    if name.lower() == "python":
                        continue
                    spec = raw_spec if isinstance(raw_spec, str) else str(raw_spec.get("version", "") if isinstance(raw_spec, dict) else "")
                    deps.append(
                        DeclaredDependency(
                            name=name,
                            ecosystem="pypi",
                            current_spec=spec,
                            current_version=_extract_pinned_version(spec),
                            manifest_file="pyproject.toml",
                            is_dev=dev_flag,
                        )
                    )
    return deps


def _parse_setup_cfg(path: Path) -> list[DeclaredDependency]:
    """Parse `install_requires` from `setup.cfg` if present."""
    deps: list[DeclaredDependency] = []
    parser = configparser.ConfigParser()
    try:
        parser.read(path, encoding="utf-8")
    except (OSError, configparser.Error):
        return deps

    raw_requires = parser.get("options", "install_requires", fallback="")
    for line in raw_requires.splitlines():
        cleaned = line.split("#", 1)[0].strip()
        if not cleaned:
            continue
        parsed = _parse_pep508_line(cleaned)
        if parsed:
            name, spec = parsed
            deps.append(
                DeclaredDependency(
                    name=name,
                    ecosystem="pypi",
                    current_spec=spec,
                    current_version=_extract_pinned_version(spec),
                    manifest_file="setup.cfg",
                    is_dev=False,
                )
            )
    return deps


def _parse_package_json(path: Path, rel_name: str = "package.json") -> list[DeclaredDependency]:
    """Parse `dependencies` and `devDependencies` from `package.json`."""
    deps: list[DeclaredDependency] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return deps
    if not isinstance(data, dict):
        return deps

    for section, dev_flag in (("dependencies", False), ("devDependencies", True)):
        mapping = data.get(section, {})
        if not isinstance(mapping, dict):
            continue
        for name, spec in mapping.items():
            if not isinstance(name, str) or not isinstance(spec, str):
                continue
            spec_str = spec.strip()
            if spec_str.startswith(("workspace:", "file:", "link:")):
                continue
            deps.append(
                DeclaredDependency(
                    name=name,
                    ecosystem="npm",
                    current_spec=spec_str,
                    current_version=_extract_pinned_version(spec_str),
                    manifest_file=rel_name,
                    is_dev=dev_flag,
                )
            )
    return deps


def detect_imported_packages(repo_path: str | Path) -> tuple[set[str], set[str]]:
    """Return normalized `(python_imports, js_imports)` referenced by source files."""
    root = Path(repo_path).resolve()
    py_imports: set[str] = set()
    js_imports: set[str] = set()
    if not root.is_dir():
        return py_imports, js_imports

    excludes = set(DEFAULT_EXCLUDE_DIRS)
    for item in root.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(root)
        if any(part in excludes for part in rel.parts[:-1]):
            continue

        suffix = item.suffix.lower()
        if suffix == ".py":
            try:
                tree = ast.parse(item.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, SyntaxError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0].lower()
                        py_imports.add(_normalize_py_name(top))
                        if top in _IMPORT_ALIASES:
                            py_imports.add(_normalize_py_name(_IMPORT_ALIASES[top]))
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".", 1)[0].lower()
                    py_imports.add(_normalize_py_name(top))
                    if top in _IMPORT_ALIASES:
                        py_imports.add(_normalize_py_name(_IMPORT_ALIASES[top]))
        elif suffix in {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"}:
            try:
                source = item.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for spec in _JS_IMPORT_RE.findall(source):
                if spec.startswith(".") or spec.startswith("/"):
                    continue
                if spec.startswith("@"):
                    parts = spec.split("/")
                    pkg = "/".join(parts[:2]) if len(parts) >= 2 else spec
                else:
                    pkg = spec.split("/", 1)[0]
                js_imports.add(pkg.lower())

    return py_imports, js_imports


def parse_manifest_dependencies(repo_path: str | Path) -> list[DeclaredDependency]:
    """Discover declared Python and JS/TS dependencies across repository manifests."""
    root = Path(repo_path).resolve()
    if not root.is_dir():
        return []

    raw_deps: list[DeclaredDependency] = []

    req_files = sorted(root.glob("requirements*.txt"))
    req_dir = root / "requirements"
    if req_dir.is_dir():
        req_files.extend(sorted(req_dir.glob("*.txt")))
    for req_file in req_files:
        rel_name = req_file.relative_to(root).as_posix()
        dev_flag = any(tok in req_file.stem.lower() for tok in ("dev", "test", "lint"))
        raw_deps.extend(_parse_requirements_txt(req_file, rel_name, dev_flag))

    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        raw_deps.extend(_parse_pyproject_toml(pyproject))

    setup_cfg = root / "setup.cfg"
    if setup_cfg.is_file():
        raw_deps.extend(_parse_setup_cfg(setup_cfg))

    package_json = root / "package.json"
    if package_json.is_file():
        raw_deps.extend(_parse_package_json(package_json))

    py_imports, js_imports = detect_imported_packages(root)

    # Deduplicate by (ecosystem, normalized name), preferring runtime + pinned entry.
    deduped: dict[tuple[str, str], DeclaredDependency] = {}
    for dep in raw_deps:
        norm = _normalize_py_name(dep.name) if dep.ecosystem == "pypi" else dep.name.lower()
        is_imported = norm in (py_imports if dep.ecosystem == "pypi" else js_imports)
        dep = dep.model_copy(update={"is_imported": is_imported})
        key = (dep.ecosystem, norm)
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = dep
            continue
        if (existing.is_dev and not dep.is_dev) or (
            existing.current_version is None and dep.current_version is not None
        ):
            deduped[key] = dep

    return sorted(
        deduped.values(),
        key=lambda d: (not d.is_imported, d.is_dev, d.ecosystem, d.name.lower()),
    )


def _default_http_get(url: str, headers: dict[str, str] | None = None) -> tuple[int, str]:
    """Perform an HTTP GET request and return `(status_code, text)`."""
    merged_headers = {"User-Agent": "PatchPilot/0.1"}
    if headers:
        merged_headers.update(headers)
    response = httpx.get(url, headers=merged_headers, timeout=8.0, follow_redirects=True)
    return response.status_code, response.text


def _extract_github_slug(urls: list[str | None]) -> str | None:
    """Find the first `owner/repo` slug across candidate project URLs."""
    for candidate in urls:
        if not candidate:
            continue
        cleaned = candidate.strip()
        if cleaned.startswith("git+"):
            cleaned = cleaned[4:]
        if cleaned.startswith("git://"):
            cleaned = "https://" + cleaned[6:]
        match = _GITHUB_REPO_RE.search(cleaned)
        if match:
            owner = match.group(1)
            repo = match.group(2).removesuffix(".git")
            if owner.lower() in {"sponsors", "orgs", "features", "topics"}:
                continue
            return f"{owner}/{repo}"
    return None


def _select_changelog_url(project_urls: dict[str, str]) -> str | None:
    """Pick an explicit changelog or release-notes URL from PyPI project URLs."""
    priority_keys = ("changelog", "release notes", "releases", "changes", "history", "news")
    lowered = {str(k).lower(): str(v) for k, v in project_urls.items() if v}
    for key in priority_keys:
        for url_label, url in lowered.items():
            if key in url_label:
                return url
    return None


def _fetch_github_releases(
    slug: str,
    *,
    http_get: HttpGetFn,
    current_version: str | None,
    max_chars: int = 4500,
) -> tuple[str, str | None]:
    """Fetch recent GitHub release notes (or raw CHANGELOG.md fallback) for `owner/repo`."""
    headers: dict[str, str] = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    releases_api = f"https://api.github.com/repos/{slug}/releases?per_page=8"
    try:
        status, body = http_get(releases_api, headers)
    except Exception:
        status, body = 0, ""

    cur_tuple = _extract_version_tuple(current_version)
    if status == 200 and body.strip():
        try:
            releases = json.loads(body)
        except json.JSONDecodeError:
            releases = []
        if isinstance(releases, list):
            parts: list[str] = []
            for rel in releases:
                if not isinstance(rel, dict):
                    continue
                if rel.get("draft") or rel.get("prerelease"):
                    continue
                tag = str(rel.get("tag_name") or rel.get("name") or "").strip()
                rel_body = str(rel.get("body") or "").strip()
                if not rel_body:
                    continue
                tag_tuple = _extract_version_tuple(tag)
                if cur_tuple and tag_tuple and tag_tuple <= cur_tuple:
                    continue
                parts.append(f"### Release {tag}\n{rel_body}")
                if sum(len(p) for p in parts) >= max_chars:
                    break
            if parts:
                joined = "\n\n".join(parts)[:max_chars]
                return joined, f"https://github.com/{slug}/releases"

    for filename in ("CHANGELOG.md", "CHANGES.md", "HISTORY.md"):
        raw_url = f"https://raw.githubusercontent.com/{slug}/HEAD/{filename}"
        try:
            raw_status, raw_body = http_get(raw_url, None)
        except Exception:
            continue
        if raw_status == 200 and raw_body.strip():
            return raw_body.strip()[:max_chars], f"https://github.com/{slug}/blob/HEAD/{filename}"

    return "", None


def _fetch_changelog_page(url: str, *, http_get: HttpGetFn, max_chars: int = 4500) -> str:
    """Fetch an arbitrary HTML/Markdown changelog page and extract clean text."""
    try:
        status, body = http_get(url, None)
    except Exception:
        return ""
    if status != 200 or not body.strip():
        return ""
    if "<html" in body.lower() or "<body" in body.lower():
        return clean_html_to_text(body)[:max_chars]
    return body.strip()[:max_chars]


def _inspect_pypi_package(
    dep: DeclaredDependency,
    *,
    http_get: HttpGetFn,
    fetch_notes: bool,
) -> tuple[DependencyAdvisory, str | None]:
    """Query PyPI JSON metadata and optional release notes for one Python package."""
    url = f"https://pypi.org/pypi/{dep.name}/json"
    try:
        status, body = http_get(url, None)
    except Exception as exc:
        return (
            DependencyAdvisory(
                package=dep.name,
                ecosystem="pypi",
                manifest_file=dep.manifest_file,
                current_spec=dep.current_spec,
                current_version=dep.current_version,
                is_imported=dep.is_imported,
            ),
            f"Could not query PyPI for `{dep.name}`: {exc}",
        )

    if status != 200:
        return (
            DependencyAdvisory(
                package=dep.name,
                ecosystem="pypi",
                manifest_file=dep.manifest_file,
                current_spec=dep.current_spec,
                current_version=dep.current_version,
                is_imported=dep.is_imported,
            ),
            f"PyPI returned HTTP {status} for `{dep.name}`.",
        )

    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return (
            DependencyAdvisory(
                package=dep.name,
                ecosystem="pypi",
                manifest_file=dep.manifest_file,
                current_spec=dep.current_spec,
                current_version=dep.current_version,
                is_imported=dep.is_imported,
            ),
            f"Invalid JSON returned by PyPI for `{dep.name}`.",
        )

    info = payload.get("info", {}) if isinstance(payload, dict) else {}
    latest_version = str(info.get("version") or "").strip() or None
    update_type = classify_version_change(
        dep.current_spec, dep.current_version, latest_version
    )

    project_urls = info.get("project_urls") if isinstance(info.get("project_urls"), dict) else {}
    candidate_urls = [
        info.get("home_page"),
        info.get("package_url"),
        *list(project_urls.values()),
    ]
    explicit_changelog_url = _select_changelog_url(project_urls)
    github_slug = _extract_github_slug([explicit_changelog_url, *candidate_urls])

    notes = ""
    source_url: str | None = explicit_changelog_url
    if fetch_notes and update_type in {"major", "minor", "unpinned"}:
        if github_slug:
            notes, gh_url = _fetch_github_releases(
                github_slug,
                http_get=http_get,
                current_version=dep.current_version,
            )
            if gh_url:
                source_url = gh_url
        if not notes and explicit_changelog_url:
            parsed = urlparse(explicit_changelog_url)
            if "github.com" not in parsed.netloc.lower() or "/releases" in parsed.path.lower():
                notes = _fetch_changelog_page(explicit_changelog_url, http_get=http_get)

    return (
        DependencyAdvisory(
            package=dep.name,
            ecosystem="pypi",
            manifest_file=dep.manifest_file,
            current_spec=dep.current_spec,
            current_version=dep.current_version,
            latest_version=latest_version,
            update_type=update_type,
            is_imported=dep.is_imported,
            changelog_url=source_url,
            release_notes=notes,
        ),
        None,
    )


def _inspect_npm_package(
    dep: DeclaredDependency,
    *,
    http_get: HttpGetFn,
    fetch_notes: bool,
) -> tuple[DependencyAdvisory, str | None]:
    """Query npm registry metadata and optional GitHub release notes for one JS/TS package."""
    encoded_name = dep.name.replace("/", "%2f") if dep.name.startswith("@") else dep.name
    url = f"https://registry.npmjs.org/{encoded_name}"
    try:
        status, body = http_get(url, {"Accept": "application/vnd.npm.install-v1+json"})
    except Exception as exc:
        return (
            DependencyAdvisory(
                package=dep.name,
                ecosystem="npm",
                manifest_file=dep.manifest_file,
                current_spec=dep.current_spec,
                current_version=dep.current_version,
                is_imported=dep.is_imported,
            ),
            f"Could not query npm for `{dep.name}`: {exc}",
        )

    if status != 200:
        return (
            DependencyAdvisory(
                package=dep.name,
                ecosystem="npm",
                manifest_file=dep.manifest_file,
                current_spec=dep.current_spec,
                current_version=dep.current_version,
                is_imported=dep.is_imported,
            ),
            f"npm returned HTTP {status} for `{dep.name}`.",
        )

    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return (
            DependencyAdvisory(
                package=dep.name,
                ecosystem="npm",
                manifest_file=dep.manifest_file,
                current_spec=dep.current_spec,
                current_version=dep.current_version,
                is_imported=dep.is_imported,
            ),
            f"Invalid JSON returned by npm for `{dep.name}`.",
        )

    dist_tags = payload.get("dist-tags", {}) if isinstance(payload, dict) else {}
    latest_version = str(dist_tags.get("latest") or "").strip() or None
    update_type = classify_version_change(
        dep.current_spec, dep.current_version, latest_version
    )

    repo_field = payload.get("repository")
    repo_url = repo_field.get("url") if isinstance(repo_field, dict) else (repo_field if isinstance(repo_field, str) else None)
    github_slug = _extract_github_slug([repo_url, payload.get("homepage")])

    notes = ""
    source_url: str | None = payload.get("homepage")
    if fetch_notes and update_type in {"major", "minor", "unpinned"} and github_slug:
        notes, gh_url = _fetch_github_releases(
            github_slug,
            http_get=http_get,
            current_version=dep.current_version,
        )
        if gh_url:
            source_url = gh_url

    return (
        DependencyAdvisory(
            package=dep.name,
            ecosystem="npm",
            manifest_file=dep.manifest_file,
            current_spec=dep.current_spec,
            current_version=dep.current_version,
            latest_version=latest_version,
            update_type=update_type,
            is_imported=dep.is_imported,
            changelog_url=source_url,
            release_notes=notes,
        ),
        None,
    )


def build_synthetic_changelog(advisories: list[DependencyAdvisory]) -> str:
    """Combine discovered dependency upgrades and upstream release notes into Markdown."""
    sections: list[str] = []
    for adv in advisories:
        if adv.update_type in {"up_to_date", "unknown"}:
            continue
        if not adv.release_notes and adv.update_type not in {"major", "unpinned"}:
            continue

        cur = adv.current_version or adv.current_spec or "unpinned"
        lat = adv.latest_version or "unknown"
        header = (
            f"## {adv.package} ({adv.ecosystem}: {cur} -> {lat}, "
            f"update={adv.update_type}, used_in_repo={adv.is_imported})"
        )
        details: list[str] = [header]
        if adv.changelog_url:
            details.append(f"Source: {adv.changelog_url}")
        if adv.release_notes:
            details.append(adv.release_notes.strip())
        else:
            details.append(
                f"No upstream release notes were retrieved automatically for {adv.package} "
                f"({cur} -> {lat})."
            )
        sections.append("\n\n".join(details))

    return "\n\n".join(sections)


def discover_dependency_changelog(
    repo_path: str | Path,
    *,
    include_dev: bool = False,
    max_packages: int = 15,
    fetch_notes: bool = True,
    http_get: HttpGetFn | None = None,
) -> DependencyDiscoveryReport:
    """Scan manifests, compare versions against PyPI/npm, and build a migration changelog."""
    root = Path(repo_path).resolve()
    deps = parse_manifest_dependencies(root)
    if not deps:
        return DependencyDiscoveryReport(
            warnings=[
                "No dependency manifests found (`requirements.txt`, `pyproject.toml`, "
                "`setup.cfg`, or `package.json`)."
            ]
        )

    candidates = deps if include_dev else [d for d in deps if not d.is_dev]
    if not candidates:
        candidates = deps

    if len(candidates) > max_packages:
        skipped = len(candidates) - max_packages
        candidates = candidates[:max_packages]
        extra_warning = (
            f"Inspected top {max_packages} prioritized dependencies ({skipped} remaining skipped)."
        )
    else:
        extra_warning = None

    client_get = http_get or _default_http_get
    advisories: list[DependencyAdvisory] = []
    warnings: list[str] = []
    if extra_warning:
        warnings.append(extra_warning)

    for dep in candidates:
        if dep.ecosystem == "pypi":
            adv, warn = _inspect_pypi_package(
                dep, http_get=client_get, fetch_notes=fetch_notes
            )
        else:
            adv, warn = _inspect_npm_package(
                dep, http_get=client_get, fetch_notes=fetch_notes
            )
        advisories.append(adv)
        if warn:
            warnings.append(warn)

    synthetic = build_synthetic_changelog(advisories)
    return DependencyDiscoveryReport(
        dependencies=deps,
        advisories=advisories,
        warnings=warnings,
        synthetic_changelog=synthetic,
    )


def _format_updated_py_constraint(current_spec: str, latest_version: str) -> str:
    """Return an updated Python version specifier preserving `==` pinning when used."""
    stripped = current_spec.strip()
    if stripped.startswith("=="):
        return f"=={latest_version}"
    return f">={latest_version}"


def _update_requirements_text(
    text: str,
    target_map: dict[str, DependencyAdvisory],
) -> tuple[str, list[str]]:
    """Update matching requirement lines in `requirements*.txt` while preserving comments."""
    updated_pkgs: list[str] = []
    out_lines: list[str] = []
    for raw_line in text.splitlines(keepends=True):
        ending = ""
        if raw_line.endswith("\r\n"):
            ending = "\r\n"
            body = raw_line[:-2]
        elif raw_line.endswith("\n"):
            ending = "\n"
            body = raw_line[:-1]
        else:
            body = raw_line

        if "#" in body:
            code_part, comment_part = body.split("#", 1)
            stripped_right = code_part.rstrip()
            ws_before_comment = code_part[len(stripped_right) :]
            comment_suffix = f"{ws_before_comment}#{comment_part}"
        else:
            code_part, comment_suffix = body, ""

        stripped_code = code_part.strip()
        if not stripped_code or stripped_code.startswith(("-", "git+", "http://", "https://")):
            out_lines.append(raw_line)
            continue

        if ";" in stripped_code:
            req_part, marker_part = stripped_code.split(";", 1)
            marker_suffix = f";{marker_part}"
        else:
            req_part, marker_suffix = stripped_code, ""

        req_match = re.match(
            r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(\[[^\]]*\])?\s*(.*)$",
            req_part.strip(),
        )
        if not req_match:
            out_lines.append(raw_line)
            continue

        pkg_name, extras, old_spec = req_match.group(1), req_match.group(2) or "", req_match.group(3).strip()
        adv = target_map.get(_normalize_py_name(pkg_name))
        if not adv or not adv.latest_version:
            out_lines.append(raw_line)
            continue

        new_spec = _format_updated_py_constraint(old_spec, adv.latest_version)
        new_line = f"{pkg_name}{extras}{new_spec}{marker_suffix}{comment_suffix}{ending}"
        if new_line != raw_line:
            updated_pkgs.append(f"{adv.package}->{adv.latest_version}")
        out_lines.append(new_line)

    return "".join(out_lines), updated_pkgs


def _update_pyproject_text(
    text: str,
    target_map: dict[str, DependencyAdvisory],
) -> tuple[str, list[str]]:
    """Update PEP 621 / Poetry package constraints inside `pyproject.toml`."""
    updated_pkgs: list[str] = []
    updated_text = text
    for adv in target_map.values():
        if not adv.latest_version:
            continue
        new_spec = _format_updated_py_constraint(adv.current_spec, adv.latest_version)
        escaped_name = re.escape(adv.package).replace(r"\-", r"[-_.]")
        # PEP 621 quoted list item, e.g. "openai==0.28.1" or "pydantic>=1.10,<2.0; python_version>='3.11'"
        pep621_pattern = re.compile(
            rf"""(["'])({escaped_name})(\[[^\]]*\])?([^"';]*)(;[^"']*)?\1""",
            re.IGNORECASE,
        )

        def _replace_pep621(match: re.Match[str]) -> str:
            quote = match.group(1)
            pkg = match.group(2)
            extras = match.group(3) or ""
            marker = match.group(5) or ""
            return f"{quote}{pkg}{extras}{new_spec}{marker}{quote}"

        candidate, count = pep621_pattern.subn(_replace_pep621, updated_text)
        if count > 0 and candidate != updated_text:
            updated_text = candidate
            updated_pkgs.append(f"{adv.package}->{adv.latest_version}")
            continue

        # Poetry key-value entry, e.g. openai = "^0.28.1"
        poetry_pattern = re.compile(
            rf"""^(\s*{escaped_name}\s*=\s*)(["'])([^"']+)\2""",
            re.IGNORECASE | re.MULTILINE,
        )

        def _replace_poetry(match: re.Match[str]) -> str:
            prefix = match.group(1)
            quote = match.group(2)
            old_val = match.group(3).strip()
            prefix_op = "^" if old_val.startswith("^") else ("~" if old_val.startswith("~") else "")
            return f"{prefix}{quote}{prefix_op}{adv.latest_version}{quote}"

        candidate, count = poetry_pattern.subn(_replace_poetry, updated_text)
        if count > 0 and candidate != updated_text:
            updated_text = candidate
            updated_pkgs.append(f"{adv.package}->{adv.latest_version}")

    return updated_text, updated_pkgs


def _update_package_json_text(
    text: str,
    target_map: dict[str, DependencyAdvisory],
) -> tuple[str, list[str]]:
    """Update matching `dependencies` / `devDependencies` versions in `package.json`."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return text, []
    if not isinstance(data, dict):
        return text, []

    updated_pkgs: list[str] = []
    for section in ("dependencies", "devDependencies"):
        mapping = data.get(section)
        if not isinstance(mapping, dict):
            continue
        for pkg, old_spec in list(mapping.items()):
            adv = target_map.get(pkg.lower())
            if not adv or not adv.latest_version or not isinstance(old_spec, str):
                continue
            cleaned_old = old_spec.strip()
            prefix = "^" if cleaned_old.startswith("^") else ("~" if cleaned_old.startswith("~") else "")
            new_spec = f"{prefix}{adv.latest_version}"
            if mapping[pkg] != new_spec:
                mapping[pkg] = new_spec
                updated_pkgs.append(f"{pkg}->{new_spec}")

    if not updated_pkgs:
        return text, []
    trailing = "\n" if text.endswith("\n") else ""
    return json.dumps(data, indent=2) + trailing, updated_pkgs


def generate_manifest_patches(
    repo_path: str | Path,
    advisories: list[DependencyAdvisory],
    *,
    only_actionable: bool = True,
) -> list[PatchResult]:
    """Generate in-memory `PatchResult` updates for outdated manifest constraints."""
    root = Path(repo_path).resolve()
    if not root.is_dir():
        return []

    eligible: list[DependencyAdvisory] = []
    for adv in advisories:
        if not adv.latest_version or adv.update_type in {"up_to_date", "unknown"}:
            continue
        if only_actionable and not adv.release_notes and adv.update_type not in {"major", "unpinned"}:
            continue
        eligible.append(adv)

    if not eligible:
        return []

    pypi_targets = {
        _normalize_py_name(adv.package): adv
        for adv in eligible
        if adv.ecosystem == "pypi"
    }
    npm_targets = {
        adv.package.lower(): adv
        for adv in eligible
        if adv.ecosystem == "npm"
    }

    patches: list[PatchResult] = []
    manifest_paths: list[Path] = []
    if pypi_targets:
        manifest_paths.extend(sorted(root.glob("requirements*.txt")))
        req_dir = root / "requirements"
        if req_dir.is_dir():
            manifest_paths.extend(sorted(req_dir.glob("*.txt")))
        pyproject = root / "pyproject.toml"
        if pyproject.is_file():
            manifest_paths.append(pyproject)
    if npm_targets:
        pkg_json = root / "package.json"
        if pkg_json.is_file():
            manifest_paths.append(pkg_json)

    for manifest in manifest_paths:
        rel_path = manifest.relative_to(root).as_posix()
        orig = manifest.read_text(encoding="utf-8")
        if manifest.name == "package.json":
            updated, changed = _update_package_json_text(orig, npm_targets)
        elif manifest.name == "pyproject.toml":
            updated, changed = _update_pyproject_text(orig, pypi_targets)
        else:
            updated, changed = _update_requirements_text(orig, pypi_targets)

        if updated == orig or not changed:
            continue

        diff = "".join(
            difflib.unified_diff(
                orig.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
            )
        )
        patches.append(
            PatchResult(
                file_path=rel_path,
                original_code=orig,
                updated_code=updated,
                unified_diff=diff,
                rule_ids_cited=[],
                explanation=f"Updated dependency manifest constraints ({', '.join(changed)}).",
            )
        )

    return patches
