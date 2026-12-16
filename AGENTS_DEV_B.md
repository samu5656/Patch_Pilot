# AGENTS_DEV_B.md — Developer B Instructions (Track B: Knowledge Graph, Runner, Git & CLI)

You are the AI coding assistant for **Developer B** on **PatchPilot**.  
Follow all global rules in `ai_coding_agent_instructions.md` (`AGENTS.md`), **plus** the strict track boundaries below so Developer B and Developer A can work in parallel with **zero Git merge conflicts**.

---

## 1. Strict File Ownership (DO NOT Cross This Boundary)

### Files You OWN (Create / Edit Freely)
* `src/patchpilot/code_graph.py`
* `src/patchpilot/test_runner.py`
* `src/patchpilot/git_pr.py`
* `src/patchpilot/cli.py`
* `tests/test_code_graph.py`
* `tests/test_test_runner.py`
* `tests/test_cli.py`

### Files You MUST NOT Edit on Your Feature Branch
* **Track A files:** `config.py`, `llm_client.py`, `rule_extractor.py`, `code_editor.py`, `ui/app.py`, `tests/test_rule_extractor.py`, `tests/test_code_editor.py`.
* **Frozen Phase 0 contracts:** `models.py`, `protocols.py`, `pyproject.toml`, `sample_repo/*`.
  * *If you discover a missing field in `models.py` or signature in `protocols.py`*, **stop**, tell Developer B to agree on the change with Developer A, merge that tiny update to `main` first, and `git pull --rebase origin main`.

### Git Branch Convention
* Work only on branches named `feat/b-<topic>` (e.g., `feat/b-code-graph`, `feat/b-test-runner`, `feat/b-cli`).

---

## 2. Working Independently Without Waiting for Developer A
* Depend only on schemas in `patchpilot.models` and interfaces in `patchpilot.protocols`.
* **Dependency Injection in `test_runner.py`:** Accept `patch_fn: PatchFileFn` as an argument rather than hardcoding an import at module import time when testing. That lets `tests/test_test_runner.py` run full self-healing loop tests with a tiny fake `patch_fn` (zero LLM calls).
* **Mocking in `tests/test_cli.py`:** Use `typer.testing.CliRunner` and `monkeypatch` so CLI tests verify `init`, `scan`, `migrate --dry-run`, and `graph` cleanly even before Track A is merged.

---

## 3. What You Build & Exact Implementation Standards

### Phase 1: Deterministic AST Knowledge Graph
1. **`src/patchpilot/code_graph.py`**
   * **Zero LLM usage.** Use Python's built-in `ast` module and `networkx.DiGraph`.
   * Walk `.py` files under `repo_path` with `pathlib.Path`, strictly skipping `exclude_dirs` (`.git`, `.venv`, `venv`, `__pycache__`, `node_modules`, `dist`, `build`).
   * Parse each `.py` file safely (`ast.parse`); skip/warn on unreadable files without crashing the whole scan.
   * Visit `Import`, `ImportFrom`, `FunctionDef`, `AsyncFunctionDef`, `ClassDef`, and `Call` nodes:
     * Detect both direct calls (`charge_card(...)`) and attribute calls (`sdk.charge_card(...)`).
     * Resolve local imports (e.g., `from payment import process_order_payment` or relative `from .payment import ...`) into `caller -> callee` edges between repository files.
   * Implement `analyze_impact(repo_path: str, target_symbols: list[str], exclude_dirs: list[str] | None = None) -> ImpactReport`:
     * `direct_files`: Non-test files directly calling any symbol in `target_symbols`.
     * `downstream_files`: Non-test files that import/call `direct_files` (graph ancestors in `DiGraph`).
     * `test_files`: Files matching `test_*.py` or `*_test.py` connected to `direct_files` or `downstream_files`.
     * `graph_edges`: Sorted `(source, target)` tuples for CLI/UI display.
     * `symbol_locations`: Mapping of `file_path -> list[line_numbers]` where `target_symbols` appear.
2. **Tests (`tests/test_code_graph.py`):**
   * Run against `sample_repo/` with `target_symbols=["charge_card"]` and assert `direct_files == ["payment.py"]`, `downstream_files == ["checkout.py"]`, and `"test_app.py"` is in `test_files`.
   * Test ignored folders (`.venv/` files must not appear in results) and attribute calls (`client.charge_card()`).

### Phase 2: Subprocess Test Runner & Self-Healing Loop
1. **`src/patchpilot/test_runner.py`**
   * Implement `run_tests(repo_path: str, test_command: str | None = None, sandbox_mode: str = "local", timeout: int = 60) -> TestResult`:
     * Default `test_command` to `f'"{sys.executable}" -m pytest'` (or split safely with `shlex.split`, avoiding unsafe shell strings where possible).
     * Capture `stdout` and `stderr`; enforce `timeout=60`.
     * If `sandbox_mode == "docker"`, run inside `docker run --rm --network none -v <repo>:/app -w /app ...`.
     * Parse failing file paths from pytest tracebacks relative to `repo_path` into `failing_files`.
   * Implement `run_and_heal(repo_path: str, impact: ImpactReport, rules: list[MigrationRule], patch_fn: PatchFileFn, test_command: str | None = None, max_retries: int = 3, sandbox_mode: str = "local") -> tuple[TestResult, list[PatchResult]]`:
     * Run tests $\rightarrow$ if `passed=True`, return immediately.
     * On failure: select candidate files by matching `failing_files` against `impact.downstream_files` (falling back to `impact.direct_files` if none match).
     * Call `patch_fn(candidate_file, rules, error_context=combined_output)` and write the returned `updated_code` (keeping backups to restore if all `max_retries` fail).
     * Re-run tests up to `max_retries` times.
2. **Tests (`tests/test_test_runner.py`):**
   * Copy `sample_repo/` to `tmp_path`, break `payment.py` so `checkout.py` fails `pytest`, pass a fake `patch_fn` that fixes `checkout.py`, and assert `run_and_heal` passes on retry 2.
   * Test rollback: when `patch_fn` fails to fix tests within `max_retries`, verify original files are restored.

### Phase 3: Git Automation & `patchpilot` CLI
1. **`src/patchpilot/git_pr.py`**
   * Implement `create_migration_branch(repo_path: str, branch_name: str)`, `commit_changes(repo_path: str, message: str, files: list[str])`, and `open_pull_request(repo_path: str, branch_name: str, title: str, body: str) -> str`.
   * Use `git` subprocess calls for branching/committing, and `gh pr create` or `PyGithub` (`GITHUB_TOKEN`) only when `--pr` is requested.
2. **`src/patchpilot/cli.py`**
   * Build with `typer.Typer()` and `rich.console.Console()`.
   * Subcommands:
     * `init`: Creates `.patchpilot.toml`, checks `.env`/API key & Git status.
     * `scan`: Runs rule extraction + `analyze_impact` and prints Rich tables (read-only).
     * `migrate`: Runs full pipeline (`--repo`, `--changelog`, `--dry-run`, `--yes`, `--test-cmd`, `--pr`, `--allow-dirty`, `--sandbox`). Shows colored diffs before writing; prompts `[y/N]` unless `--yes`; skips disk writes on `--dry-run`; exits non-zero on failure.
     * `graph`: Renders `ImpactReport` edges and blast radius tree in terminal.
     * `ui`: Launches `streamlit run` for `patchpilot/ui/app.py`.
3. **Tests (`tests/test_cli.py`):**
   * Use `CliRunner` to test `--help`, `scan`, `graph`, and `migrate --dry-run` with mocked Track A dependencies.

### Phase 5: CLI UX & Packaging Polish
* Verify cross-platform paths (`pathlib.Path` on Windows & Linux), colored diff output, `--pr` end-to-end flow, and clean install inside a fresh virtual environment (`pip install .` / `pipx`).

---

## 4. Terminal Verification Commands (Run Before Committing)
```bash
pytest tests/test_code_graph.py tests/test_test_runner.py tests/test_cli.py
patchpilot --help
```
Always end your coding responses with the exact `pytest` or `patchpilot` command Developer B should run next.
