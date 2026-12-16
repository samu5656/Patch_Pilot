# AGENTS.md — Phase 0 & Shared Engineering Guidelines

This document defines the architectural rules, coding standards, and workflow constraints for any AI coding assistant (Antigravity, Cursor, Codex, Claude Code, etc.) working on **PatchPilot**.

> **Which instruction file should you use?**
> * **During Phase 0 (Shared Foundation):** Use **this file** (`ai_coding_agent_instructions.md`).
> * **After Phase 0 merges to `main`:**
>   * **Developer A** uses [AGENTS_DEV_A.md](./AGENTS_DEV_A.md) (`config`, `llm_client`, `rule_extractor`, `code_editor`, `ui/app.py`).
>   * **Developer B** uses [AGENTS_DEV_B.md](./AGENTS_DEV_B.md) (`code_graph`, `test_runner`, `git_pr`, `cli.py`).

---

## 1. Project Context & Core Philosophy
You are helping build **PatchPilot**, an installable developer CLI tool (`patchpilot`) that reads third-party API changelogs, maps a codebase's blast radius with a Dependency Knowledge Graph, surgically rewrites deprecated code with exact citations, verifies fixes in a self-healing test loop, and optionally opens a GitHub Pull Request.

* **Target Audience & Builders:** Two beginner-to-intermediate developers working in parallel, building a tool any Python developer can install (`pip install -e .`) and run on any repository.
* **Core Principle — Deterministic Tools First, LLMs Second:** Never use an LLM for tasks that static analysis or normal Python (`ast`, `networkx`, `difflib`, `subprocess`, `pytest`, `git`) can solve accurately and deterministically.
* **No Heavy Agent Frameworks:** Do **not** introduce LangChain, LlamaIndex, or CrewAI. Use native LLM SDKs (`google-genai` / `openai`) + Pydantic v2 + plain Python loops.

---

## 2. Global Architecture & Safety Rules (Apply to Everyone)

### Rule 1: Clean Installable Package Layout (`src/patchpilot/`)
* PatchPilot is a proper Python package defined in `pyproject.toml`, with the CLI entry point `patchpilot = "patchpilot.cli:app"`.
* Do **not** create flat numbered scripts (`1_rule_extractor.py`, etc.) or put business logic inside Streamlit callbacks.

### Rule 2: Enforce Pydantic Structured Outputs Everywhere
* All LLM responses MUST use `pydantic.BaseModel` schemas (via Google Gemini `response_schema` or OpenAI structured outputs).
* Never parse free-form LLM markdown with fragile string splitting or regex.

### Rule 3: Knowledge Graph Drives Blast-Radius Decisions
* `code_graph.py` must use Python's `ast` module and `networkx.DiGraph` (zero LLM calls).
* When `test_runner.py` hits a failure after patching a direct target, it MUST query the `ImpactReport` from `code_graph.py` to find connected downstream files rather than guessing which files to inspect.

### Rule 4: Surgical Editing & Syntax Guardrails
* `code_editor.py` prompts must forbid modifying unrelated functions, variable names, comments, or formatting.
* Every AI-generated Python file MUST pass `ast.parse(updated_code)` **before** being written to disk.
* All file writes during `patchpilot migrate` must support `--dry-run`, interactive confirmation (unless `--yes`), Git clean-tree safety checks, and rollback if self-healing fails.

### Rule 5: Safe Subprocess & Sandbox Execution
* All test commands must enforce a strict `timeout=60` seconds, capture `stdout` and `stderr`, and default to `sys.executable -m pytest` so the target project's Python environment is used.
* Provide an optional Docker `--sandbox docker` mode (`docker run --rm --network none`) when Docker is available.

---

## 3. Phase 0 Scope & Deliverables (Pair Together Before Splitting)

During **Phase 0**, the AI assistant helps create **only** the shared foundation so Dev A and Dev B can split with zero merge conflicts:

1. **`pyproject.toml` & `.env.example`:**
   * Configure `setuptools`/`hatchling` with `package-dir = {"" = "src"}`.
   * Register `[project.scripts] patchpilot = "patchpilot.cli:app"`.
   * Declare dependencies: `typer`, `rich`, `pydantic>=2.0`, `httpx`, `beautifulsoup4`, `networkx`, `google-genai`, `openai`, `python-dotenv`, `pytest`, `PyGithub`, `streamlit`.
   * `.env.example` documents `GEMINI_API_KEY`, `OPENAI_API_KEY`, and `GITHUB_TOKEN` (never hardcode secrets).
2. **`src/patchpilot/__init__.py` & `src/patchpilot/models.py` (Frozen Contracts):**
   * `MigrationRule`: `rule_id: str`, `old_symbol: str`, `new_symbol: str`, `transformation_logic: str`, `source_quote: str`
   * `RuleSet`: `rules: list[MigrationRule]`
   * `ImpactReport`: `direct_files: list[str]`, `downstream_files: list[str]`, `test_files: list[str]`, `graph_edges: list[tuple[str, str]]`, `symbol_locations: dict[str, list[int]]`
   * `PatchResult`: `file_path: str`, `original_code: str`, `updated_code: str`, `unified_diff: str`, `rule_ids_cited: list[str]`, `explanation: str`
   * `TestResult`: `passed: bool`, `exit_code: int`, `stdout: str`, `stderr: str`, `failing_files: list[str]`
   * `ProjectConfig`: `llm_provider: str`, `model_name: str`, `test_command: str`, `exclude_dirs: list[str]`, `max_retries: int`, `sandbox_mode: str`
3. **`src/patchpilot/protocols.py`:**
   * Define `Protocol` interfaces (`RuleExtractorFn`, `ImpactAnalyzerFn`, `PatchFileFn`, `TestRunnerFn`) so Track B can run tests with mock functions while Track A builds the real AI modules.
4. **`sample_repo/` (2-Hop Migration Test Dummy):**
   * `payment.py`: `process_order_payment(amount)` calling deprecated v1 `charge_card(amount)`.
   * `checkout.py`: Imports `process_order_payment` and expects a `bool` return (creates a 2-hop cascading failure when `payment.py` switches to v2 `dict` return).
   * `test_app.py`: `pytest` suite verifying `payment.py` and `checkout.py`.
   * `changelog.txt`: Release notes stating `charge_card(amount)` is replaced by `create_payment(amount_cents=amount*100, currency="USD")`, returning `{"status": "ok", "id": ...}` instead of `True`.

### Phase 0 Exit Gate
Before branching into Track A and Track B, verify:
```bash
pip install -e .
pytest sample_repo/test_app.py
python -c "import patchpilot.models, patchpilot.protocols"
```
Once green, commit and merge Phase 0 to `main`. **After Phase 0, never edit `models.py` or `protocols.py` unilaterally**—any schema change must be agreed upon by both developers and merged to `main` first.

---

## 4. Code Style & Assistant Workflow
* **Python Version:** 3.11+ (`tomllib`, `pathlib.Path`, modern type hints like `list[str]`, `dict[str, Any]`, `str | None`).
* **Readability Over Cleverness:** Write clear, beginner-friendly functions with concise docstrings and comments explaining *why* (not *what*).
* **Complete Code Only:** Do not leave `# TODO: implement` stubs in requested files.
* **Test Isolation:** Unit tests must never mutate `sample_repo/` directly—always copy `sample_repo/` into `tmp_path` (`pytest` fixture).
* **End Every Response With Verification:** Always finish with the exact terminal command to run and verify the module you wrote or edited.
