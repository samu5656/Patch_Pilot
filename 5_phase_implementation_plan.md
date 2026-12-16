# PatchPilot — CLI Implementation Plan & Parallel 2-Person Roadmap

This plan transforms PatchPilot into an installable developer CLI tool (`patchpilot`) and divides all work between **two developers (Dev A and Dev B)** so both can build and test **in parallel with zero Git merge conflicts**.

---

## Team of Two: Conflict-Free Parallel Ownership

### Why Merge Conflicts Happen (and How We Prevent Them)
Merge conflicts happen when two people edit the same file at the same time. We prevent them using three rules:
1. **Freeze Shared Contracts First (Phase 0):** Both teammates agree on `models.py` and `protocols.py` *before* splitting up, and merge them to `main`.
2. **Strict File Ownership:** Dev A and Dev B **never edit each other's files**.
3. **Mocking Between Tracks:** Dev B's test runner and CLI accept functions/protocols defined in `protocols.py`, so Dev B can test the entire CLI and self-healing loop using fake/mock functions without waiting for Dev A's AI modules to finish.

### Module Ownership Matrix

| Track | Owner | Owned Files (Exclusive Write Access) | Responsibilities |
| :--- | :--- | :--- | :--- |
| **Shared (Phase 0 Only)** | Both Together | `pyproject.toml`, `.env.example`, `src/patchpilot/models.py`, `src/patchpilot/protocols.py`, `sample_repo/*` | Package setup, data schemas, interfaces, dummy test repository |
| **Track A: AI Brain, Config & UI** | **Developer A** | `src/patchpilot/config.py`<br>`src/patchpilot/llm_client.py`<br>`src/patchpilot/rule_extractor.py`<br>`src/patchpilot/code_editor.py`<br>`src/patchpilot/ui/app.py`<br>`tests/test_rule_extractor.py`<br>`tests/test_code_editor.py` | Settings & API keys, Gemini/OpenAI wrapper, changelog HTML/URL parser, surgical AI code rewriter, `ast.parse` syntax check, diff generation, optional Streamlit UI |
| **Track B: Graph, Runner, Git & CLI** | **Developer B** | `src/patchpilot/code_graph.py`<br>`src/patchpilot/test_runner.py`<br>`src/patchpilot/git_pr.py`<br>`src/patchpilot/cli.py`<br>`tests/test_code_graph.py`<br>`tests/test_test_runner.py`<br>`tests/test_cli.py` | Python AST parser, NetworkX Knowledge Graph & blast radius, `pytest` runner & self-healing loop, Git branch/commit & GitHub PR, Typer + Rich CLI |

### Git Workflow Rules for Two Developers
* **Branch naming:** Dev A works on `feat/a-<topic>` (e.g., `feat/a-rule-extractor`); Dev B works on `feat/b-<topic>` (e.g., `feat/b-code-graph`).
* **Pulling updates:** Whenever one person finishes a module and merges to `main`, the other runs `git pull --rebase origin main`. Because files do not overlap, rebasing is automatic.
* **Schema changes:** If either person needs a new field in `models.py`, both agree on it first, update `models.py` in a small commit to `main`, and pull before continuing.

---

## Phase 0: Shared Foundation & Contracts (Do Together First — ~1–2 Hours)
**Objective:** Make `patchpilot` installable locally (`pip install -e .`), lock down all data contracts, and create the `sample_repo/` test target.

### Tasks (Pair Together)
1. **Create `pyproject.toml` & Package Skeleton:**
   * Configure `src/patchpilot/` layout and register `[project.scripts] patchpilot = "patchpilot.cli:app"`.
   * Add dependencies: `typer`, `rich`, `pydantic`, `httpx`, `beautifulsoup4`, `networkx`, `google-genai`, `openai`, `python-dotenv`, `pytest`, `PyGithub`, `streamlit`.
2. **Create `src/patchpilot/models.py` (Frozen Data Contracts):**
   * `MigrationRule(rule_id, old_symbol, new_symbol, transformation_logic, source_quote)`
   * `ImpactReport(direct_files, downstream_files, test_files, graph_edges, symbol_locations)`
   * `PatchResult(file_path, original_code, updated_code, unified_diff, rule_ids_cited, explanation)`
   * `TestResult(passed, exit_code, stdout, stderr, failing_files)`
   * `ProjectConfig(llm_provider, model_name, test_command, exclude_dirs, max_retries, sandbox_mode)`
3. **Create `src/patchpilot/protocols.py`:**
   * Lightweight Python `Protocol` signatures for `extract_rules(...)`, `analyze_impact(...)`, `patch_file(...)`, and `run_and_heal(...)` so both devs can code against the exact same function signatures.
4. **Create `sample_repo/` (The Test Dummy):**
   * `payment.py`: Defines `process_order_payment(amount)` calling deprecated v1 `charge_card(amount)`.
   * `checkout.py`: Imports `process_order_payment` from `payment.py` and checks `if ok:` (2-hop dependency to prove Knowledge Graph blast radius).
   * `test_app.py`: `pytest` suite verifying `payment.py` and `checkout.py`.
   * `changelog.txt`: Plain-text release notes stating `charge_card(amount)` is replaced by `create_payment(amount_cents=amount*100, currency="USD")`, returning `{"status": "ok", "id": ...}` instead of `True`.

### Verification Gate
* Run `pip install -e .` and `pytest sample_repo/test_app.py`.
* **Pass Criteria:** `sample_repo` tests pass cleanly, `python -c "import patchpilot.models"` succeeds, and both devs merge Phase 0 to `main` before branching.

---

## Phase 1: Parallel Track Kickoff — Rule Extractor (Dev A) & AST Knowledge Graph (Dev B)
Now both developers split and work **100% independently**.

### Developer A: Config, LLM Client & Rule Extractor
1. **Build `src/patchpilot/config.py`:**
   * Load `.env` (`GEMINI_API_KEY` / `OPENAI_API_KEY` / `GITHUB_TOKEN`) and `.patchpilot.toml` (falling back to defaults).
   * Helper `ensure_clean_git(repo_path, allow_dirty)` to protect developers from losing uncommitted edits.
2. **Build `src/patchpilot/llm_client.py`:**
   * Implement `generate_structured(system_prompt, user_prompt, response_model)` supporting Gemini/OpenAI structured JSON outputs.
3. **Build `src/patchpilot/rule_extractor.py`:**
   * Accept a local file path, raw string, or `http(s)://` URL.
   * For URLs: fetch with `httpx`, strip `<script>`, `<style>`, `<nav>` via `beautifulsoup4`.
   * Call `llm_client.generate_structured(...)` to return `list[MigrationRule]`.
   * Write `.patchpilot/rules.json` for transparency and debugging.

### Developer B: AST Dependency Knowledge Graph
1. **Build `src/patchpilot/code_graph.py`:**
   * Walk `.py` files in `repo_path` while skipping `.git`, `.venv`, `venv`, `__pycache__`, `node_modules`.
   * Use Python's `ast` module to collect `Import`, `ImportFrom`, `FunctionDef`, `ClassDef`, and `Call` (including `module.func()` attribute calls).
   * Build a `networkx.DiGraph` of `caller -> callee` edges between local files.
   * Implement `analyze_impact(repo_path, target_symbols) -> ImpactReport`:
     * `direct_files`: Source files calling any symbol in `target_symbols`.
     * `downstream_files`: Files that import/call `direct_files` (found via graph ancestors).
     * `test_files`: Files matching `test_*.py` or `*_test.py` connected to the blast radius.

### Verification Gates (Independent)
* **Dev A runs:** `pytest tests/test_rule_extractor.py` + test against `sample_repo/changelog.txt`.  
  **Pass Criteria:** Outputs valid `MigrationRule` JSON (`old_symbol="charge_card"`, `new_symbol="create_payment"`).
* **Dev B runs:** `pytest tests/test_code_graph.py` + test against `sample_repo/` with `["charge_card"]`.  
  **Pass Criteria:** Reports `direct_files=['payment.py']`, `downstream_files=['checkout.py']`, `test_files=['test_app.py']`.

---

## Phase 2: Parallel Core — Surgical Code Editor (Dev A) & Self-Healing Runner (Dev B)

### Developer A: Surgical AI Code Editor
1. **Build `src/patchpilot/code_editor.py`:**
   * Implement `patch_file(file_path, rules, error_context=None) -> PatchResult`.
   * Prompt enforces strict guardrails: *only modify lines required by `rules` or `error_context`; preserve comments, formatting, and unrelated functions.*
   * **Syntax Guardrail:** Run `ast.parse(result.updated_code)` before returning; if invalid Python syntax, automatically retry once with the syntax error message.
   * Generate `unified_diff` using Python's `difflib.unified_diff`.
   * Add `apply_patch(patch_result)` and `restore_backups(backups)` helpers for safe file writing/rollback.

### Developer B: Test Runner & Self-Healing Loop
1. **Build `src/patchpilot/test_runner.py`:**
   * Implement `run_tests(repo_path, test_command, sandbox_mode="local") -> TestResult` using `subprocess.run(..., capture_output=True, text=True, timeout=60)` (plus optional Docker `--network none` mode).
   * Parse failing file paths from pytest tracebacks.
   * Implement `run_and_heal(repo_path, impact, rules, patch_fn, max_retries=3)`:
     * Runs tests $\rightarrow$ if `exit_code == 0`, returns success.
     * If tests fail: matches failing files against `impact.downstream_files` (or `direct_files`), calls `patch_fn(failing_file, rules, error_context=stderr)`, applies patch, and re-runs tests (up to `max_retries`).
   * Write `tests/test_test_runner.py` using a **mock `patch_fn`** (no LLM required!) simulating `payment.py` breaking `checkout.py` and fixing it on attempt 2.

### Verification Gates (Independent)
* **Dev A runs:** `pytest tests/test_code_editor.py` on a copy of `sample_repo/payment.py`.  
  **Pass Criteria:** `charge_card` becomes `create_payment`, `ast.parse` passes, and unrelated lines remain untouched.
* **Dev B runs:** `pytest tests/test_test_runner.py`.  
  **Pass Criteria:** Mock self-healing loop detects failure in `checkout.py`, invokes `patch_fn`, and exits `0` on retry 2.

---

## Phase 3: Parallel Interfaces — Git/PR & CLI Shell (Dev B) & Visual Dashboard (Dev A)

### Developer B: Git Automation & `patchpilot` CLI
1. **Build `src/patchpilot/git_pr.py`:**
   * Implement `create_migration_branch(repo_path, branch_name)`, `commit_changes(...)`, and `open_pull_request(...)` (using `git` CLI + `gh` CLI or `PyGithub`).
2. **Build `src/patchpilot/cli.py` (Typer + Rich):**
   * `patchpilot init`: Interactive setup creating `.patchpilot.toml` and checking API key / Git status.
   * `patchpilot scan`: Runs Stage 1 + Stage 2 and renders a Rich table of rules + Direct/Downstream blast radius (read-only).
   * `patchpilot migrate`: Runs Stages 1 $\rightarrow$ 2 $\rightarrow$ 3 (preview diffs, prompt `[y/N]` unless `--yes` or `--dry-run`) $\rightarrow$ Stage 4 (self-healing tests) $\rightarrow$ Stage 5 (optional `--pr`).
   * `patchpilot graph`: Prints dependency edges and blast radius tree in the terminal.
   * `patchpilot ui`: Launches `streamlit run` pointing to `ui/app.py`.
   * Write `tests/test_cli.py` using Typer's `CliRunner` with mocked LLM calls.

### Developer A: Optional Streamlit Dashboard
1. **Build `src/patchpilot/ui/app.py`:**
   * Inputs: Local repo path (or GitHub URL) + changelog URL/text + **"Run PatchPilot"** button.
   * Live execution stepper (`Extracting Rules` $\rightarrow$ `Building Knowledge Graph` $\rightarrow$ `Patching & Testing` $\rightarrow$ `Complete`).
   * Knowledge Graph visualization (`pyvis` / `graphviz`) color-coded: **Yellow/Red** = Direct target, **Blue** = Downstream blast radius, **Gray** = Untouched.
   * Side-by-side diff viewer + test pass badge + optional PR link.

### Verification Gates (Independent)
* **Dev B runs:** `patchpilot --help`, `patchpilot init`, and `pytest tests/test_cli.py`.  
  **Pass Criteria:** All 5 CLI subcommands register cleanly, `--dry-run` edits zero files, and mocked `migrate` passes.
* **Dev A runs:** `streamlit run src/patchpilot/ui/app.py` (with mock or real Stage 1–3 outputs).  
  **Pass Criteria:** Dashboard renders graph nodes, diffs, and status stepper without errors.

---

## Phase 4: Integration (Together — Wire Real Modules End-to-End)
**Objective:** Merge Track A and Track B into `main` and verify real AI + real AST + real `pytest` on `sample_repo/` and a second external Python repo.

### Tasks (Pair Together)
1. Merge both feature branches into `main` (zero file conflicts because Track A and Track B own separate files!).
2. Verify `cli.py` and `ui/app.py` invoke the real implementations of `rule_extractor`, `code_graph`, `code_editor`, `test_runner`, and `git_pr`.
3. Add an end-to-end integration test running `patchpilot scan` and `patchpilot migrate --dry-run` on a temporary copy of `sample_repo/`.
4. Test real rollback behavior: force a failing test beyond `max_retries=3` and verify files are restored cleanly.

### Verification Gate
* Run `patchpilot migrate --repo <temp_copy_of_sample_repo> --changelog sample_repo/changelog.txt --yes`.
* **Pass Criteria:**
  1. Stage 1 extracts `charge_card` $\rightarrow$ `create_payment`.
  2. Stage 2 flags `payment.py` (direct) and `checkout.py` (downstream).
  3. Stage 3 patches `payment.py`; `pytest` fails in `checkout.py`.
  4. Stage 4 reads traceback, patches `checkout.py`, re-runs `pytest`, and exits `0`.

---

## Phase 5: Developer Polish, Packaging & Demo Readiness
**Objective:** Make PatchPilot reliable enough for other developers to install and use on real projects.

### Tasks (Split Cleanly)
* **Dev A:** Polish LLM prompts for multi-file migrations, edge cases (large changelogs, rate limits, clearer error messages when API key is missing), and README examples.
* **Dev B:** Polish CLI UX (`rich` diff colors, `--pr` flow on a real GitHub test repo, Docker `--sandbox docker` flag, packaging check with `pipx` / fresh virtualenv install).

### Final Verification Gate
* Install PatchPilot into a **brand-new empty virtualenv** (`pip install .`) and run `patchpilot init`, `patchpilot scan`, and `patchpilot migrate` on an external test repository with 3 consecutive successful runs.
