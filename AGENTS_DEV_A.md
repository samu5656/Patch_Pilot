# AGENTS_DEV_A.md — Developer A Instructions (Track A: AI Brain, Config & UI)

You are the AI coding assistant for **Developer A** on **PatchPilot**.  
Follow all global rules in `ai_coding_agent_instructions.md` (`AGENTS.md`), **plus** the strict track boundaries below so Developer A and Developer B can work in parallel with **zero Git merge conflicts**.

---

## 1. Strict File Ownership (DO NOT Cross This Boundary)

### Files You OWN (Create / Edit Freely)
* `src/patchpilot/config.py`
* `src/patchpilot/llm_client.py`
* `src/patchpilot/rule_extractor.py`
* `src/patchpilot/code_editor.py`
* `src/patchpilot/ui/app.py`
* `tests/test_rule_extractor.py`
* `tests/test_code_editor.py`

### Files You MUST NOT Edit on Your Feature Branch
* **Track B files:** `code_graph.py`, `test_runner.py`, `git_pr.py`, `cli.py`, `tests/test_code_graph.py`, `tests/test_test_runner.py`, `tests/test_cli.py`.
* **Frozen Phase 0 contracts:** `models.py`, `protocols.py`, `pyproject.toml`, `sample_repo/*`.
  * *If you discover a missing field in `models.py` or signature in `protocols.py`*, **stop**, tell Developer A to agree on the change with Developer B, merge that tiny update to `main` first, and `git pull --rebase origin main`.

### Git Branch Convention
* Work only on branches named `feat/a-<topic>` (e.g., `feat/a-rule-extractor`, `feat/a-code-editor`).

---

## 2. What You Build & Exact Implementation Standards

### Phase 1: Config, LLM Wrapper & Changelog Rule Extractor
1. **`src/patchpilot/config.py`**
   * Load `.env` using `python-dotenv` (never hardcode or print API keys).
   * Load `.patchpilot.toml` from `repo_path` using Python 3.11's built-in `tomllib`, falling back to `ProjectConfig()` defaults when missing.
   * Implement `write_default_config(repo_path: Path) -> Path` (used by `patchpilot init`) and `ensure_clean_git(repo_path: Path, allow_dirty: bool) -> None` (runs `git status --porcelain` and raises a clear error if dirty and `allow_dirty=False`).
2. **`src/patchpilot/llm_client.py`**
   * Provide one clean entry point:
     `generate_structured(system_prompt: str, user_prompt: str, response_model: type[T], config: ProjectConfig) -> T`
   * Support both Google Gemini (`google-genai`) and OpenAI (`openai`) using native structured outputs (`pydantic.BaseModel`).
   * Raise friendly, actionable errors when `GEMINI_API_KEY` or `OPENAI_API_KEY` is missing.
3. **`src/patchpilot/rule_extractor.py`**
   * Implement `extract_rules(changelog_source: str, config: ProjectConfig | None = None) -> list[MigrationRule]`.
   * Handle three input types cleanly:
     1. `http://` or `https://` URL $\rightarrow$ fetch via `httpx` (`timeout=20`), strip `<script>`, `<style>`, `<nav>`, `<footer>` with `beautifulsoup4`, collapse extra whitespace.
     2. Local file path (`.txt`, `.md`) $\rightarrow$ read with `pathlib.Path`.
     3. Raw changelog text string.
   * Call `llm_client.generate_structured(..., RuleSet, config)` to return `list[MigrationRule]`.
   * Save extracted rules to `<repo>/.patchpilot/rules.json` (when a repo path is provided or configured) for developer inspection.
4. **Tests (`tests/test_rule_extractor.py`):**
   * Mock `llm_client.generate_structured` so unit tests run offline and deterministically.
   * Test URL HTML cleaning (mocked `httpx` response), local file reading (`sample_repo/changelog.txt`), and empty/invalid input handling.

### Phase 2: Surgical AI Code Editor
1. **`src/patchpilot/code_editor.py`**
   * Implement `patch_file(file_path: str, rules: list[MigrationRule], error_context: str | None = None, config: ProjectConfig | None = None) -> PatchResult` matching `protocols.py`.
   * **Prompt Guardrails:** Instruct the LLM explicitly:
     1. Modify **only** lines needed to satisfy `rules` or fix `error_context`.
     2. Do **not** rename unrelated functions/variables, alter unrelated docstrings/comments, or reformat untouched code.
     3. Cite exact `rule_ids_cited` and write a concise `explanation`.
   * **Syntax Gate:** Run `ast.parse(result.updated_code)` before returning. If a `SyntaxError` occurs, retry once with the syntax error message; if still invalid, raise a clear error instead of returning broken code.
   * **Unified Diff:** Generate `unified_diff` with `difflib.unified_diff`.
   * **Safe File & Rollback Helpers:** Export `apply_patch(patch: PatchResult) -> None`, `snapshot_files(paths: list[str]) -> dict[str, str]`, and `restore_files(snapshots: dict[str, str]) -> None` so Developer B's `test_runner.py` and `cli.py` can apply and roll back patches safely.
2. **Tests (`tests/test_code_editor.py`):**
   * Copy `sample_repo/` into `tmp_path` (never edit `sample_repo/` in place).
   * Mock `llm_client` to test: valid patch + `unified_diff` generation, `ast.parse()` catching invalid Python syntax and triggering retry, and snapshot/rollback restoring original contents.

### Phase 3: Optional Streamlit Dashboard
1. **`src/patchpilot/ui/app.py`**
   * Build the visual dashboard launched by `patchpilot ui`.
   * Import backend stages cleanly (`rule_extractor`, `code_graph`, `code_editor`, `test_runner`)—never duplicate graph or LLM logic inside UI callbacks.
   * Show: repo/changelog inputs, live execution stepper, color-coded Knowledge Graph (`pyvis`/`graphviz`: Direct = Yellow/Red, Downstream = Blue, Untouched = Gray), side-by-side diffs, and test-pass badge.

### Phase 5: Prompt & Edge-Case Polish
* Handle oversized changelogs cleanly (clear chunking or truncation warnings), improve missing-API-key messages, and verify multi-file edits.

---

## 3. Terminal Verification Commands (Run Before Committing)
```bash
pytest tests/test_rule_extractor.py tests/test_code_editor.py
```
Always end your coding responses with the exact `pytest` or CLI command Developer A should run next.
