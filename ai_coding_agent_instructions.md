# AGENTS.md — Engineering Guidelines & AI Assistant Instructions

This document defines the architectural rules, coding standards, and behavioral constraints for any AI coding assistant (Cursor, Antigravity, Codex, Claude Code, etc.) working on **PatchPilot**.

---

## 1. Project Context & Core Philosophy
You are helping build **PatchPilot**, an autonomous API migration and verification agent.
* **Target Builder:** Beginner-to-intermediate developer building in a 5-day sprint.
* **Core Architectural Principle:** **Deterministic tools first, LLMs second.** Never use an LLM for tasks that static analysis (`ast`, `networkx`, `difflib`, `pytest`) can solve accurately and deterministically.
* **Modularity:** Each pipeline stage lives in its own standalone `.py` file (`1_rule_extractor.py` through `5_github_pr.py`) so it can be run and debugged via `python <filename>.py` without launching the web UI.

---

## 2. Strict Coding & Architecture Rules

### Rule 1: Keep Modules Decoupled & CLI-Runnable
* Every module (`1_rule_extractor.py`, `2_code_graph.py`, `3_code_editor.py`, `4_test_runner.py`, `5_github_pr.py`) MUST include an `if __name__ == "__main__":` block with a working self-test against `sample_repo/`.
* Do NOT merge all logic into a single monolithic script or bury core logic inside Streamlit callbacks in `app.py`. `app.py` must strictly import and orchestrate functions from the 5 backend modules.

### Rule 2: Enforce Structured Outputs Everywhere
* All LLM responses MUST use `pydantic.BaseModel` schemas (via OpenAI `beta.chat.completions.parse` or Google Gemini `response_schema`).
* Never rely on fragile string splitting or regex parsing of free-form LLM markdown responses.

### Rule 3: Knowledge Graph Must Drive Blast-Radius Decisions
* `2_code_graph.py` must use Python's `ast` module and `networkx.DiGraph` to map imports and function calls.
* When `4_test_runner.py` encounters a test failure after patching a direct file, it MUST query `2_code_graph.py` to supply the connected downstream files to `3_code_editor.py` rather than guessing which files exist in the repository.

### Rule 4: Surgical Editing Guardrails
* Prompts in `3_code_editor.py` must explicitly instruct the LLM:
  1. Modify **only** code required to satisfy the provided `MigrationRule` or resolve the provided `pytest` traceback.
  2. Do **not** rename unrelated variables, reformat docstrings, or alter unrelated functions.
  3. Always return a `rule_id_cited` and concise `explanation` for every file modified.

### Rule 5: Safe Subprocess & Sandbox Execution
* All test executions in `4_test_runner.py` must enforce a strict `timeout=30` seconds and capture both `stdout` and `stderr`.
* Where Docker is available, provide a clean wrapper option to execute tests inside an ephemeral container (`docker run --rm --network none`).

---

## 3. Code Style & Error Handling Standards
* **Python Version:** 3.11+ with clear type hints (`list[str]`, `dict[str, Any]`, `Optional[...]`).
* **Readability Over Cleverness:** Write straightforward, well-commented functions with descriptive variable names. Avoid deep metaprogramming or heavy agent frameworks (do **not** introduce LangChain or LlamaIndex; use native LLM SDKs + plain Python loops).
* **Transparent Logging:** Print clear step-by-step status prefixes (`[Stage 1: Extractor]`, `[Stage 2: Knowledge Graph]`, `[Stage 3: Editor]`, `[Stage 4: Verifier]`) so debugging in the terminal is effortless.
* **Environment Variables:** Load API keys (`OPENAI_API_KEY` or `GEMINI_API_KEY`, `GITHUB_TOKEN`) via `python-dotenv` (`os.getenv(...)`). Never hardcode secrets.

---

## 4. Workflow for Incremental Assistance
When asked to implement or debug a file in this repository:
1. Check `PLAN.md` to confirm the exact inputs, outputs, and verification gate for the requested phase.
2. Generate complete, copy-paste-ready code for the specific file requested—avoid leaving `# TODO: implement here` placeholders.
3. End your response with the exact terminal command to run and verify that specific module.