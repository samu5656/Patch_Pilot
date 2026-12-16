# PatchPilot — Autonomous API Migration & Verification CLI

> **"Dependabot with a brain — right in your terminal."**  
> An installable developer CLI tool (`patchpilot`) that reads third-party API changelogs, maps your codebase's blast radius using a Dependency Knowledge Graph, surgically rewrites deprecated code with exact citations, verifies fixes by running your tests in a self-healing loop, and optionally opens a ready-to-merge GitHub Pull Request.

---

## 1. The Problem
Software applications depend on rapidly evolving third-party APIs and SDKs (payments, LLMs, cloud providers, authentication). When an API ships a breaking update (e.g., `v1` $\rightarrow$ `v2`), tools like Dependabot or Renovate **only bump version numbers in dependency files**. They leave actual application code broken, forcing developers to spend hours manually reading migration guides, searching across repositories for deprecated calls, rewriting functions, and checking nothing else broke downstream.

---

## 2. Beginner's Guide: How AI Works Inside PatchPilot
If you are new to building AI tools, here is the most important design rule in PatchPilot: **we do NOT ask the AI to do everything.** AI models are great at reading messy English and rewriting code, while normal Python code is 100% reliable at searching files and running tests. PatchPilot combines both:

| Concept | Plain-English Meaning | How PatchPilot Uses It |
| :--- | :--- | :--- |
| **LLM (Large Language Model)** | An AI model (like Google Gemini or OpenAI GPT) that reads text/code and generates responses. | Only used in **two places**: (1) reading messy changelog text, and (2) rewriting specific broken lines of code. |
| **Structured Output (Pydantic)** | Forcing the AI to answer inside a strict JSON form instead of a chat paragraph. | Instead of *"Sure! Here is what changed..."*, the AI must return fields like `old_symbol`, `new_symbol`, `transformation_logic`, and `source_quote`. |
| **AST (Abstract Syntax Tree)** | Python's built-in way of turning source code into a tree of imports, functions, and function calls (without running the code). | Deterministic Python code (zero AI!) reads every `.py` file to find **exact** lines calling the old API. The AI never has to guess which files to open. |
| **Knowledge Graph** | A map of *"File A calls File B"* relationships built with `networkx`. | If fixing `payment.py` changes its return value, the graph immediately knows `checkout.py` depends on `payment.py` (the **blast radius**). |
| **Self-Healing Agent Loop** | Running real tests (`pytest`), reading the error message if they fail, and feeding that error back to the AI to fix connected files. | Guarantees the tool never leaves broken code behind — it loops until tests pass (or safely rolls back / stops after max retries). |

---

## 3. What Any Developer Can Do With the `patchpilot` CLI

Instead of editing hardcoded scripts, any developer can install PatchPilot once (`pip install patchpilot` or `pip install -e .`) and run it inside **any** local Python project:

| Command | What It Does | Modifies Files? |
| :--- | :--- | :--- |
| `patchpilot init` | Creates `.patchpilot.toml` in the repo (sets test command, ignored folders, LLM provider) and checks that API keys & Git are ready. | Creates `.patchpilot.toml` only |
| `patchpilot scan --changelog <url-or-file>` | **Dry-run preview:** Extracts migration rules from the changelog, builds the Knowledge Graph, and prints direct + downstream affected files. | **No** (Read-only) |
| `patchpilot migrate --changelog <url-or-file>` | **Full pipeline:** Extracts rules $\rightarrow$ finds affected files $\rightarrow$ shows proposed diffs $\rightarrow$ asks confirmation (unless `--yes`) $\rightarrow$ patches $\rightarrow$ runs tests & self-heals. | **Yes** (with `--dry-run` option & Git safety checks) |
| `patchpilot graph --symbol <name>` | Inspects the repository's AST dependency graph and shows everything connected to a symbol or file. | **No** (Read-only) |
| `patchpilot ui` | Launches the optional local Streamlit dashboard for visual graph exploration and demo walkthroughs. | **No** |

### Common CLI Flags for Developers
* `--repo <path>`: Target repository path (defaults to current working directory `.`).
* `--dry-run`: Run AI patching in memory and print unified diffs in the terminal without writing to disk.
* `--yes` / `-y`: Skip interactive confirmation prompts (useful for CI/CD scripts).
* `--test-cmd "<cmd>"`: Override the test command (default: `python -m pytest`, or value from `.patchpilot.toml`).
* `--pr`: After tests pass, create a Git branch, commit changes, and open a GitHub Pull Request.
* `--allow-dirty`: Allow running even if the developer has uncommitted Git changes (blocked by default for safety).

---

## 4. End-to-End Execution Flow (Step by Step)

Here is the exact journey of data from the moment a developer runs `patchpilot migrate --changelog changelog.txt` in their terminal:

```text
+-----------------------------------------------------------------------------+
| STEP 0: CLI ENTRY & SAFETY CHECKS (cli.py + config.py)                      |
| - Reads .patchpilot.toml & .env (API key, test command, excluded folders)   |
| - Checks Git status (warns/stops if working tree is dirty unless --allow)   |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STEP 1: RULE EXTRACTOR (rule_extractor.py)  [Uses AI: Structured Output]    |
| - Input:  Changelog URL, Markdown file, or plain-text notes                 |
| - Action: Fetches URL / reads file -> strips HTML boilerplate -> asks LLM   |
|           to fill a strict Pydantic MigrationRule list                      |
| - Output: list[MigrationRule] saved to .patchpilot/rules.json               |
|           { rule_id, old_symbol, new_symbol, transformation_logic, quote }  |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STEP 2: KNOWLEDGE GRAPH SCANNER (code_graph.py)  [100% Normal Python, No AI]|
| - Input:  Repo files (skipping .git, .venv, node_modules) + target symbols  |
| - Action: Parses each .py file with Python `ast` -> maps imports & calls    |
|           into a NetworkX directed graph (caller -> callee)                 |
| - Output: ImpactReport                                                      |
|           1. direct_files:     files calling old_symbol (e.g. payment.py)   |
|           2. downstream_files: files importing/calling direct_files         |
|           3. test_files:       test files covering affected modules         |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STEP 3: SURGICAL AI CODE EDITOR (code_editor.py)  [Uses AI: Code Rewrite]   |
| - Input:  ONLY direct_files + MigrationRule list (never the whole repo!)    |
| - Action: Sends file content + rules to LLM -> validates returned Python    |
|           with `ast.parse()` -> generates colored diff preview              |
| - Safety: Shows diff in terminal; asks developer confirmation (or --dry-run)|
| - Output: Updated files written to disk (with rollback snapshot kept)       |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STEP 4: VERIFICATION & SELF-HEALING LOOP (test_runner.py)  [Code + AI Loop] |
| - Action: Runs test suite (e.g. `pytest`) via subprocess (or Docker)        |
| - IF EXIT CODE == 0 -> All tests green! Proceed to Step 5                   |
| - IF EXIT CODE != 0 ->                                                      |
|     1. Capture pytest stderr/traceback                                      |
|     2. Find which file crashed (match against Knowledge Graph downstream)   |
|     3. Call code_editor.patch_file(downstream_file, rules, traceback)       |
|     4. Re-run tests (Max 3 retries; rolls back cleanly if still failing)    |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STEP 5: GIT SUMMARY & OPTIONAL GITHUB PR (git_pr.py)  [100% Normal Python]  |
| - Default (local dev): Prints summary table (files changed, citations,      |
|   tests passed) and leaves clean diff ready for developer review            |
| - With `--pr`: Creates branch `patchpilot/migrate-<id>`, commits patches,   |
|   pushes to origin, and opens a GitHub PR with citations & test logs        |
+-----------------------------------------------------------------------------+
```

---

## 5. What Will Be Implemented & How (Module by Module)

### 1. Shared Data Contracts (`src/patchpilot/models.py`)
* **What it is:** The "glue" file holding Pydantic data classes passed between every stage.
* **Why it matters:** Every module speaks the exact same language (and two developers can work in parallel without breaking each other's code).
* **Key Models:**
  * `MigrationRule`: `rule_id`, `old_symbol`, `new_symbol`, `transformation_logic`, `source_quote`
  * `ImpactReport`: `direct_files`, `downstream_files`, `test_files`, `graph_edges`, `symbol_locations`
  * `PatchResult`: `file_path`, `original_code`, `updated_code`, `unified_diff`, `rule_ids_cited`, `explanation`
  * `TestResult`: `passed`, `exit_code`, `stdout`, `stderr`, `failing_files`
  * `ProjectConfig`: `llm_provider`, `model_name`, `test_command`, `exclude_dirs`, `max_retries`, `sandbox_mode`

### 2. Configuration & LLM Client (`src/patchpilot/config.py`, `src/patchpilot/llm_client.py`)
* **How Config Works:** Reads `.patchpilot.toml` from the target repo (falling back to sensible defaults) and loads secrets (`GEMINI_API_KEY` / `OPENAI_API_KEY`, `GITHUB_TOKEN`) from environment variables or `.env`. Also enforces **Git safety checks** before modifying code.
* **How LLM Client Works:** A single lightweight wrapper around Google Gemini / OpenAI SDKs providing one main function: `generate_structured(system_prompt, user_prompt, response_schema)`. Because it uses **Structured Outputs**, the AI is forced to return valid JSON matching a Pydantic model—eliminating parsing crashes.

### 3. Stage 1 — Rule Extractor (`src/patchpilot/rule_extractor.py`)
* **Input:** A local file path (`changelog.txt` / `MIGRATION.md`), raw text, or a web URL (`https://...`).
* **How it works:**
  1. If input is a URL, fetches HTML with `httpx` and strips navigation/scripts using `beautifulsoup4` to get clean text.
  2. Sends the cleaned changelog text to `llm_client.generate_structured(...)` asking for a `RuleSet` (`list[MigrationRule]`).
  3. Saves rules to `.patchpilot/rules.json` so the developer can inspect or edit them before patching.

### 4. Stage 2 — AST Knowledge Graph (`src/patchpilot/code_graph.py`)
* **Input:** Target repository path + `target_symbols` (extracted from `MigrationRule.old_symbol`).
* **How it works (No AI used):**
  1. Walks the repo using `pathlib`, skipping ignored directories (`.git`, `.venv`, `venv`, `__pycache__`, `node_modules`).
  2. Parses each `.py` file with Python's built-in `ast.parse()`.
  3. Visits `Import`, `ImportFrom`, `FunctionDef`, `ClassDef`, and `Call` (including attribute calls like `sdk.charge_card()`) nodes.
  4. Resolves local module imports (e.g., `checkout.py` importing `payment.py`) and adds directed edges `caller -> callee` in a `networkx.DiGraph`.
  5. Queries the graph backwards (ancestors of direct targets) to separate:
     * **Direct Targets:** Files calling `old_symbol`.
     * **Downstream Blast Radius:** Files that import or call the Direct Targets.
     * **Test Files:** Files matching `test_*.py` / `*_test.py` so the CLI knows what tests cover the change.

### 5. Stage 3 — Surgical AI Code Editor (`src/patchpilot/code_editor.py`)
* **Input:** One target file + relevant `list[MigrationRule]` + optional `error_context` (from a failed test run).
* **How it works:**
  1. Builds a strict prompt instructing the AI: *"Only update code required by these rules or traceback. Do NOT rename variables, reformat unrelated code, or remove existing comments."*
  2. Calls `llm_client.generate_structured(..., PatchResult)`.
  3. **Syntax Gate:** Immediately runs `ast.parse(result.updated_code)` in Python. If the AI produced invalid Python syntax, it retries or rejects before touching disk.
  4. Computes a unified diff with Python's `difflib.unified_diff` for terminal preview and rollback support.

### 6. Stage 4 — Test Runner & Self-Healing Loop (`src/patchpilot/test_runner.py`)
* **Input:** Repo path, `ImpactReport`, `list[MigrationRule]`, `test_command`, and a patch callback.
* **How it works:**
  1. Runs the repo's test command (default: `sys.executable -m pytest`) via `subprocess.run(..., timeout=60)` (or inside Docker `--network none` if `--sandbox docker` is enabled).
  2. If exit code is `0`: returns success!
  3. If non-zero: parses file paths from the pytest traceback, checks which failing files are in `ImpactReport.downstream_files` (or `direct_files`), calls `code_editor.patch_file()` with the traceback as `error_context`, writes the fix, and re-runs tests.
  4. Repeats up to `max_retries` (default `3`). If tests still fail after 3 tries, restores original file contents (unless `--keep-failed` is passed) and exits with a clear error report.

### 7. Stage 5 — Git & GitHub PR Automation (`src/patchpilot/git_pr.py`) & CLI (`src/patchpilot/cli.py`)
* **CLI (`cli.py`):** Built with `typer` + `rich` (colored terminal tables, spinners, syntax-highlighted diffs, interactive confirmations).
* **Git/PR (`git_pr.py`):** Uses `git` subprocess commands for local branching/commits, and `gh` CLI or `PyGithub` only when the developer passes `--pr`.
* **Optional UI (`ui/app.py`):** Launched via `patchpilot ui`; wraps the same Python backend modules in a Streamlit visual dashboard (Knowledge Graph color-coded by Direct / Downstream / Untouched + side-by-side diffs).

---

## 6. Repository Structure

```text
PatchPilot/
├── pyproject.toml                  # Package metadata, dependencies, `patchpilot` CLI entry point
├── .env.example                    # Template for GEMINI_API_KEY / OPENAI_API_KEY / GITHUB_TOKEN
├── README.md                       # Quickstart & CLI usage documentation
├── project_architecture_overview.md
├── 5_phase_implementation_plan.md
├── src/
│   └── patchpilot/
│       ├── __init__.py
│       ├── models.py               # Shared Pydantic schemas (frozen contract between modules)
│       ├── protocols.py            # Lightweight interfaces so modules can be tested with mocks
│       ├── config.py               # .patchpilot.toml + .env loader + Git safety checks
│       ├── llm_client.py           # Unified Gemini/OpenAI structured output wrapper
│       ├── rule_extractor.py       # Stage 1: URL/file changelog -> list[MigrationRule]
│       ├── code_graph.py           # Stage 2: Python AST + NetworkX Knowledge Graph
│       ├── code_editor.py          # Stage 3: Constrained LLM patcher + ast.parse + difflib
│       ├── test_runner.py          # Stage 4: Subprocess/Docker pytest runner + self-healing loop
│       ├── git_pr.py               # Stage 5: Git branch/commit + optional GitHub PR creator
│       ├── cli.py                  # Typer + Rich CLI (`init`, `scan`, `migrate`, `graph`, `ui`)
│       └── ui/
│           └── app.py              # Optional Streamlit dashboard (`patchpilot ui`)
├── tests/                          # Automated unit & integration tests for PatchPilot itself
│   ├── test_rule_extractor.py
│   ├── test_code_graph.py
│   ├── test_code_editor.py
│   ├── test_test_runner.py
│   └── test_cli.py
└── sample_repo/                    # Built-in dummy project for testing v1 -> v2 migrations
    ├── payment.py                  # Direct target calling deprecated v1 API
    ├── checkout.py                 # Downstream dependent file (tests 2-hop Knowledge Graph)
    ├── test_app.py                 # Pytest suite verifying end-to-end behavior
    └── changelog.txt               # Sample v1 -> v2 breaking change notes
```

---

## 7. Tech Stack
* **Language & Packaging:** Python 3.11+, `pyproject.toml` (`setuptools` / `hatchling`), installable with `pip install -e .`
* **CLI & Terminal UI:** `typer` (subcommands & flags) + `rich` (progress spinners, tables, colored diffs)
* **LLM & Structured Outputs:** `google-genai` (Gemini) and/or `openai` + `pydantic` v2
* **Changelog Fetching:** `httpx` + `beautifulsoup4`
* **Static Analysis & Knowledge Graph:** Python built-in `ast` module + `networkx`
* **Testing & Sandboxing:** `pytest`, `subprocess`, optional Docker (`--network none`)
* **GitHub Integration (Optional `--pr`):** `git` CLI + `PyGithub` / `gh` CLI
* **Optional Web Dashboard (`patchpilot ui`):** `streamlit` + `pyvis` / `graphviz`
