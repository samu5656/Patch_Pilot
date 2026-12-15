# PatchPilot — 5-Phase Execution & Debugging Plan

This plan is structured into **5 modular phases** so each component can be built, executed, and verified independently in the terminal before integrating into the final web interface.

---

## Phase 1: Test Dummy & Changelog Rule Extractor
**Objective:** Build a predictable local test target (`sample_repo/`) and an LLM pipeline that converts unstructured release notes into strict JSON rules.

### Tasks
1. **Create `sample_repo/` (The Test Dummy):**
   * `payment.py`: Defines `process_order_payment(amount)` which calls a simulated deprecated v1 SDK function `charge_card(amount)`.
   * `checkout.py`: Imports `process_order_payment` from `payment.py` and runs a checkout calculation (this creates a 2-hop dependency to test the Knowledge Graph).
   * `test_app.py`: A `pytest` suite testing both `payment.py` and `checkout.py`.
   * `changelog.txt`: Plain-text release notes stating that `charge_card(amount)` is deprecated in v2 and replaced by `create_payment(amount_cents=amount*100, currency="USD")`, returning a dict `{"status": "ok", "id": ...}` instead of a boolean `True`.
2. **Build `1_rule_extractor.py`:**
   * Define a Pydantic schema `MigrationRule` (`rule_id`, `old_symbol`, `new_symbol`, `transformation_logic`, `source_quote`).
   * Write `extract_rules(changelog_text: str) -> list[MigrationRule]` using structured outputs.

### Verification Gate (How to Debug)
* Run `python 1_rule_extractor.py`.
* **Pass Criteria:** Outputs valid JSON containing `old_symbol: "charge_card"` and `new_symbol: "create_payment"` with zero conversational filler text.

---

## Phase 2: AST Dependency Knowledge Graph ("Blast Radius")
**Objective:** Build a deterministic static-analysis module that maps file and function dependencies without using an LLM.

### Tasks
1. **Build `2_code_graph.py`:**
   * Use Python's built-in `ast` module to walk every `.py` file in a target directory.
   * Extract all `Import`, `ImportFrom`, `FunctionDef`, and `Call` nodes.
   * Populate a `networkx.DiGraph` where edges represent `caller -> callee` relationships.
2. **Implement Blast Radius Query:**
   * Write `analyze_impact(repo_path: str, target_symbols: list[str]) -> dict`:
     * `direct_files`: Files directly calling `target_symbols` (e.g., `payment.py`).
     * `downstream_files`: Upstream callers in the graph that depend on `direct_files` (e.g., `checkout.py`).
     * `graph_edges`: List of `(source, target)` tuples for UI visualization.

### Verification Gate (How to Debug)
* Run `python 2_code_graph.py` against `sample_repo/` with `target_symbols=["charge_card"]`.
* **Pass Criteria:** Prints `direct_files: ['payment.py']` and `downstream_files: ['checkout.py']`.

---

## Phase 3: Surgical AI Code Editor
**Objective:** Patch only the flagged files while enforcing strict guardrails against over-refactoring.

### Tasks
1. **Build `3_code_editor.py`:**
   * Define Pydantic output `PatchResult` (`updated_code`, `rule_id_cited`, `explanation`, `lines_changed`).
   * Write `patch_file(file_path: str, rules: list[MigrationRule], error_context: str = None) -> PatchResult`.
   * System prompt strictly forbids modifying unrelated functions, comments, or formatting.
   * Generate a unified `difflib` diff for terminal inspection.

### Verification Gate (How to Debug)
* Run `python 3_code_editor.py` on `sample_repo/payment.py`.
* **Pass Criteria:** `charge_card` is replaced with `create_payment`, `amount` is converted to cents, and no unrelated lines in `payment.py` are altered.

---

## Phase 4: Self-Healing Test Loop & GitHub PR Automation
**Objective:** Verify patches automatically using `pytest` + Knowledge Graph context, then push a verified Pull Request.

### Tasks
1. **Build `4_test_runner.py` (Self-Healing Loop):**
   * Execute `pytest` via `subprocess.run(..., capture_output=True, text=True, timeout=30)`.
   * **Cascading Failure Handling:** When `payment.py` changes its return type from `bool` to `dict`, `checkout.py` (identified via Phase 2's Knowledge Graph) will fail in `pytest`.
   * Loop up to `MAX_RETRIES = 3`: capture `stdout`/`stderr` failure trace, match the failing file against `downstream_files` in the Knowledge Graph, invoke `patch_file()` on that downstream file with the traceback, and re-run `pytest`.
2. **Build `5_github_pr.py`:**
   * Create a new Git branch (`patchpilot/migrate-v2`), commit modified files, push to remote, and open a Pull Request via `PyGithub` or `gh pr create` with a Markdown summary table of edited files, downstream blast-radius checks, and test logs.

### Verification Gate (How to Debug)
* Run the end-to-end CLI pipeline on `sample_repo/`.
* **Pass Criteria:** Attempt 1 patches `payment.py` $\rightarrow$ `pytest` fails in `checkout.py` $\rightarrow$ Agent reads traceback, checks Knowledge Graph, patches `checkout.py` $\rightarrow$ Attempt 2 passes `pytest` with exit code `0`.

---

## Phase 5: Streamlit Dashboard & Demo Polish
**Objective:** Wrap the verified backend pipeline in an intuitive visual interface for live demos.

### Tasks
1. **Build `app.py`:**
   * **Sidebar / Top Inputs:** GitHub Repo URL (or local path toggle) + Changelog URL / raw text box + **"Run PatchPilot"** button.
   * **Live Execution Stepper:** Real-time status updates (`Extracting Rules` $\rightarrow$ `Building Knowledge Graph` $\rightarrow$ `Patching & Running Tests` $\rightarrow$ `PR Ready`).
   * **Knowledge Graph Visualizer:** Render the `NetworkX` graph via Graphviz/PyVis color-coded by status:
     * **Red/Yellow:** Direct API migration target (`payment.py`)
     * **Blue:** Downstream blast-radius file verified/adapted (`checkout.py`)
     * **Gray:** Untouched safe files
   * **Diff & Verification Panel:** Side-by-side Before/After code diff + green **"Verified: All Tests Passing"** badge + clickable GitHub PR link.
2. **Demo Preparation:**
   * Create a public GitHub repo containing `sample_repo/` so live PR creation works in 15 seconds.
   * Record a 60-second screen-capture backup video.

### Verification Gate (How to Debug)
* Run `streamlit run app.py` and execute 3 consecutive end-to-end runs without manual code intervention.