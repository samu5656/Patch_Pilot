# PatchPilot — Autonomous API Migration & Verification Agent

> **"Dependabot with a brain"** — An autonomous background engineer that reads API changelogs, maps codebase blast radius via a Dependency Knowledge Graph, rewrites deprecated code with exact citations, verifies fixes via sandboxed tests, and opens ready-to-merge Pull Requests.

---

## 1. The Problem
Software applications depend on rapidly evolving third-party APIs and SDKs (payments, LLMs, cloud providers, authentication). When an API ships a breaking update (e.g., `v1` $\rightarrow$ `v2`), existing tools like Dependabot or Renovate **only bump version numbers in dependency files**. They leave actual application code broken, forcing developers to spend hours manually reading migration guides, searching across repositories for deprecated calls, rewriting functions, and verifying nothing else broke downstream.

## 2. What PatchPilot Does
PatchPilot automates the entire end-to-end migration lifecycle:
1. **Ingests Release Notes:** Parses raw API changelogs or migration guides into structured, machine-readable migration rules.
2. **Maps Blast Radius (Knowledge Graph):** Builds an Abstract Syntax Tree (AST) dependency graph of the repository to identify both **direct** files calling deprecated APIs and **downstream** files that depend on them.
3. **Surgically Patches Code:** Uses an LLM constrained by strict rules to rewrite only the affected lines while attaching exact changelog citations.
4. **Verifies & Self-Heals:** Executes the repository's test suite (`pytest` / `npm test`) in an isolated sandbox. If a patch breaks a downstream file, the agent reads the error trace and fixes connected files automatically.
5. **Opens a Verified Pull Request:** Pushes the verified branch to GitHub with a human-readable audit report, diff summary, and a green test-verification badge.

---

## 3. End-to-End System Architecture

```text
+-----------------------------------------------------------------------------+
|                            USER / TRIGGER INPUT                             |
|        [ GitHub Repository URL ]   +   [ API Changelog URL / Text ]         |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STAGE 1: RULE EXTRACTOR (1_rule_extractor.py)                               |
| - Strips HTML boilerplate to clean Markdown                                 |
| - LLM + Pydantic Structured Outputs extracts JSON rules:                    |
|   { old_pattern, new_pattern, migration_instructions, exact_quote }         |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STAGE 2: KNOWLEDGE GRAPH & BLAST RADIUS SCANNER (2_code_graph.py)           |
| - Deterministic Python AST + NetworkX directed graph (no LLM hallucination) |
| - Nodes: Files & Functions | Edges: Imports & Function Calls                |
| - Outputs:                                                                  |
|     1. Direct Targets (files calling deprecated API)                        |
|     2. Downstream Blast Radius (files depending on Direct Targets)          |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STAGE 3: SURGICAL AI CODE EDITOR (3_code_editor.py)                         |
| - Receives ONLY Direct Target files + Stage 1 JSON rules (prevents bloat)   |
| - Rewrites deprecated calls & returns updated code + rule citation          |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STAGE 4: SANDBOXED VERIFICATION & SELF-HEALING LOOP (4_test_runner.py)      |
| - Runs test suite (pytest) inside isolated environment                      |
| - IF EXIT CODE == 0 -> Proceed to Stage 5                                   |
| - IF EXIT CODE != 0 -> Capture stderr + inspect Knowledge Graph downstream  |
|                        nodes -> Feed back to Stage 3 (Max 3 retries)        |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STAGE 5: GITHUB PR & STREAMLIT DASHBOARD (5_github_pr.py & app.py)          |
| - Creates branch, commits verified diff, opens GitHub PR with citations     |
| - Visualizes Knowledge Graph (Edited vs. Downstream Checked) & Diffs in UI  |
+-----------------------------------------------------------------------------+
```

---

## 4. Core Technical Innovations

### A. Two-Stage Retrieval (Preventing Context Overflow)
Dumping an entire repository into an LLM prompt hits token limits, inflates API costs, and causes hallucinations. PatchPilot first uses deterministic Python AST parsing to locate exact function call sites, ensuring the LLM only reads the specific files requiring migration.

### B. Dependency Knowledge Graph ("Blast Radius" Protection)
Fixing a function in `payment.py` (e.g., changing dollar inputs to cents) can silently break `checkout.py` which calls it. PatchPilot builds a directed graph (`NetworkX`) mapping `caller -> callee` relationships across the repository:
* **Direct Nodes (Yellow):** Files directly invoking the deprecated API.
* **Downstream Nodes (Blue):** Files importing or calling the Direct Nodes.
If tests fail after patching a Direct Node, the self-healing agent explicitly inspects Downstream Nodes in the graph to resolve cascading contract mismatches.

### C. Test-Driven Self-Healing Loop
Code generation without execution is unreliable. PatchPilot wires test execution directly into the agent loop. The agent cannot open a Pull Request until the test suite exits with status code `0`, guaranteeing syntactic and behavioral correctness.

---

## 5. Repository Structure

```text
patchpilot/
├── README.md                 # System architecture and project overview
├── PLAN.md                   # 5-Phase development and debugging roadmap
├── AGENTS.md                 # Rules and instructions for AI coding assistants
├── requirements.txt          # Python dependencies
├── sample_repo/              # Local test dummy app (v1 -> v2 migration target)
│   ├── payment.py            # Direct target calling deprecated v1 API
│   ├── checkout.py           # Downstream dependent file (tests Knowledge Graph)
│   ├── test_app.py           # Pytest suite verifying end-to-end behavior
│   └── changelog.txt         # Sample v1 -> v2 breaking change notes
├── 1_rule_extractor.py       # Stage 1: Changelog -> Structured JSON rules
├── 2_code_graph.py           # Stage 2: AST + NetworkX Knowledge Graph builder
├── 3_code_editor.py          # Stage 3: Constrained LLM file patcher
├── 4_test_runner.py          # Stage 4: Subprocess/Docker test & self-heal loop
├── 5_github_pr.py            # Stage 5: Git automation & GitHub PR creator
└── app.py                    # Interactive Streamlit dashboard & graph visualizer
```

---

## 6. Tech Stack
* **Language:** Python 3.11+
* **LLM & Structured Outputs:** OpenAI / Google Gemini SDK + `pydantic`
* **Static Analysis & Knowledge Graph:** Python built-in `ast` module + `networkx`
* **Testing & Sandboxing:** `pytest`, `subprocess`, Docker (`--network none`)
* **GitHub Integration:** `PyGithub` / GitHub CLI (`gh`)
* **Frontend & Graph Visualization:** `streamlit` + `graphviz` / `pyvis`