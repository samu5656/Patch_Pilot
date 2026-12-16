# PatchPilot

PatchPilot helps migrate Python code after a dependency changes its API. It extracts
migration rules from release notes, finds affected files, prepares focused edits, and
uses the project's tests to check the result.

## Install

Python 3.11 or newer is required. From the repository root, create and activate a
virtual environment, then install PatchPilot and the optional Streamlit dashboard:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[ui]"
```

On macOS or Linux, activate with `source .venv/bin/activate` instead.

## Configure an LLM provider

Copy `.env.example` to `.env` and replace the example value for the provider you use
with a real API key. Do not commit `.env` or share its contents. Gemini is the default;
OpenAI can be selected during initialization.

```powershell
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY or OPENAI_API_KEY to a real key.
```

Initialize a target repository to create its `.patchpilot.toml` settings file:

```powershell
patchpilot init --repo C:\path\to\your\python-project
```

## Preview a migration

Use `scan` to extract rules and inspect the direct and downstream files without
patching source code:

```powershell
patchpilot scan --repo C:\path\to\your\python-project --changelog .\release-notes.md
```

Use `migrate --dry-run` to preview proposed diffs. This does not apply code edits:

```powershell
patchpilot migrate --repo C:\path\to\your\python-project --changelog .\release-notes.md --dry-run
```

After reviewing the preview, run the migration with confirmation:

```powershell
patchpilot migrate --repo C:\path\to\your\python-project --changelog .\release-notes.md
```

The migration editor handles one file per request, applying only the relevant part of
each shared migration rule to that file. The verifier runs the configured test command
and can patch connected downstream files when tests expose return-value or call-site
changes. Failed verification triggers rollback of migration edits.

## Dashboard

Launch the optional visual dashboard with:

```powershell
patchpilot ui
```

It displays extracted rules, a color-coded dependency graph, before-and-after previews,
and test results. The dashboard keeps preview and file application as separate actions.

## Sample project

The repository includes `sample_repo/` and `sample_repo/changelog.txt` for local
experimentation. To inspect the graph without calling an LLM:

```powershell
patchpilot graph --repo .\sample_repo --symbol charge_card
```

LLM-backed commands require a working provider API key and an internet connection.
