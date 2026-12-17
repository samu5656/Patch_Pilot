"""Layer 4: Systematic migration benchmark suite and evaluation metrics."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from patchpilot.code_editor import patch_file
from patchpilot.code_graph import analyze_impact
from patchpilot.llm_client import LLMUsageStats, track_llm_usage
from patchpilot.models import (
    ImpactReport,
    MigrationRule,
    PatchResult,
    ProjectConfig,
    TestResult,
)
from patchpilot.protocols import ImpactAnalyzerFn, PatchFileFn, RuleExtractorFn
from patchpilot.repo_resolver import cleanup_temp_dir
from patchpilot.rule_extractor import extract_rules
from patchpilot.test_runner import run_and_heal


class BlastRadiusMetrics(BaseModel):
    """Precision, recall, and F1 comparing predicted vs. expected impact files."""

    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    predicted_files: list[str] = Field(default_factory=list)
    expected_files: list[str] = Field(default_factory=list)
    missing_files: list[str] = Field(default_factory=list)
    extra_files: list[str] = Field(default_factory=list)


class BenchmarkCase(BaseModel):
    """Definition of one reproducible API-migration benchmark task."""

    case_id: str
    title: str
    description: str
    changelog: str
    files: dict[str, str]
    expected_direct_files: list[str] = Field(default_factory=list)
    expected_downstream_files: list[str] = Field(default_factory=list)
    expected_test_files: list[str] = Field(default_factory=list)
    simulated_rules: list[MigrationRule] = Field(default_factory=list)
    simulated_patches: dict[str, str] = Field(default_factory=dict)


class BenchmarkCaseResult(BaseModel):
    """Measured outcome and telemetry for one benchmark case."""

    case_id: str
    title: str
    passed: bool
    error: str = ""
    rules_extracted: int = 0
    direct_patched_files: int = 0
    healed_files: int = 0
    blast_radius: BlastRadiusMetrics = Field(default_factory=BlastRadiusMetrics)
    duration_seconds: float = 0.0
    llm_usage: LLMUsageStats = Field(default_factory=LLMUsageStats)


class BenchmarkSummary(BaseModel):
    """Aggregate scorecard across a full benchmark suite run."""

    timestamp: str
    provider: str
    model_name: str
    mode: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_blast_radius_precision: float
    avg_blast_radius_recall: float
    avg_blast_radius_f1: float
    total_llm_calls: int
    total_tokens: int
    total_duration_seconds: float
    avg_latency_seconds: float
    total_cost_usd: float
    results: list[BenchmarkCaseResult] = Field(default_factory=list)


def compute_blast_radius_metrics(
    impact: ImpactReport,
    expected_direct: list[str],
    expected_downstream: list[str],
    expected_tests: list[str] | None = None,
) -> BlastRadiusMetrics:
    """Compute precision, recall, and F1 over predicted vs. expected blast radius."""
    predicted_set = set(impact.direct_files) | set(impact.downstream_files)
    expected_set = set(expected_direct) | set(expected_downstream)
    if expected_tests:
        predicted_set |= set(impact.test_files)
        expected_set |= set(expected_tests)

    if not predicted_set and not expected_set:
        return BlastRadiusMetrics(precision=1.0, recall=1.0, f1=1.0)

    true_positives = len(predicted_set & expected_set)
    precision = true_positives / len(predicted_set) if predicted_set else 0.0
    recall = true_positives / len(expected_set) if expected_set else 1.0
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return BlastRadiusMetrics(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        predicted_files=sorted(predicted_set),
        expected_files=sorted(expected_set),
        missing_files=sorted(expected_set - predicted_set),
        extra_files=sorted(predicted_set - expected_set),
    )


def builtin_benchmark_cases() -> list[BenchmarkCase]:
    """Return the built-in PatchPilot migration benchmark suite."""
    sample_payment_files = {
        "fake_sdk.py": (
            "from __future__ import annotations\n\n"
            "def create_payment(*, amount_cents: int, currency: str = 'USD') -> dict[str, object]:\n"
            "    if amount_cents <= 0:\n"
            "        raise ValueError('amount_cents must be positive')\n"
            "    return {'status': 'ok', 'amount_cents': amount_cents, 'currency': currency}\n"
        ),
        "payment.py": (
            "from __future__ import annotations\n\n"
            "from fake_sdk import charge_card\n\n\n"
            "def process_order_payment(amount: float) -> bool:\n"
            "    return charge_card(amount)\n"
        ),
        "checkout.py": (
            "from __future__ import annotations\n\n"
            "from payment import process_order_payment\n\n\n"
            "def calculate_order_total(unit_price: float, quantity: int) -> float:\n"
            "    return round(unit_price * quantity, 2)\n\n\n"
            "def complete_checkout(unit_price: float, quantity: int) -> str:\n"
            "    total = calculate_order_total(unit_price, quantity)\n"
            "    payment_ok = process_order_payment(total)\n"
            "    if payment_ok is True:\n"
            "        return f'PAID:{total:.2f}'\n"
            "    raise RuntimeError(f'Payment failed: unexpected response {payment_ok!r}')\n"
        ),
        "test_app.py": (
            "from __future__ import annotations\n\n"
            "from checkout import calculate_order_total, complete_checkout\n"
            "from payment import process_order_payment\n\n\n"
            "def test_process_order_payment_succeeds() -> None:\n"
            "    res = process_order_payment(25.50)\n"
            "    assert isinstance(res, dict)\n"
            "    assert res.get('status') == 'ok'\n\n\n"
            "def test_calculate_order_total() -> None:\n"
            "    assert calculate_order_total(10.0, 2) == 20.0\n\n\n"
            "def test_complete_checkout_succeeds() -> None:\n"
            "    assert complete_checkout(10.0, 2) == 'PAID:20.00'\n"
        ),
    }

    openai_v1_files = {
        "openai_sdk.py": (
            "from __future__ import annotations\n"
            "from dataclasses import dataclass\n\n"
            "@dataclass\n"
            "class _Message:\n"
            "    content: str\n\n"
            "@dataclass\n"
            "class _Choice:\n"
            "    message: _Message\n\n"
            "@dataclass\n"
            "class _Response:\n"
            "    choices: list[_Choice]\n\n"
            "class _Completions:\n"
            "    def create(self, *, model: str, messages: list[dict[str, str]]) -> _Response:\n"
            "        last = messages[-1]['content'] if messages else ''\n"
            "        return _Response(choices=[_Choice(message=_Message(content=f'{model}:{last}'))])\n\n"
            "class _Chat:\n"
            "    def __init__(self) -> None:\n"
            "        self.completions = _Completions()\n\n"
            "class OpenAI:\n"
            "    def __init__(self, api_key: str = '') -> None:\n"
            "        self.chat = _Chat()\n"
        ),
        "llm_service.py": (
            "from __future__ import annotations\n\n"
            "from openai_sdk import ChatCompletion\n\n\n"
            "def ask_assistant(prompt: str):\n"
            "    return ChatCompletion.create(\n"
            "        model='gpt-4o-mini',\n"
            "        messages=[{'role': 'user', 'content': prompt}],\n"
            "    )\n"
        ),
        "assistant.py": (
            "from __future__ import annotations\n\n"
            "from llm_service import ask_assistant\n\n\n"
            "def run_reply(prompt: str) -> str:\n"
            "    response = ask_assistant(prompt)\n"
            "    return response['choices'][0]['message']['content']\n"
        ),
        "test_assistant.py": (
            "from __future__ import annotations\n\n"
            "from assistant import run_reply\n\n\n"
            "def test_run_reply_returns_model_content() -> None:\n"
            "    assert run_reply('hello') == 'gpt-4o-mini:hello'\n"
        ),
    }

    pydantic_v2_files = {
        "model_kit.py": (
            "from __future__ import annotations\n\n"
            "class BaseModel:\n"
            "    def __init__(self, **data) -> None:\n"
            "        for k, v in data.items():\n"
            "            setattr(self, k, v)\n\n"
            "    @classmethod\n"
            "    def model_validate(cls, payload: dict) -> 'BaseModel':\n"
            "        if not isinstance(payload, dict):\n"
            "            raise TypeError('payload must be dict')\n"
            "        return cls(**payload)\n\n"
            "    def model_dump(self) -> dict:\n"
            "        return dict(self.__dict__)\n"
        ),
        "schemas.py": (
            "from __future__ import annotations\n\n"
            "from model_kit import BaseModel\n\n\n"
            "class OrderSchema(BaseModel):\n"
            "    order_id: str\n"
            "    amount: float\n\n\n"
            "def load_order(payload: dict) -> OrderSchema:\n"
            "    return OrderSchema.parse_obj(payload)\n"
        ),
        "service.py": (
            "from __future__ import annotations\n\n"
            "from schemas import load_order\n\n\n"
            "def serialize_order(payload: dict) -> dict:\n"
            "    model = load_order(payload)\n"
            "    return model.dict()\n"
        ),
        "test_schemas.py": (
            "from __future__ import annotations\n\n"
            "from service import serialize_order\n\n\n"
            "def test_serialize_order_v2() -> None:\n"
            "    out = serialize_order({'order_id': 'A1', 'amount': 42.5})\n"
            "    assert out == {'order_id': 'A1', 'amount': 42.5}\n"
        ),
    }

    return [
        BenchmarkCase(
            case_id="sample-payment-v2",
            title="Payment SDK v1 -> v2",
            description="Migrate charge_card(float) -> create_payment(amount_cents, currency) and bool -> dict status return.",
            changelog=(
                "Breaking Change in fake_sdk v2.0.0:\n"
                "- `charge_card(amount)` has been removed.\n"
                "- Replace calls with `create_payment(amount_cents=int(round(amount * 100)), currency='USD')`.\n"
                "- `create_payment` returns a dict `{'status': 'ok', ...}` instead of `bool`. Update callers checking `is True` to check `result.get('status') == 'ok'`.\n"
            ),
            files=sample_payment_files,
            expected_direct_files=["payment.py"],
            expected_downstream_files=["checkout.py"],
            expected_test_files=["test_app.py"],
            simulated_rules=[
                MigrationRule(
                    rule_id="RULE-001",
                    old_symbol="charge_card",
                    new_symbol="create_payment",
                    transformation_logic=(
                        "Import `create_payment`, call `create_payment(amount_cents=int(round(amount * 100)), currency='USD')`, "
                        "and update callers expecting `bool` to inspect `result.get('status') == 'ok'`."
                    ),
                    source_quote="charge_card(amount) has been removed",
                )
            ],
            simulated_patches={
                "payment.py": (
                    "from __future__ import annotations\n\n"
                    "from fake_sdk import create_payment\n\n\n"
                    "def process_order_payment(amount: float) -> dict[str, object]:\n"
                    "    return create_payment(amount_cents=int(round(amount * 100)), currency='USD')\n"
                ),
                "checkout.py": (
                    "from __future__ import annotations\n\n"
                    "from payment import process_order_payment\n\n\n"
                    "def calculate_order_total(unit_price: float, quantity: int) -> float:\n"
                    "    return round(unit_price * quantity, 2)\n\n\n"
                    "def complete_checkout(unit_price: float, quantity: int) -> str:\n"
                    "    total = calculate_order_total(unit_price, quantity)\n"
                    "    payment_ok = process_order_payment(total)\n"
                    "    if isinstance(payment_ok, dict) and payment_ok.get('status') == 'ok':\n"
                    "        return f'PAID:{total:.2f}'\n"
                    "    return 'FAILED'\n"
                ),
            },
        ),
        BenchmarkCase(
            case_id="openai-v0-to-v1",
            title="OpenAI-style v0 -> v1 Client",
            description="Migrate ChatCompletion.create to OpenAI().chat.completions.create and dict indexing to object attributes.",
            changelog=(
                "Breaking Changes in openai_sdk v1.0.0:\n"
                "- `ChatCompletion.create(...)` was removed. Instantiate `client = OpenAI()` and call `client.chat.completions.create(...)`.\n"
                "- Responses are now typed objects instead of dicts. Replace `response['choices'][0]['message']['content']` with `response.choices[0].message.content`.\n"
            ),
            files=openai_v1_files,
            expected_direct_files=["llm_service.py"],
            expected_downstream_files=["assistant.py"],
            expected_test_files=["test_assistant.py"],
            simulated_rules=[
                MigrationRule(
                    rule_id="RULE-001",
                    old_symbol="ChatCompletion.create",
                    new_symbol="OpenAI().chat.completions.create",
                    transformation_logic=(
                        "Replace `from openai_sdk import ChatCompletion` and `ChatCompletion.create(...)` with "
                        "`from openai_sdk import OpenAI` and `OpenAI().chat.completions.create(...)`. "
                        "Downstream consumers must access `response.choices[0].message.content` instead of dict subscripting."
                    ),
                    source_quote="ChatCompletion.create(...) was removed",
                )
            ],
            simulated_patches={
                "llm_service.py": (
                    "from __future__ import annotations\n\n"
                    "from openai_sdk import OpenAI\n\n\n"
                    "def ask_assistant(prompt: str):\n"
                    "    client = OpenAI()\n"
                    "    return client.chat.completions.create(\n"
                    "        model='gpt-4o-mini',\n"
                    "        messages=[{'role': 'user', 'content': prompt}],\n"
                    "    )\n"
                ),
                "assistant.py": (
                    "from __future__ import annotations\n\n"
                    "from llm_service import ask_assistant\n\n\n"
                    "def run_reply(prompt: str) -> str:\n"
                    "    response = ask_assistant(prompt)\n"
                    "    return response.choices[0].message.content\n"
                ),
            },
        ),
        BenchmarkCase(
            case_id="pydantic-v1-to-v2",
            title="Pydantic-style v1 -> v2 Models",
            description="Migrate BaseModel.parse_obj() -> model_validate() and downstream .dict() -> .model_dump().",
            changelog=(
                "Breaking Changes in model_kit v2.0.0:\n"
                "- `parse_obj(payload)` was removed; call `model_validate(payload)` instead.\n"
                "- `.dict()` on model instances was removed; callers must call `.model_dump()` instead.\n"
            ),
            files=pydantic_v2_files,
            expected_direct_files=["schemas.py"],
            expected_downstream_files=["service.py"],
            expected_test_files=["test_schemas.py"],
            simulated_rules=[
                MigrationRule(
                    rule_id="RULE-001",
                    old_symbol="parse_obj",
                    new_symbol="model_validate",
                    transformation_logic=(
                        "Replace `.parse_obj(payload)` with `.model_validate(payload)`, "
                        "and update callers calling `.dict()` on returned models to `.model_dump()`."
                    ),
                    source_quote="parse_obj(payload) was removed",
                )
            ],
            simulated_patches={
                "schemas.py": (
                    "from __future__ import annotations\n\n"
                    "from model_kit import BaseModel\n\n\n"
                    "class OrderSchema(BaseModel):\n"
                    "    order_id: str\n"
                    "    amount: float\n\n\n"
                    "def load_order(payload: dict) -> OrderSchema:\n"
                    "    return OrderSchema.model_validate(payload)\n"
                ),
                "service.py": (
                    "from __future__ import annotations\n\n"
                    "from schemas import load_order\n\n\n"
                    "def serialize_order(payload: dict) -> dict:\n"
                    "    model = load_order(payload)\n"
                    "    return model.model_dump()\n"
                ),
            },
        ),
    ]


def load_custom_benchmark_cases(suite_path: str | Path) -> list[BenchmarkCase]:
    """Load additional benchmark cases from a JSON file."""
    path = Path(suite_path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("cases", [])
    return [BenchmarkCase.model_validate(item) for item in raw]


def _init_git_repo(repo_dir: Path) -> None:
    """Initialize a clean Git repo inside a benchmark workspace."""
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "bench@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Bench"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "v1"], cwd=repo_dir, check=True, capture_output=True)


def run_benchmark_case(
    case: BenchmarkCase,
    *,
    config: ProjectConfig | None = None,
    simulate: bool = False,
    extract_fn: RuleExtractorFn | None = None,
    analyze_fn: ImpactAnalyzerFn = analyze_impact,
    patch_fn: PatchFileFn | None = None,
) -> BenchmarkCaseResult:
    """Execute one benchmark case inside an isolated temporary workspace."""
    cfg = config or ProjectConfig()
    temp_root = Path(tempfile.mkdtemp(prefix=f"patchpilot_bench_{case.case_id}_"))
    repo_dir = temp_root / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    try:
        for rel_path, content in case.files.items():
            dest = repo_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        if simulate:
            active_extract: RuleExtractorFn = lambda _src, config=None: list(case.simulated_rules)

            def active_patch(
                file_path: str,
                rules: list[MigrationRule],
                error_context: str | None = None,
                config: ProjectConfig | None = None,
            ) -> PatchResult:
                fp = Path(file_path)
                rel = fp.resolve().relative_to(repo_dir.resolve()).as_posix()
                orig = fp.read_text(encoding="utf-8")
                is_downstream_or_needed = (
                    rel in case.expected_direct_files or bool(error_context)
                )
                updated = (
                    case.simulated_patches.get(rel, orig)
                    if is_downstream_or_needed
                    else orig
                )
                return PatchResult(
                    file_path=file_path,
                    original_code=orig,
                    updated_code=updated,
                    rule_ids_cited=[r.rule_id for r in rules],
                    explanation=f"Simulated migration patch for {rel}.",
                )
        else:
            active_extract = extract_fn or extract_rules
            active_patch = patch_fn or patch_file

        with track_llm_usage() as usage:
            rules = active_extract(case.changelog, config=cfg)
            impact = analyze_fn(
                str(repo_dir),
                target_symbols=[r.old_symbol for r in rules],
                exclude_dirs=cfg.exclude_dirs,
            )
            blast_metrics = compute_blast_radius_metrics(
                impact,
                case.expected_direct_files,
                case.expected_downstream_files,
                case.expected_test_files,
            )

            direct_patches: list[PatchResult] = []
            for rel_file in impact.direct_files:
                target_file = repo_dir / rel_file
                patch = active_patch(
                    str(target_file), rules, error_context=None, config=cfg
                )
                target_file.write_text(patch.updated_code, encoding="utf-8")
                direct_patches.append(patch)

            def _patch_for_heal(
                file_path: str,
                patch_rules: list[MigrationRule],
                error_context: str | None = None,
            ) -> PatchResult:
                return active_patch(
                    file_path,
                    patch_rules,
                    error_context=error_context,
                    config=cfg,
                )

            test_result, healed_patches = run_and_heal(
                repo_path=str(repo_dir),
                impact=impact,
                rules=rules,
                patch_fn=_patch_for_heal,
                max_retries=cfg.max_retries,
                sandbox_mode=cfg.sandbox_mode,
                sandbox_image=cfg.sandbox_image,
            )

        elapsed = round(time.perf_counter() - started, 3)
        error_msg = ""
        if not test_result.passed:
            error_msg = (
                test_result.stderr.strip()
                or test_result.stdout.strip()
                or f"Tests exited with code {test_result.exit_code}"
            )[-500:]

        return BenchmarkCaseResult(
            case_id=case.case_id,
            title=case.title,
            passed=test_result.passed,
            error=error_msg,
            rules_extracted=len(rules),
            direct_patched_files=len(direct_patches),
            healed_files=len(healed_patches),
            blast_radius=blast_metrics,
            duration_seconds=elapsed,
            llm_usage=usage,
        )
    except Exception as exc:
        elapsed = round(time.perf_counter() - started, 3)
        return BenchmarkCaseResult(
            case_id=case.case_id,
            title=case.title,
            passed=False,
            error=str(exc),
            duration_seconds=elapsed,
        )
    finally:
        cleanup_temp_dir(temp_root)


def run_benchmark_suite(
    *,
    cases: list[BenchmarkCase] | None = None,
    case_ids: list[str] | None = None,
    config: ProjectConfig | None = None,
    simulate: bool = False,
    extract_fn: RuleExtractorFn | None = None,
    analyze_fn: ImpactAnalyzerFn = analyze_impact,
    patch_fn: PatchFileFn | None = None,
) -> BenchmarkSummary:
    """Run all selected benchmark cases and aggregate pass rate, accuracy, and cost."""
    cfg = config or ProjectConfig()
    selected = cases if cases is not None else builtin_benchmark_cases()
    if case_ids:
        wanted = {cid.strip() for cid in case_ids if cid.strip()}
        selected = [c for c in selected if c.case_id in wanted]
        if not selected:
            raise ValueError(f"No matching benchmark cases found for: {sorted(wanted)}")

    results = [
        run_benchmark_case(
            case,
            config=cfg,
            simulate=simulate,
            extract_fn=extract_fn,
            analyze_fn=analyze_fn,
            patch_fn=patch_fn,
        )
        for case in selected
    ]

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    avg_p = round(sum(r.blast_radius.precision for r in results) / total, 4) if total else 0.0
    avg_r = round(sum(r.blast_radius.recall for r in results) / total, 4) if total else 0.0
    avg_f1 = round(sum(r.blast_radius.f1 for r in results) / total, 4) if total else 0.0
    total_calls = sum(r.llm_usage.calls for r in results)
    total_tokens = sum(r.llm_usage.total_tokens for r in results)
    total_dur = round(sum(r.duration_seconds for r in results), 3)
    avg_lat = (
        round(sum(r.llm_usage.latency_seconds for r in results) / total, 3) if total else 0.0
    )
    total_cost = round(sum(r.llm_usage.estimated_cost_usd for r in results), 6)

    return BenchmarkSummary(
        timestamp=datetime.now(timezone.utc).isoformat(),
        provider="simulated" if simulate else cfg.llm_provider,
        model_name="deterministic-oracle" if simulate else cfg.model_name,
        mode="simulate" if simulate else "live",
        total_cases=total,
        passed_cases=passed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        avg_blast_radius_precision=avg_p,
        avg_blast_radius_recall=avg_r,
        avg_blast_radius_f1=avg_f1,
        total_llm_calls=total_calls,
        total_tokens=total_tokens,
        total_duration_seconds=total_dur,
        avg_latency_seconds=avg_lat,
        total_cost_usd=total_cost,
        results=results,
    )


def format_benchmark_markdown(summary: BenchmarkSummary) -> str:
    """Format a `BenchmarkSummary` as a clean Markdown evaluation scorecard."""
    lines = [
        "# PatchPilot Benchmark Scorecard",
        "",
        f"- **Timestamp:** `{summary.timestamp}`",
        f"- **Mode:** `{summary.mode}` (`{summary.provider}` / `{summary.model_name}`)",
        f"- **Pass Rate:** **{summary.passed_cases}/{summary.total_cases}** ({summary.pass_rate * 100:.1f}%)",
        f"- **Avg Blast-Radius F1:** **{summary.avg_blast_radius_f1:.3f}** "
        f"(Precision={summary.avg_blast_radius_precision:.3f}, Recall={summary.avg_blast_radius_recall:.3f})",
        f"- **Total Tokens:** {summary.total_tokens} | **LLM Calls:** {summary.total_llm_calls} | "
        f"**Total Duration:** {summary.total_duration_seconds:.2f}s | **Est. Cost:** ${summary.total_cost_usd:.6f}",
        "",
        "| Case | Result | Precision | Recall | F1 | Healed | Tokens | Duration (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for res in summary.results:
        status = "PASS" if res.passed else "FAIL"
        lines.append(
            f"| `{res.case_id}` | {status} | {res.blast_radius.precision:.2f} | "
            f"{res.blast_radius.recall:.2f} | {res.blast_radius.f1:.2f} | "
            f"{res.healed_files} | {res.llm_usage.total_tokens} | {res.duration_seconds:.2f} |"
        )
    return "\n".join(lines) + "\n"


def save_benchmark_report(
    summary: BenchmarkSummary,
    output_path: str | Path,
) -> tuple[Path, Path]:
    """Save JSON and companion `.md` scorecard reports to disk."""
    json_path = Path(output_path).resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    md_path = json_path.with_suffix(".md")
    md_path.write_text(format_benchmark_markdown(summary), encoding="utf-8")
    return json_path, md_path
