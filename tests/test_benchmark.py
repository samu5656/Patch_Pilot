"""Unit and CLI tests for Layer 4 (`patchpilot.benchmark` & LLM telemetry)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

from patchpilot.benchmark import (
    BenchmarkCase,
    builtin_benchmark_cases,
    compute_blast_radius_metrics,
    load_custom_benchmark_cases,
    run_benchmark_suite,
    save_benchmark_report,
)
from patchpilot.cli import app
from patchpilot.llm_client import generate_structured, track_llm_usage
from patchpilot.models import ImpactReport, ProjectConfig, RuleSet

runner = CliRunner()


def test_compute_blast_radius_metrics_precision_recall_f1() -> None:
    impact = ImpactReport(
        direct_files=["a.py"],
        downstream_files=["b.py", "extra.py"],
        test_files=["test_a.py"],
    )
    metrics = compute_blast_radius_metrics(
        impact,
        expected_direct=["a.py"],
        expected_downstream=["b.py", "missed.py"],
        expected_tests=["test_a.py"],
    )

    # Predicted = {a.py, b.py, extra.py, test_a.py} (4), Expected = {a.py, b.py, missed.py, test_a.py} (4), TP = 3
    assert metrics.precision == 0.75
    assert metrics.recall == 0.75
    assert metrics.f1 == 0.75
    assert metrics.missing_files == ["missed.py"]
    assert metrics.extra_files == ["extra.py"]


def test_track_llm_usage_captures_mocked_openai_usage(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-token")

    class FakeCompletions:
        def parse(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(parsed=RuleSet(rules=[]), content=None))],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=45),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)

    with track_llm_usage() as stats:
        out = generate_structured(
            system_prompt="sys",
            user_prompt="user",
            response_model=RuleSet,
            config=ProjectConfig(llm_provider="openai", model_name="gpt-4o-mini"),
        )

    assert out.rules == []
    assert stats.calls == 1
    assert stats.prompt_tokens == 120
    assert stats.completion_tokens == 45
    assert stats.total_tokens == 165
    assert stats.estimated_cost_usd > 0
    assert stats.providers_used == ["openai"]


def test_run_benchmark_suite_simulated_executes_real_ast_healing_and_pytest() -> None:
    summary = run_benchmark_suite(simulate=True)

    assert summary.mode == "simulate"
    assert summary.total_cases == 3
    assert summary.passed_cases == 3
    assert summary.pass_rate == 1.0
    assert summary.avg_blast_radius_f1 == 1.0
    assert all(res.healed_files == 1 for res in summary.results)


def test_save_benchmark_report_and_load_custom_suite(tmp_path: Path) -> None:
    cases = builtin_benchmark_cases()[:1]
    suite_file = tmp_path / "custom_suite.json"
    suite_file.write_text(
        json.dumps([c.model_dump() for c in cases], indent=2),
        encoding="utf-8",
    )
    loaded = load_custom_benchmark_cases(suite_file)
    assert len(loaded) == 1
    assert isinstance(loaded[0], BenchmarkCase)
    assert loaded[0].case_id == cases[0].case_id

    summary = run_benchmark_suite(cases=loaded, simulate=True)
    out_json, out_md = save_benchmark_report(summary, tmp_path / "reports" / "score.json")
    assert out_json.is_file()
    assert out_md.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert "# PatchPilot Benchmark Scorecard" in md_text
    assert cases[0].case_id in md_text


def test_cli_benchmark_simulate_json_and_output_files(tmp_path: Path) -> None:
    out_path = tmp_path / "bench_out.json"
    res = runner.invoke(
        app,
        [
            "benchmark",
            "--case",
            "openai-v0-to-v1",
            "--case",
            "pydantic-v1-to-v2",
            "--simulate",
            "--output",
            str(out_path),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload["total_cases"] == 2
    assert payload["passed_cases"] == 2
    assert payload["avg_blast_radius_f1"] == 1.0
    assert out_path.is_file()
    assert out_path.with_suffix(".md").is_file()
