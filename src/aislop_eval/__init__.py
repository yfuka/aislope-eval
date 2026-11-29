"""aislop-eval: Japanese native readability evaluation, generation benchmark, and NiceGUI toolkit."""

from __future__ import annotations

from typing import Any

from aislop_eval.benchmark import (
    DATASET_CATALOG,
    DEFAULT_MAX_WORKERS,
    SUITE_CATALOG,
    BenchmarkCancelledError,
    BenchmarkProgress,
    BenchmarkSuiteSpec,
    LeaderboardStore,
    SuiteRunReport,
    get_dataset_tasks,
    get_suite_spec,
    list_datasets_metadata,
    list_suites_metadata,
    load_tasks_from_file,
    render_suite_markdown,
    run_benchmark_suite,
    run_generation_benchmark,
)
from aislop_eval.cli import evaluate_batch_records, run_cli
from aislop_eval.core import (
    CorpusReport,
    CriterionScore,
    DocumentReport,
    EvalTask,
    Genre,
    Language,
    LeaderboardEntry,
    QualityGateResult,
    RevisionMeaningResult,
    SpanFinding,
    YomiyasuLintOutcome,
    check_revision_meaning_preservation,
    evaluate_document,
    evaluate_homogenization,
    run_yomiyasu_lint,
)
from aislop_eval.llm import (
    DEFAULT_MODELS,
    MODEL_CATALOG,
    GenerationResult,
    JudgeConfig,
    ModelEndpointConfig,
    ModelPreset,
    apply_llm_judge_to_document,
    build_api_request,
    evaluate_revision_meaning_preservation,
    generate_text_from_api,
    get_provider_model_options,
    judge_pairwise_position_swapped,
    list_model_presets,
)
from aislop_eval.reporting import (
    generate_blind_human_sheet,
    render_json_report,
    render_leaderboard_markdown,
    render_leaderboard_terminal,
    render_markdown_report,
    render_terminal_report,
)

__all__ = [
    "BenchmarkCancelledError",
    "BenchmarkProgress",
    "BenchmarkSuiteSpec",
    "CorpusReport",
    "CriterionScore",
    "DATASET_CATALOG",
    "DEFAULT_MAX_WORKERS",
    "DEFAULT_MODELS",
    "DocumentReport",
    "EvalTask",
    "GenerationResult",
    "Genre",
    "JudgeConfig",
    "Language",
    "LeaderboardEntry",
    "LeaderboardStore",
    "MODEL_CATALOG",
    "ModelEndpointConfig",
    "ModelPreset",
    "QualityGateResult",
    "RevisionMeaningResult",
    "SUITE_CATALOG",
    "SpanFinding",
    "SuiteRunReport",
    "YomiyasuLintOutcome",
    "build_api_request",
    "check_revision_meaning_preservation",
    "compare_texts",
    "evaluate_batch",
    "evaluate_homogenization",
    "evaluate_revision_meaning_preservation",
    "evaluate_text",
    "generate_blind_human_sheet",
    "generate_text_from_api",
    "get_dataset_tasks",
    "get_provider_model_options",
    "get_suite_spec",
    "list_datasets_metadata",
    "list_model_presets",
    "list_suites_metadata",
    "load_tasks_from_file",
    "main",
    "render_json_report",
    "render_leaderboard_markdown",
    "render_leaderboard_terminal",
    "render_markdown_report",
    "render_suite_markdown",
    "render_terminal_report",
    "run_benchmark_suite",
    "run_generation_benchmark",
    "run_yomiyasu_lint",
]


def evaluate_text(
    text: str,
    *,
    doc_id: str = "doc_1",
    language: Language | None = None,
    genre: Genre = "general",
    audience: str = "",
    task_prompt: str = "",
    must_include: list[str] | None = None,
    judge_config: JudgeConfig | None = None,
) -> DocumentReport:
    report = evaluate_document(
        text,
        doc_id=doc_id,
        language=language,
        genre=genre,
        audience=audience,
        must_include=must_include,
    )
    if judge_config is not None:
        report = apply_llm_judge_to_document(
            text,
            report,
            judge_config,
            task_prompt=task_prompt,
        )
    return report


def evaluate_batch(
    texts: list[str] | list[dict[str, Any]],
    *,
    language: Language | None = None,
    genre: Genre = "general",
    audience: str = "",
    task_prompt: str = "",
    judge_config: JudgeConfig | None = None,
) -> CorpusReport:
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(texts, start=1):
        if isinstance(item, str):
            records.append({"id": f"doc_{idx}", "text": item})
        else:
            records.append(
                {
                    "id": item.get("id", f"doc_{idx}"),
                    "text": item.get("text", ""),
                    "genre": item.get("genre"),
                    "audience": item.get("audience"),
                    "prompt": item.get("prompt"),
                }
            )
    return evaluate_batch_records(
        records,
        language=language,
        genre=genre,
        audience=audience,
        task_prompt=task_prompt,
        judge_config=judge_config,
    )


def compare_texts(
    text_a: str,
    text_b: str,
    *,
    id_a: str = "Text_A",
    id_b: str = "Text_B",
    language: Language | None = None,
    genre: Genre = "general",
    audience: str = "",
    task_prompt: str = "",
    judge_config: JudgeConfig | None = None,
    check_meaning_preservation: bool = False,
) -> CorpusReport:
    corpus = evaluate_batch_records(
        [{"id": id_a, "text": text_a}, {"id": id_b, "text": text_b}],
        language=language,
        genre=genre,
        audience=audience,
        task_prompt=task_prompt,
        judge_config=judge_config,
    )
    pw: dict[str, Any] = {"doc_a": id_a, "doc_b": id_b}
    if check_meaning_preservation:
        pw["meaning_preservation"] = evaluate_revision_meaning_preservation(
            text_a,
            text_b,
            genre=genre,
            config=judge_config,
        )
    if judge_config is not None:
        pw["llm_pairwise"] = judge_pairwise_position_swapped(
            text_a,
            text_b,
            judge_config,
            genre=genre,
            audience=audience,
            task_prompt=task_prompt,
        )
    corpus.pairwise_comparison = pw
    return corpus


def main() -> None:
    raise SystemExit(run_cli())
