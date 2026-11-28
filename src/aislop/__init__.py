"""aislop: All-in-one evaluation toolkit for measuring AI-likeness in Japanese & English text."""

from __future__ import annotations

from typing import Any

from aislop.cli import evaluate_batch_records, run_cli
from aislop.diversity import evaluate_homogenization
from aislop.evaluator import evaluate_document
from aislop.llm_judge import (
    JudgeConfig,
    apply_llm_judge_to_document,
    judge_pairwise_position_swapped,
)
from aislop.models import (
    CorpusReport,
    CriterionScore,
    DocumentReport,
    Genre,
    Language,
    QualityGateResult,
    SpanFinding,
)
from aislop.report import (
    generate_blind_human_sheet,
    render_json_report,
    render_markdown_report,
    render_terminal_report,
)

__all__ = [
    "CorpusReport",
    "CriterionScore",
    "DocumentReport",
    "Genre",
    "JudgeConfig",
    "Language",
    "QualityGateResult",
    "SpanFinding",
    "compare_texts",
    "evaluate_batch",
    "evaluate_homogenization",
    "evaluate_text",
    "generate_blind_human_sheet",
    "main",
    "render_json_report",
    "render_markdown_report",
    "render_terminal_report",
]


def evaluate_text(
    text: str,
    *,
    doc_id: str = "doc_1",
    language: Language | None = None,
    genre: Genre = "general",
    audience: str = "",
    task_prompt: str = "",
    judge_config: JudgeConfig | None = None,
) -> DocumentReport:
    """Evaluate a single text across U1-U3 (and J1-J3 when Japanese)."""
    report = evaluate_document(
        text,
        doc_id=doc_id,
        language=language,
        genre=genre,
        audience=audience,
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
    """Evaluate multiple outputs including Criterion U4 (collective homogenization)."""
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
) -> CorpusReport:
    """Compare two texts side-by-side (with optional position-swapped LLM judge)."""
    corpus = evaluate_batch_records(
        [{"id": id_a, "text": text_a}, {"id": id_b, "text": text_b}],
        language=language,
        genre=genre,
        audience=audience,
        task_prompt=task_prompt,
        judge_config=judge_config,
    )
    pw: dict[str, Any] = {"doc_a": id_a, "doc_b": id_b}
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
