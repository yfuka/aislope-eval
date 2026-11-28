"""End-to-end API generation + AI-likeness evaluation runner."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Callable

from aislop_eval.benchmark.leaderboard import DEFAULT_LEADERBOARD_PATH, LeaderboardStore
from aislop_eval.core.diversity import compute_corpus_criterion_means, evaluate_homogenization
from aislop_eval.core.evaluator import evaluate_document
from aislop_eval.core.models import CorpusReport, DocumentReport, EvalTask
from aislop_eval.llm.judge import JudgeConfig, apply_llm_judge_to_document
from aislop_eval.llm.providers import (
    GenerationResult,
    ModelEndpointConfig,
    generate_text_from_api,
)

GeneratorFn = Callable[[str, ModelEndpointConfig], GenerationResult]


def run_generation_benchmark(
    targets: list[ModelEndpointConfig],
    tasks: list[EvalTask],
    *,
    dataset_name: str = "custom",
    trials: int = 1,
    judge_config: JudgeConfig | None = None,
    save_outputs_path: str | Path | None = None,
    record_leaderboard: bool = False,
    leaderboard_path: str | Path = DEFAULT_LEADERBOARD_PATH,
    notes: str = "",
    progress_callback: Callable[[str], None] | None = None,
    generator_fn: GeneratorFn = generate_text_from_api,
) -> CorpusReport:
    if not targets:
        raise ValueError("少なくとも1つの生成対象モデル（--target）を指定してください。")
    if not tasks:
        raise ValueError("少なくとも1つの評価プロンプト（--prompt / --dataset）を指定してください。")
    if trials < 1:
        raise ValueError("--trials は 1 以上を指定してください。")

    all_docs: list[DocumentReport] = []
    all_raw_texts: list[str] = []
    per_model_docs: dict[str, list[DocumentReport]] = {}
    per_model_texts: dict[str, list[str]] = {}
    saved_jsonl_rows: list[dict[str, Any]] = []

    for target_cfg in targets:
        _, _, _, _, target_label = target_cfg.resolve()
        per_model_docs.setdefault(target_label, [])
        per_model_texts.setdefault(target_label, [])

        for task in tasks:
            for trial_idx in range(1, trials + 1):
                doc_id = (
                    f"{target_label}/{task.task_id}#t{trial_idx}"
                    if (len(targets) > 1 or trials > 1 or len(tasks) > 1)
                    else f"{target_label}/{task.task_id}"
                )
                if progress_callback:
                    progress_callback(f"生成中: {doc_id}")

                gen_res = generator_fn(task.prompt, target_cfg)
                doc_rep = evaluate_document(
                    gen_res.text,
                    doc_id=doc_id,
                    language=task.language,
                    genre=task.genre,
                    audience=task.audience,
                    must_include=task.must_include,
                    min_chars=task.min_chars,
                    max_chars=task.max_chars,
                )
                doc_rep.generation_meta = {
                    "model_label": gen_res.label,
                    "provider": gen_res.provider,
                    "model": gen_res.model,
                    "task_id": task.task_id,
                    "pair_group": task.pair_group,
                    "trial": trial_idx,
                    "temperature": gen_res.temperature,
                    "inference_params": gen_res.inference_params,
                    "latency_ms": gen_res.latency_ms,
                    "timestamp_utc": gen_res.timestamp_utc,
                    "usage": gen_res.usage,
                }

                if judge_config is not None:
                    if progress_callback:
                        progress_callback(f"LLM採点中: {doc_id}")
                    doc_rep = apply_llm_judge_to_document(
                        gen_res.text,
                        doc_rep,
                        judge_config,
                        task_prompt=task.prompt,
                    )

                all_docs.append(doc_rep)
                all_raw_texts.append(gen_res.text)
                per_model_docs[target_label].append(doc_rep)
                per_model_texts[target_label].append(gen_res.text)

                saved_jsonl_rows.append(
                    {
                        "id": doc_id,
                        "model": gen_res.label,
                        "provider": gen_res.provider,
                        "model_name": gen_res.model,
                        "dataset": dataset_name,
                        "task_id": task.task_id,
                        "pair_group": task.pair_group,
                        "trial": trial_idx,
                        "genre": task.genre,
                        "audience": task.audience,
                        "prompt": task.prompt,
                        "text": gen_res.text,
                        "temperature": gen_res.temperature,
                        "inference_params": gen_res.inference_params,
                        "latency_ms": gen_res.latency_ms,
                        "timestamp_utc": gen_res.timestamp_utc,
                    }
                )

    if save_outputs_path is not None:
        out_p = Path(save_outputs_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in saved_jsonl_rows) + "\n",
            encoding="utf-8",
        )

    model_summaries: dict[str, dict[str, Any]] = {}
    for m_label, m_docs in per_model_docs.items():
        m_texts = per_model_texts[m_label]
        crit_means = compute_corpus_criterion_means(m_docs)
        u4_score_val: float | None = None
        u4_grade_val: str | None = None
        u4_metrics: dict[str, Any] = {}
        if len(m_docs) >= 2:
            u4_obj, u4_m = evaluate_homogenization(m_docs, m_texts)
            u4_score_val = u4_obj.score
            u4_grade_val = u4_obj.grade
            u4_metrics = u4_m

        latencies = [
            int(d.generation_meta["latency_ms"])
            for d in m_docs
            if d.generation_meta and "latency_ms" in d.generation_meta
        ]
        model_summaries[m_label] = {
            "document_count": len(m_docs),
            "quality_gate_pass_rate": round(
                sum(1 for d in m_docs if d.quality_gate.passed) / max(len(m_docs), 1), 3
            ),
            "mean_chars": round(statistics.mean(d.char_count for d in m_docs), 1) if m_docs else 0.0,
            "mean_latency_ms": round(statistics.mean(latencies)) if latencies else 0,
            "criterion_means": crit_means,
            "u4_homogenization_score": u4_score_val,
            "u4_homogenization_grade": u4_grade_val,
            "u4_metrics": u4_metrics,
        }

    top_homog = None
    top_corpus_metrics: dict[str, Any] = {}
    if len(targets) == 1 and len(all_docs) >= 2:
        top_homog, top_corpus_metrics = evaluate_homogenization(all_docs, all_raw_texts)
    elif len(all_docs) >= 2:
        top_corpus_metrics = {
            "criterion_means": compute_corpus_criterion_means(all_docs),
            "models_evaluated": list(model_summaries.keys()),
        }

    corpus = CorpusReport(
        documents=all_docs,
        homogenization=top_homog,
        corpus_metrics=top_corpus_metrics,
        model_summaries=model_summaries,
        dataset_name=dataset_name,
    )

    if record_leaderboard:
        store = LeaderboardStore(leaderboard_path)
        judge_desc = f"{judge_config.provider}:{judge_config.model or 'default'}" if judge_config else "none"
        temp = targets[0].temperature
        store.record_corpus_report(
            corpus,
            dataset=dataset_name,
            trials=trials,
            temperature=temp,
            judge_used=judge_desc,
            notes=notes,
        )
        store.export_markdown()

    return corpus
