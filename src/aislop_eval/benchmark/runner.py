"""End-to-end API generation + AI-likeness evaluation runner with parallel execution and live status."""

from __future__ import annotations

import json
import statistics
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from aislop_eval.benchmark.leaderboard import DEFAULT_LEADERBOARD_PATH, LeaderboardStore
from aislop_eval.core.diversity import compute_corpus_criterion_means, evaluate_homogenization
from aislop_eval.core.evaluator import evaluate_document
from aislop_eval.core.models import CorpusReport, DocumentReport, EvalTask
from aislop_eval.llm.judge import (
    JudgeConfig,
    apply_llm_judge_to_document,
    evaluate_revision_meaning_preservation,
)
from aislop_eval.llm.providers import (
    GenerationResult,
    ModelEndpointConfig,
    generate_text_from_api,
)

GeneratorFn = Callable[[str, ModelEndpointConfig], GenerationResult]

DEFAULT_MAX_WORKERS = 4

ProgressPhase = Literal[
    "starting",
    "generating",
    "evaluating",
    "judging",
    "completed_item",
    "failed_item",
    "aggregating",
    "cancelled",
    "done",
]


class BenchmarkCancelledError(RuntimeError):
    """Raised when a running benchmark is cancelled via `cancel_event`."""


@dataclass(frozen=True)
class BenchmarkProgress:
    """Thread-safe snapshot of live benchmark execution progress."""

    phase: ProgressPhase
    total: int
    completed: int
    failed: int
    in_flight: int
    max_workers: int
    elapsed_seconds: float
    eta_seconds: float | None = None
    current_doc_id: str = ""
    model_label: str = ""
    task_id: str = ""
    trial: int = 1
    message: str = ""
    latency_ms: int | None = None
    per_model_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    active_items: tuple[dict[str, Any], ...] = ()

    @property
    def progress_ratio(self) -> float:
        if self.total <= 0:
            return 1.0
        return min(1.0, max(0.0, self.completed / self.total))


@dataclass(frozen=True)
class _BenchmarkJob:
    job_index: int
    target_idx: int
    task_idx: int
    trial_idx: int
    target_cfg: ModelEndpointConfig
    target_label: str
    task: EvalTask
    doc_id: str


@dataclass
class _JobOutcome:
    job: _BenchmarkJob
    doc_report: DocumentReport
    raw_text: str
    jsonl_row: dict[str, Any]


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
    max_workers: int = DEFAULT_MAX_WORKERS,
    progress_callback: Callable[[str], None] | None = None,
    status_callback: Callable[[BenchmarkProgress], None] | None = None,
    cancel_event: threading.Event | None = None,
    generator_fn: GeneratorFn = generate_text_from_api,
) -> CorpusReport:
    if not targets:
        raise ValueError("少なくとも1つの生成対象モデル（--target）を指定してください。")
    if not tasks:
        raise ValueError("少なくとも1つの評価プロンプト（--prompt / --dataset）を指定してください。")
    if trials < 1:
        raise ValueError("--trials は 1 以上を指定してください。")
    if max_workers < 1:
        raise ValueError("--max-workers は 1 以上を指定してください。")

    # Resolve all target configs upfront so misconfigured API keys fail fast before spawning workers.
    resolved_targets: list[tuple[ModelEndpointConfig, str]] = []
    model_order: list[str] = []
    for target_cfg in targets:
        _, _, _, _, target_label = target_cfg.resolve()
        resolved_targets.append((target_cfg, target_label))
        if target_label not in model_order:
            model_order.append(target_label)

    # Build canonical job list (target -> task -> trial) to guarantee deterministic result ordering.
    canonical_jobs: list[_BenchmarkJob] = []
    multi_item = len(targets) > 1 or trials > 1 or len(tasks) > 1
    job_idx = 0
    for target_idx, (target_cfg, target_label) in enumerate(resolved_targets):
        for task_idx, task in enumerate(tasks):
            for trial_idx in range(1, trials + 1):
                doc_id = (
                    f"{target_label}/{task.task_id}#t{trial_idx}"
                    if multi_item
                    else f"{target_label}/{task.task_id}"
                )
                canonical_jobs.append(
                    _BenchmarkJob(
                        job_index=job_idx,
                        target_idx=target_idx,
                        task_idx=task_idx,
                        trial_idx=trial_idx,
                        target_cfg=target_cfg,
                        target_label=target_label,
                        task=task,
                        doc_id=doc_id,
                    )
                )
                job_idx += 1

    total_jobs = len(canonical_jobs)
    effective_workers = min(int(max_workers), total_jobs)

    # Round-robin across targets when running in parallel so different providers execute simultaneously.
    if effective_workers > 1 and len(resolved_targets) > 1:
        by_key = {(j.target_idx, j.task_idx, j.trial_idx): j for j in canonical_jobs}
        dispatch_jobs = [
            by_key[(t_idx, k_idx, tr_idx)]
            for tr_idx in range(1, trials + 1)
            for k_idx in range(len(tasks))
            for t_idx in range(len(resolved_targets))
        ]
    else:
        dispatch_jobs = list(canonical_jobs)

    # Live progress state (thread-safe).
    started_monotonic = time.perf_counter()
    state_lock = threading.Lock()
    callback_lock = threading.Lock()
    stop_event = threading.Event()

    model_stats: dict[str, dict[str, Any]] = {}
    for label in model_order:
        model_stats[label] = {
            "total": 0,
            "completed": 0,
            "failed": 0,
            "running": 0,
            "generating": 0,
            "evaluating": 0,
            "judging": 0,
            "latency_sum": 0,
            "latency_count": 0,
        }
    for j in canonical_jobs:
        model_stats[j.target_label]["total"] += 1

    active_map: dict[str, dict[str, Any]] = {}
    counters = {"completed": 0, "failed": 0}

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    def _should_stop() -> bool:
        return stop_event.is_set() or _is_cancelled()

    def _snapshot_locked(
        phase: ProgressPhase,
        *,
        doc_id: str = "",
        model_label: str = "",
        task_id: str = "",
        trial: int = 1,
        message: str = "",
        latency_ms: int | None = None,
    ) -> BenchmarkProgress:
        elapsed = max(0.0, time.perf_counter() - started_monotonic)
        completed = counters["completed"]
        failed = counters["failed"]
        remaining = max(0, total_jobs - completed - failed)
        eta: float | None = None
        if completed > 0 and remaining > 0 and phase not in ("done", "cancelled", "aggregating"):
            eta = round((elapsed / completed) * remaining, 1)

        per_model_copy: dict[str, dict[str, Any]] = {}
        for lbl, st in model_stats.items():
            avg_lat = (
                round(st["latency_sum"] / st["latency_count"])
                if st["latency_count"] > 0
                else 0
            )
            per_model_copy[lbl] = {
                "total": st["total"],
                "completed": st["completed"],
                "failed": st["failed"],
                "running": st["running"],
                "generating": st["generating"],
                "evaluating": st["evaluating"],
                "judging": st["judging"],
                "avg_latency_ms": avg_lat,
            }

        active_snapshot = tuple(dict(v) for v in active_map.values())
        return BenchmarkProgress(
            phase=phase,
            total=total_jobs,
            completed=completed,
            failed=failed,
            in_flight=len(active_snapshot),
            max_workers=effective_workers,
            elapsed_seconds=round(elapsed, 2),
            eta_seconds=eta,
            current_doc_id=doc_id,
            model_label=model_label,
            task_id=task_id,
            trial=trial,
            message=message,
            latency_ms=latency_ms,
            per_model_status=per_model_copy,
            active_items=active_snapshot,
        )

    def _notify(snap: BenchmarkProgress, text_msg: str | None = None) -> None:
        if status_callback is None and progress_callback is None:
            return
        with callback_lock:
            if status_callback is not None:
                status_callback(snap)
            if progress_callback is not None and text_msg:
                progress_callback(text_msg)

    def _set_stage(job: _BenchmarkJob, stage: Literal["generating", "evaluating", "judging"], msg: str) -> None:
        with state_lock:
            st = model_stats[job.target_label]
            prev = active_map.get(job.doc_id)
            if prev is None:
                st["running"] += 1
                active_map[job.doc_id] = {
                    "doc_id": job.doc_id,
                    "model_label": job.target_label,
                    "task_id": job.task.task_id,
                    "trial": job.trial_idx,
                    "stage": stage,
                    "started_monotonic": time.perf_counter(),
                }
            else:
                prev_stage = prev["stage"]
                if prev_stage in ("generating", "evaluating", "judging"):
                    st[prev_stage] = max(0, st[prev_stage] - 1)
                prev["stage"] = stage
            st[stage] += 1
            snap = _snapshot_locked(
                stage,
                doc_id=job.doc_id,
                model_label=job.target_label,
                task_id=job.task.task_id,
                trial=job.trial_idx,
                message=msg,
            )
        _notify(snap, msg)

    def _finish_item(job: _BenchmarkJob, *, latency_ms: int, char_count: int) -> None:
        with state_lock:
            st = model_stats[job.target_label]
            prev = active_map.pop(job.doc_id, None)
            if prev is not None:
                prev_stage = prev["stage"]
                if prev_stage in ("generating", "evaluating", "judging"):
                    st[prev_stage] = max(0, st[prev_stage] - 1)
                st["running"] = max(0, st["running"] - 1)
            st["completed"] += 1
            st["latency_sum"] += int(latency_ms)
            st["latency_count"] += 1
            counters["completed"] += 1
            msg = (
                f"完了 ({counters['completed']}/{total_jobs}): {job.doc_id} "
                f"({latency_ms}ms / {char_count}字)"
            )
            snap = _snapshot_locked(
                "completed_item",
                doc_id=job.doc_id,
                model_label=job.target_label,
                task_id=job.task.task_id,
                trial=job.trial_idx,
                message=msg,
                latency_ms=latency_ms,
            )
        _notify(snap, msg)

    def _fail_item(job: _BenchmarkJob, exc: BaseException) -> None:
        with state_lock:
            st = model_stats[job.target_label]
            prev = active_map.pop(job.doc_id, None)
            if prev is not None:
                prev_stage = prev["stage"]
                if prev_stage in ("generating", "evaluating", "judging"):
                    st[prev_stage] = max(0, st[prev_stage] - 1)
                st["running"] = max(0, st["running"] - 1)
            st["failed"] += 1
            counters["failed"] += 1
            msg = f"エラー: {job.doc_id} — {exc}"
            snap = _snapshot_locked(
                "failed_item",
                doc_id=job.doc_id,
                model_label=job.target_label,
                task_id=job.task.task_id,
                trial=job.trial_idx,
                message=msg,
            )
        _notify(snap, msg)

    def _execute_job(job: _BenchmarkJob) -> _JobOutcome:
        if _should_stop():
            raise BenchmarkCancelledError("実行が中断されました。")

        try:
            _set_stage(job, "generating", f"生成中: {job.doc_id}")
            gen_res = generator_fn(job.task.prompt, job.target_cfg)

            if _should_stop():
                raise BenchmarkCancelledError("実行が中断されました。")

            _set_stage(job, "evaluating", f"ローカル評価中: {job.doc_id}")
            doc_rep = evaluate_document(
                gen_res.text,
                doc_id=job.doc_id,
                language=job.task.language,
                audience=job.task.audience,
                must_include=job.task.must_include,
                min_chars=job.task.min_chars,
                max_chars=job.task.max_chars,
                evaluate_p1=job.task.evaluate_p1,
            )
            doc_rep.generation_meta = {
                "model_label": gen_res.label,
                "provider": gen_res.provider,
                "model": gen_res.model,
                "task_id": job.task.task_id,
                "task_type": job.task.task_type,
                "pair_group": job.task.pair_group,
                "trial": job.trial_idx,
                "prompt": job.task.prompt,
                "text": gen_res.text,
                "temperature": gen_res.temperature,
                "inference_params": gen_res.inference_params,
                "latency_ms": gen_res.latency_ms,
                "timestamp_utc": gen_res.timestamp_utc,
                "usage": gen_res.usage,
            }
            if job.task.source_text.strip():
                doc_rep.generation_meta["source_text"] = job.task.source_text

            if judge_config is not None:
                if _should_stop():
                    raise BenchmarkCancelledError("実行が中断されました。")
                _set_stage(job, "judging", f"LLM採点中: {job.doc_id}")
                doc_rep = apply_llm_judge_to_document(
                    gen_res.text,
                    doc_rep,
                    judge_config,
                    task_prompt=job.task.prompt,
                )

            if job.task.source_text.strip():
                base_rep = evaluate_document(
                    job.task.source_text,
                    doc_id=f"{job.doc_id}#source",
                    language=job.task.language,
                )
                # Record local yomiyasu_diff meaning-shift diagnostics as reference only (no hard gate).
                mp_res = evaluate_revision_meaning_preservation(
                    job.task.source_text,
                    gen_res.text,
                    config=None,
                )
                doc_rep.generation_meta["meaning_preservation"] = mp_res
                doc_rep.generation_meta["revision_baseline"] = {
                    "source_scores": {k: v.score for k, v in base_rep.criteria.items()},
                    "delta": {
                        k: round(doc_rep.criteria[k].score - base_rep.criteria[k].score, 2)
                        for k in doc_rep.criteria
                        if k in base_rep.criteria
                    },
                }

            jsonl_row = {
                "id": job.doc_id,
                "model": gen_res.label,
                "provider": gen_res.provider,
                "model_name": gen_res.model,
                "dataset": dataset_name,
                "task_id": job.task.task_id,
                "task_type": job.task.task_type,
                "pair_group": job.task.pair_group,
                "trial": job.trial_idx,
                "audience": job.task.audience,
                "prompt": job.task.prompt,
                "text": gen_res.text,
                "temperature": gen_res.temperature,
                "inference_params": gen_res.inference_params,
                "latency_ms": gen_res.latency_ms,
                "timestamp_utc": gen_res.timestamp_utc,
                "usage": gen_res.usage,
            }
            if job.task.source_text.strip():
                jsonl_row["source_text"] = job.task.source_text
            if save_outputs_path is not None:
                with callback_lock:
                    part_p = Path(f"{save_outputs_path}.part")
                    part_p.parent.mkdir(parents=True, exist_ok=True)
                    with part_p.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps(jsonl_row, ensure_ascii=False) + "\n")
            _finish_item(job, latency_ms=gen_res.latency_ms, char_count=doc_rep.char_count)
            return _JobOutcome(
                job=job,
                doc_report=doc_rep,
                raw_text=gen_res.text,
                jsonl_row=jsonl_row,
            )
        except BenchmarkCancelledError:
            with state_lock:
                prev = active_map.pop(job.doc_id, None)
                if prev is not None:
                    st = model_stats[job.target_label]
                    prev_stage = prev["stage"]
                    if prev_stage in ("generating", "evaluating", "judging"):
                        st[prev_stage] = max(0, st[prev_stage] - 1)
                    st["running"] = max(0, st["running"] - 1)
            raise
        except Exception as exc:
            _fail_item(job, exc)
            raise

    if save_outputs_path is not None:
        part_p = Path(f"{save_outputs_path}.part")
        part_p.parent.mkdir(parents=True, exist_ok=True)
        part_p.write_text("", encoding="utf-8")

    mode_desc = f"並列数 {effective_workers}" if effective_workers > 1 else "直列実行"
    start_msg = (
        f"開始: 全{total_jobs}件"
        f"（{len(resolved_targets)}モデル × {len(tasks)}課題 × {trials}回 / {mode_desc}）"
    )
    with state_lock:
        start_snap = _snapshot_locked("starting", message=start_msg)
    _notify(start_snap, start_msg)

    outcomes_by_index: dict[int, _JobOutcome] = {}

    if effective_workers == 1:
        for job in dispatch_jobs:
            if _is_cancelled():
                with state_lock:
                    c_snap = _snapshot_locked("cancelled", message="ユーザーによって実行が中断されました。")
                _notify(c_snap, c_snap.message)
                raise BenchmarkCancelledError(c_snap.message)
            outcome = _execute_job(job)
            outcomes_by_index[job.job_index] = outcome
    else:
        pool = ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="aislop-bench")
        future_to_job: dict[Future[_JobOutcome], _BenchmarkJob] = {
            pool.submit(_execute_job, job): job for job in dispatch_jobs
        }
        pending: set[Future[_JobOutcome]] = set(future_to_job.keys())
        first_error: BaseException | None = None
        was_cancelled = False

        try:
            while pending:
                if _is_cancelled():
                    was_cancelled = True
                    stop_event.set()
                    for fut in pending:
                        fut.cancel()
                    break

                done_set, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                for fut in done_set:
                    if fut.cancelled():
                        continue
                    exc = fut.exception()
                    if exc is not None:
                        if isinstance(exc, BenchmarkCancelledError):
                            was_cancelled = True
                        elif first_error is None:
                            first_error = exc
                        stop_event.set()
                        for rem in pending:
                            rem.cancel()
                        break
                    outcome = fut.result()
                    outcomes_by_index[outcome.job.job_index] = outcome

                if first_error is not None or was_cancelled:
                    break
        finally:
            if was_cancelled:
                pool.shutdown(wait=False, cancel_futures=True)
            else:
                pool.shutdown(wait=True, cancel_futures=True)

        if was_cancelled and first_error is None:
            with state_lock:
                c_snap = _snapshot_locked("cancelled", message="ユーザーによって実行が中断されました。")
            _notify(c_snap, c_snap.message)
            raise BenchmarkCancelledError(c_snap.message)
        if first_error is not None:
            raise first_error

    # Aggregate results in deterministic canonical order.
    with state_lock:
        agg_snap = _snapshot_locked("aggregating", message="集計・多様性(U4)計算・保存中...")
    _notify(agg_snap, agg_snap.message)

    all_docs: list[DocumentReport] = []
    all_raw_texts: list[str] = []
    per_model_docs: dict[str, list[DocumentReport]] = {label: [] for label in model_order}
    per_model_texts: dict[str, list[str]] = {label: [] for label in model_order}
    saved_jsonl_rows: list[dict[str, Any]] = []

    for job in canonical_jobs:
        outcome = outcomes_by_index[job.job_index]
        all_docs.append(outcome.doc_report)
        all_raw_texts.append(outcome.raw_text)
        per_model_docs[job.target_label].append(outcome.doc_report)
        per_model_texts[job.target_label].append(outcome.raw_text)
        saved_jsonl_rows.append(outcome.jsonl_row)

    if save_outputs_path is not None:
        out_p = Path(save_outputs_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in saved_jsonl_rows) + "\n",
            encoding="utf-8",
        )
        part_p = Path(f"{save_outputs_path}.part")
        if part_p.exists():
            part_p.unlink()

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
        rev_docs = [
            d for d in m_docs if d.generation_meta and "meaning_preservation" in d.generation_meta
        ]
        summary_entry: dict[str, Any] = {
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
        if rev_docs:
            mp_pass_cnt = sum(
                1
                for d in rev_docs
                if (d.generation_meta or {}).get("meaning_preservation", {}).get("passed")
            )
            delta_acc: dict[str, list[float]] = {}
            for d in rev_docs:
                deltas = (d.generation_meta or {}).get("revision_baseline", {}).get("delta", {})
                for k, v in deltas.items():
                    delta_acc.setdefault(k, []).append(float(v))
            summary_entry["meaning_preservation_pass_rate"] = round(mp_pass_cnt / len(rev_docs), 3)
            summary_entry["revision_delta_means"] = {
                k: round(statistics.mean(vs), 2) for k, vs in delta_acc.items()
            }
        model_summaries[m_label] = summary_entry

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

    with state_lock:
        done_msg = f"完了: 全{total_jobs}件の生成・評価が完了しました（経過 {time.perf_counter() - started_monotonic:.1f}秒）"
        done_snap = _snapshot_locked("done", message=done_msg)
    _notify(done_snap, done_msg)

    return corpus
