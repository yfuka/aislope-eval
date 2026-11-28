"""NiceGUI web dashboard for checking, comparing, benchmarking, and viewing leaderboards."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Literal

from nicegui import app, ui

from aislop_eval.benchmark.datasets import (
    DATASET_CATALOG,
    get_dataset_tasks,
    list_datasets_metadata,
)
from aislop_eval.benchmark.leaderboard import (
    DEFAULT_LEADERBOARD_PATH,
    LeaderboardStore,
    sort_leaderboard,
)
from aislop_eval.benchmark.runner import (
    DEFAULT_MAX_WORKERS,
    BenchmarkCancelledError,
    BenchmarkProgress,
    run_generation_benchmark,
)
from aislop_eval.core.diversity import evaluate_homogenization
from aislop_eval.core.evaluator import evaluate_document
from aislop_eval.core.models import CorpusReport, DocumentReport, EvalTask, Genre
from aislop_eval.llm.judge import (
    JudgeConfig,
    apply_llm_judge_to_document,
    evaluate_revision_meaning_preservation,
    judge_pairwise_position_swapped,
)
from aislop_eval.llm.providers import (
    CLOUD_PROVIDERS,
    DEFAULT_MODELS,
    MODEL_CATALOG,
    PROVIDER_LABELS,
    ModelEndpointConfig,
    ProviderName,
    get_env_diagnostics,
    get_provider_model_options,
    get_provider_status,
    is_provider_configured,
    reload_dotenv,
)
from aislop_eval.reporting.human_sheet import generate_blind_human_sheet
from aislop_eval.reporting.markdown import (
    render_leaderboard_markdown,
    render_markdown_report,
)

_SAMPLE_SLOP_JA = (
    "素晴らしいご質問ですね！本記事ではプロジェクト遅延への対応について3つの観点から解説します。\n\n"
    "この仕組みは、単なる連絡ツールではなく、担当者に創造的な業務への集中を可能にする未来への架け橋です。"
    "また、対話を通じた課題の解像度の向上の推進を行うことが可能です。"
    "さらに、関係者間の認識のズレを溶かす施策の実施を行うことができます。\n\n"
    "- **迅速な共有**: 状況を共有することが可能です。\n"
    "- **原因の特定**: 原因を特定することが可能です。\n"
    "- **再発の防止**: 対策を策定することが可能です。\n\n"
    "いかがでしたでしょうか。ぜひ活用してみてください。"
)

_SAMPLE_NATURAL_JA = (
    "リリース直前にバグが見つかったときは、まず影響範囲だけ切り分けて関係者に一報を入れます。"
    "完璧な報告書を作ろうとして連絡が遅れるのが一番困るからです。\n\n"
    "昨日も決済画面でタイムアウトが出ましたが、ログの該当箇所だけ貼って5分で共有したおかげで、"
    "インフラ担当がすぐに原因のクエリを特定してくれました。迷ったら先に短く知らせるのが鉄則です。"
)

_GRADE_BADGE = {
    "good": ("green", "◎ 読みやすい"),
    "warn": ("orange", "△ やや読みづらい"),
    "bad": ("red", "× 読みづらい"),
}

_GENRE_OPTIONS = {
    "general": "汎用 (general)",
    "business_email": "業務メール・依頼 (business_email)",
    "tech": "技術記事・解説 (tech)",
    "casual": "日常チャット・SNS (casual)",
    "essay": "エッセイ・コラム (essay)",
}

_JUDGE_OPTIONS = {
    "none": "使わない（ローカル高速解析のみ）",
    "gemini": "Google / Gemini API (GEMINI_API_KEY)",
    "openai": "OpenAI / 互換API (OPENAI_API_KEY)",
    "anthropic": "Anthropic / Claude API (ANTHROPIC_API_KEY)",
    "openrouter": "OpenRouter (OPENROUTER_API_KEY)",
    "ollama": "Ollama ローカル (APIキー不要)",
}

_CUSTOM_MODEL_KEY = "__custom__"

_REASONING_EFFORT_OPTIONS: dict[str, str] = {
    "": "モデル既定（送信しない）",
    "none": "none（思考オフ / 対応モデルのみ）",
    "minimal": "minimal（最小）",
    "low": "low（低）",
    "medium": "medium（中）",
    "high": "high（高）",
    "xhigh": "xhigh（超高 / Gemini 4・GPT-6）",
    "max": "max（最大 / GPT-6・Claude 5）",
}

_PROVIDER_ACCENT: dict[str, tuple[str, str]] = {
    "gemini": ("border-blue-500", "blue"),
    "openai": ("border-emerald-500", "emerald"),
    "anthropic": ("border-amber-600", "amber"),
    "openrouter": ("border-violet-500", "violet"),
}

_QUICK_PRESET_BALANCED: tuple[str, ...] = (
    f"gemini:{DEFAULT_MODELS['gemini']}",
    f"openai:{DEFAULT_MODELS['openai']}",
    f"anthropic:{DEFAULT_MODELS['anthropic']}",
)

_QUICK_PRESET_FLAGSHIP: tuple[str, ...] = (
    "gemini:gemini-4-carbon",
    "openai:gpt-6.2-astra",
    "anthropic:claude-opus-5-5",
)

_QUICK_PRESET_OPENROUTER: tuple[str, ...] = (
    "openrouter:openai/gpt-6.2-sol",
    "openrouter:anthropic/claude-sonnet-5-5",
    "openrouter:google/gemini-4-neon",
)


def _parse_optional_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return None
        return float(stripped)
    return float(val)


def _parse_optional_int(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return None
        return int(float(stripped))
    return int(float(val))


def _parse_extra_params_json(raw: str | None) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(
            '追加JSONパラメータは JSON オブジェクト形式（例: {"verbosity": "low"}）で入力してください。'
        )
    return parsed


def _build_inference_params_dict(
    *,
    temperature: Any = None,
    top_p: Any = None,
    top_k: Any = None,
    max_tokens: Any = None,
    reasoning_effort: Any = None,
    seed: Any = None,
    frequency_penalty: Any = None,
    presence_penalty: Any = None,
    extra_params_json: str | None = None,
    system_prompt: str = "",
    timeout_seconds: Any = 120.0,
) -> dict[str, Any]:
    effort_str = str(reasoning_effort or "").strip().lower()
    effort = effort_str if effort_str and effort_str != "default" else None
    timeout = _parse_optional_float(timeout_seconds)
    return {
        "temperature": _parse_optional_float(temperature),
        "top_p": _parse_optional_float(top_p),
        "top_k": _parse_optional_int(top_k),
        "max_tokens": _parse_optional_int(max_tokens),
        "reasoning_effort": effort,
        "seed": _parse_optional_int(seed),
        "frequency_penalty": _parse_optional_float(frequency_penalty),
        "presence_penalty": _parse_optional_float(presence_penalty),
        "extra_params": _parse_extra_params_json(extra_params_json),
        "system_prompt": (system_prompt or "").strip(),
        "timeout_seconds": timeout if timeout is not None and timeout > 0 else 120.0,
    }


def _format_inference_params_summary(params: dict[str, Any]) -> str:
    active: list[str] = []
    for key, label in (
        ("reasoning_effort", "effort"),
        ("temperature", "temp"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("max_tokens", "max_tokens"),
        ("seed", "seed"),
        ("frequency_penalty", "freq_pen"),
        ("presence_penalty", "pres_pen"),
    ):
        val = params.get(key)
        if val is not None and val != "":
            active.append(f"{label}={val}")
    if params.get("extra_params"):
        active.append(f"extra({len(params['extra_params'])})")
    if params.get("system_prompt"):
        active.append("system_prompt")
    if not active:
        return "すべてモデル既定値"
    return ", ".join(active)


def _split_custom_specs(custom_spec_text: str) -> list[str]:
    specs: list[str] = []
    for token in (custom_spec_text or "").replace("\n", ",").split(","):
        cleaned = token.strip()
        if cleaned and cleaned not in specs:
            specs.append(cleaned)
    return specs


def _collect_target_specs(selected_presets: list[str], custom_spec_text: str) -> list[str]:
    specs: list[str] = []
    for sp in selected_presets:
        cleaned = sp.strip()
        if cleaned and cleaned not in specs:
            specs.append(cleaned)
    for cleaned in _split_custom_specs(custom_spec_text):
        if cleaned not in specs:
            specs.append(cleaned)
    return specs


def _preview_target_spec_badge(spec: str) -> tuple[str, str, bool]:
    """Parse a target spec for live UI preview; returns `(label, badge_color, is_valid)`."""
    try:
        cfg = ModelEndpointConfig.from_target_spec(spec)
    except ValueError:
        return (f"形式エラー: {spec}", "red", False)
    prov = cfg.provider
    model = cfg.model or (DEFAULT_MODELS[prov] if prov in DEFAULT_MODELS else "default")
    display = f"{prov}:{model}"
    if cfg.label:
        display = f"{display} ({cfg.label})"
    badge_col = _PROVIDER_ACCENT.get(prov, ("", "indigo"))[1]
    return (display, badge_col, True)


def _build_target_configs(
    selected_presets: list[str],
    custom_spec_text: str,
    *,
    custom_base_url: str | None = None,
    inference_params: dict[str, Any] | None = None,
) -> list[ModelEndpointConfig]:
    """Build target endpoint configs while scoping `custom_base_url` safely.

    When both preset checkboxes and custom targets are provided, `custom_base_url`
    only applies to the custom targets so unrelated cloud presets are never redirected.
    When only preset targets are checked, `custom_base_url` is allowed only if all
    selected presets share a single provider.
    """
    preset_specs = _collect_target_specs(selected_presets, "")
    custom_specs = [sp for sp in _split_custom_specs(custom_spec_text) if sp not in preset_specs]
    all_specs = [*preset_specs, *custom_specs]
    if not all_specs:
        return []

    cleaned_url = (custom_base_url or "").strip() or None
    custom_set = set(custom_specs)
    p = inference_params or {}

    apply_url_to_presets = False
    if cleaned_url and not custom_specs:
        parsed_provs = {ModelEndpointConfig.from_target_spec(sp).provider for sp in preset_specs}
        if len(parsed_provs) > 1:
            raise ValueError(
                "複数プロバイダを同時に選択している状態でカスタムBase URLを一括適用することはできません。"
                "カスタムモデル指定欄にモデルを記入するか、単一プロバイダのみ選択してください。"
            )
        apply_url_to_presets = True

    cfgs: list[ModelEndpointConfig] = []
    for sp in all_specs:
        sp_base_url = cleaned_url if (sp in custom_set or apply_url_to_presets) else None
        cfgs.append(
            ModelEndpointConfig.from_target_spec(
                sp,
                base_url=sp_base_url,
                temperature=p.get("temperature"),
                top_p=p.get("top_p"),
                top_k=p.get("top_k"),
                max_tokens=p.get("max_tokens"),
                reasoning_effort=p.get("reasoning_effort"),
                seed=p.get("seed"),
                frequency_penalty=p.get("frequency_penalty"),
                presence_penalty=p.get("presence_penalty"),
                extra_params=p.get("extra_params"),
                system_prompt=p.get("system_prompt") or "",
                timeout_seconds=float(p.get("timeout_seconds") or 120.0),
            )
        )
    return cfgs


def _get_judge_model_dropdown_options(provider: str) -> dict[str, str]:
    if provider not in MODEL_CATALOG:
        return {}
    opts = get_provider_model_options(provider)  # type: ignore[arg-type]
    opts[_CUSTOM_MODEL_KEY] = "カスタムモデル名を手入力..."
    return opts


def _build_judge_config(
    provider: str,
    model_choice: str | None = None,
    custom_model: str = "",
    params: dict[str, Any] | None = None,
) -> JudgeConfig | None:
    if not provider or provider == "none":
        return None
    if model_choice == _CUSTOM_MODEL_KEY:
        resolved_model = custom_model.strip() or None
    else:
        resolved_model = (model_choice or "").strip() or custom_model.strip() or None
    p = params or {}
    return JudgeConfig(
        provider=provider,  # type: ignore[arg-type]
        model=resolved_model,
        temperature=p.get("temperature"),
        top_p=p.get("top_p"),
        top_k=p.get("top_k"),
        max_tokens=p.get("max_tokens"),
        reasoning_effort=p.get("reasoning_effort"),
        seed=p.get("seed"),
        frequency_penalty=p.get("frequency_penalty"),
        presence_penalty=p.get("presence_penalty"),
        extra_params=dict(p.get("extra_params") or {}),
        timeout_seconds=float(p.get("timeout_seconds") or 120.0),
    )


def _default_selected_cloud_specs() -> list[str]:
    for prov in CLOUD_PROVIDERS:
        if is_provider_configured(prov):
            return [f"{prov}:{DEFAULT_MODELS[prov]}"]
    return [f"gemini:{DEFAULT_MODELS['gemini']}"]


_STAGE_LABEL_JA: dict[str, tuple[str, str]] = {
    "generating": ("API生成中", "blue"),
    "evaluating": ("ローカル解析中", "teal"),
    "judging": ("LLM採点中", "purple"),
}


def _format_elapsed_ja(seconds: float) -> str:
    secs = max(0.0, float(seconds))
    if secs < 60.0:
        return f"{secs:.1f}秒"
    mins, rem = divmod(secs, 60.0)
    return f"{int(mins)}分{rem:04.1f}秒"


class _LiveBenchmarkTracker:
    """Thread-safe bridge carrying BenchmarkProgress snapshots from worker threads to NiceGUI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status_kind: Literal["idle", "running", "done", "cancelled", "error"] = "idle"
        self.started_monotonic: float = 0.0
        self.finished_elapsed: float | None = None
        self.max_workers: int = DEFAULT_MAX_WORKERS
        self.total: int = 0
        self.headline: str = ""
        self.error_message: str = ""
        self.latest_progress: BenchmarkProgress | None = None
        self._logs: list[str] = []
        self._version: int = 0

    def start(
        self,
        *,
        headline: str,
        max_workers: int,
        total: int,
        model_labels: list[str],
    ) -> None:
        with self._lock:
            self.status_kind = "running"
            self.started_monotonic = time.perf_counter()
            self.finished_elapsed = None
            self.max_workers = max(1, min(int(max_workers), max(total, 1)))
            self.total = total
            self.headline = headline
            self.error_message = ""
            self._logs = []
            per_model = {
                lbl: {
                    "total": 0,
                    "completed": 0,
                    "failed": 0,
                    "running": 0,
                    "generating": 0,
                    "evaluating": 0,
                    "judging": 0,
                    "avg_latency_ms": 0,
                }
                for lbl in model_labels
            }
            self.latest_progress = BenchmarkProgress(
                phase="starting",
                total=total,
                completed=0,
                failed=0,
                in_flight=0,
                max_workers=self.max_workers,
                elapsed_seconds=0.0,
                message=headline,
                per_model_status=per_model,
                active_items=(),
            )
            self._append_log_locked(headline)
            self._version += 1

    def _append_log_locked(self, msg: str) -> None:
        if not msg:
            return
        stamp = datetime.now().strftime("%H:%M:%S")
        self._logs.append(f"[{stamp}] {msg}")
        if len(self._logs) > 300:
            self._logs = self._logs[-300:]

    def on_progress(self, snap: BenchmarkProgress) -> None:
        with self._lock:
            self.latest_progress = snap
            self.max_workers = snap.max_workers
            self.total = snap.total
            if snap.phase in (
                "starting",
                "generating",
                "judging",
                "completed_item",
                "failed_item",
                "aggregating",
                "cancelled",
                "done",
            ):
                self._append_log_locked(snap.message)
            self._version += 1

    def mark_cancelling(self) -> None:
        with self._lock:
            self.headline = "中断リクエストを送信しました（実行中タスクの終了を待機中...）"
            self._append_log_locked("中断リクエストを送信しました")
            self._version += 1

    def finish_done(self, headline: str) -> None:
        with self._lock:
            self.status_kind = "done"
            self.finished_elapsed = max(0.0, time.perf_counter() - self.started_monotonic)
            self.headline = headline
            self._version += 1

    def finish_cancelled(self, headline: str) -> None:
        with self._lock:
            self.status_kind = "cancelled"
            self.finished_elapsed = max(0.0, time.perf_counter() - self.started_monotonic)
            self.headline = headline
            self._version += 1

    def finish_error(self, err_msg: str) -> None:
        with self._lock:
            self.status_kind = "error"
            self.finished_elapsed = max(0.0, time.perf_counter() - self.started_monotonic)
            self.error_message = err_msg
            self.headline = f"エラー: {err_msg}"
            self._append_log_locked(f"エラー: {err_msg}")
            self._version += 1

    def read_state(self, log_cursor: int) -> tuple[dict[str, Any], list[str], int]:
        with self._lock:
            elapsed = (
                self.finished_elapsed
                if self.finished_elapsed is not None
                else max(0.0, time.perf_counter() - self.started_monotonic)
            )
            new_logs = self._logs[log_cursor:] if log_cursor < len(self._logs) else []
            next_cursor = len(self._logs)
            state = {
                "status_kind": self.status_kind,
                "elapsed": elapsed,
                "max_workers": self.max_workers,
                "total": self.total,
                "headline": self.headline,
                "error_message": self.error_message,
                "progress": self.latest_progress,
                "version": self._version,
            }
            return state, new_logs, next_cursor


class _SimpleTaskTracker:
    """Thread-safe live status tracker for Tab 1 (Check) and Tab 2 (A/B Compare)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status_kind: Literal["idle", "running", "done", "error"] = "idle"
        self.started_monotonic: float = 0.0
        self.finished_elapsed: float | None = None
        self.completed: int = 0
        self.total: int = 1
        self.message: str = ""
        self.mode_label: str = ""

    def start(self, message: str, *, total: int = 1, mode_label: str = "") -> None:
        with self._lock:
            self.status_kind = "running"
            self.started_monotonic = time.perf_counter()
            self.finished_elapsed = None
            self.completed = 0
            self.total = max(1, int(total))
            self.message = message
            self.mode_label = mode_label

    def update(self, completed: int, total: int, message: str) -> None:
        with self._lock:
            self.completed = max(0, int(completed))
            self.total = max(1, int(total))
            self.message = message

    def finish_done(self, message: str) -> None:
        with self._lock:
            self.status_kind = "done"
            self.finished_elapsed = max(0.0, time.perf_counter() - self.started_monotonic)
            self.completed = self.total
            self.message = message

    def finish_error(self, message: str) -> None:
        with self._lock:
            self.status_kind = "error"
            self.finished_elapsed = max(0.0, time.perf_counter() - self.started_monotonic)
            self.message = message

    def read_state(self) -> dict[str, Any]:
        with self._lock:
            elapsed = (
                self.finished_elapsed
                if self.finished_elapsed is not None
                else max(0.0, time.perf_counter() - self.started_monotonic)
            )
            return {
                "status_kind": self.status_kind,
                "elapsed": elapsed,
                "completed": self.completed,
                "total": self.total,
                "message": self.message,
                "mode_label": self.mode_label,
            }


def _evaluate_multi_text(
    raw_input: str,
    genre: Genre,
    audience: str,
    judge_prov: str,
    judge_model: str,
    judge_config: JudgeConfig | None = None,
    *,
    max_workers: int = DEFAULT_MAX_WORKERS,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> CorpusReport:
    chunks = [c.strip() for c in raw_input.split("\n---\n") if c.strip()]
    if not chunks:
        chunks = [raw_input.strip()]
    j_cfg = (
        judge_config
        if judge_config is not None
        else (
            JudgeConfig(provider=judge_prov, model=judge_model.strip() or None)  # type: ignore[arg-type]
            if judge_prov != "none"
            else None
        )
    )
    total = len(chunks)
    effective_workers = min(max(1, int(max_workers)), max(total, 1))
    cb_lock = threading.Lock()
    done_counter = {"n": 0}

    def _eval_chunk(idx: int, ch: str) -> tuple[int, DocumentReport]:
        doc_id = f"Sample_{idx + 1:02d}"
        rep = evaluate_document(
            ch,
            doc_id=doc_id,
            genre=genre,
            audience=audience,
        )
        if j_cfg is not None:
            if progress_callback is not None:
                with cb_lock:
                    progress_callback(done_counter["n"], total, f"LLM採点中: {doc_id}")
            rep = apply_llm_judge_to_document(ch, rep, j_cfg)
        if progress_callback is not None:
            with cb_lock:
                done_counter["n"] += 1
                progress_callback(
                    done_counter["n"],
                    total,
                    f"完了 ({done_counter['n']}/{total}): {doc_id}",
                )
        return idx, rep

    ordered_docs: list[DocumentReport | None] = [None] * total
    if effective_workers > 1 and total > 1:
        with ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="aislop-check") as pool:
            futs = [pool.submit(_eval_chunk, i, ch) for i, ch in enumerate(chunks)]
            for fut in as_completed(futs):
                idx, rep = fut.result()
                ordered_docs[idx] = rep
    else:
        for i, ch in enumerate(chunks):
            idx, rep = _eval_chunk(i, ch)
            ordered_docs[idx] = rep

    docs = [d for d in ordered_docs if d is not None]

    homog = None
    c_metrics: dict[str, Any] = {}
    if len(docs) >= 2:
        if progress_callback is not None:
            progress_callback(total, total, "複数出力の金太郎飴感 (U4) を集計中...")
        homog, c_metrics = evaluate_homogenization(docs, chunks)
    return CorpusReport(documents=docs, homogenization=homog, corpus_metrics=c_metrics)


def _run_compare_evaluation(
    text_a: str,
    text_b: str,
    genre: Genre,
    audience: str,
    judge_config: JudgeConfig | None,
    *,
    check_meaning_preservation: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[DocumentReport, DocumentReport, dict[str, Any] | None, dict[str, Any] | None]:
    total_steps = (5 if check_meaning_preservation else 4) if judge_config is not None else (3 if check_meaning_preservation else 2)
    if progress_callback:
        progress_callback(0, total_steps, "Text_A / Text_B のローカル解析を実行中...")

    ra = evaluate_document(text_a, doc_id="Text_A", genre=genre, audience=audience)
    rb = evaluate_document(text_b, doc_id="Text_B", genre=genre, audience=audience)
    if judge_config is None:
        mp_local = None
        if check_meaning_preservation:
            if progress_callback:
                progress_callback(2, total_steps, "yomiyasu_diff で推敲前後の意味保持を検査中...")
            mp_local = evaluate_revision_meaning_preservation(text_a, text_b, genre=genre, config=None)
        if progress_callback:
            progress_callback(total_steps, total_steps, "ローカル比較が完了しました")
        return ra, rb, None, mp_local

    cb_lock = threading.Lock()
    done_counter = {"n": 1}
    if progress_callback:
        progress_callback(
            1,
            total_steps,
            "LLM個別採点 (A・B) と順序入替ペア判定 (A,B)/(B,A) を並列実行中...",
        )

    def _judge_a() -> DocumentReport:
        res = apply_llm_judge_to_document(text_a, ra, judge_config)
        if progress_callback:
            with cb_lock:
                done_counter["n"] += 1
                progress_callback(done_counter["n"], total_steps, "Text_A のLLM採点が完了")
        return res

    def _judge_b() -> DocumentReport:
        res = apply_llm_judge_to_document(text_b, rb, judge_config)
        if progress_callback:
            with cb_lock:
                done_counter["n"] += 1
                progress_callback(done_counter["n"], total_steps, "Text_B のLLM採点が完了")
        return res

    def _judge_pw() -> dict[str, Any]:
        res = judge_pairwise_position_swapped(
            text_a,
            text_b,
            judge_config,
            genre=genre,
            audience=audience,
            parallel=True,
        )
        if progress_callback:
            with cb_lock:
                done_counter["n"] += 1
                progress_callback(done_counter["n"], total_steps, "順序入替ペア判定 (A,B)/(B,A) が完了")
        return res

    def _judge_mp() -> dict[str, Any]:
        res = evaluate_revision_meaning_preservation(
            text_a,
            text_b,
            genre=genre,
            config=judge_config,
        )
        if progress_callback:
            with cb_lock:
                done_counter["n"] += 1
                progress_callback(done_counter["n"], total_steps, "推敲前後の意味保持ゲート検査が完了")
        return res

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="aislop-cmp") as pool:
        fa = pool.submit(_judge_a)
        fb = pool.submit(_judge_b)
        fpw = pool.submit(_judge_pw)
        fmp = pool.submit(_judge_mp) if check_meaning_preservation else None
        ra = fa.result()
        rb = fb.result()
        pw = fpw.result()
        mp = fmp.result() if fmp is not None else None

    return ra, rb, pw, mp


def _create_inference_params_panel(
    title: str,
    *,
    include_system_prompt: bool = True,
    include_penalties: bool = True,
    compact: bool = False,
) -> dict[str, Any]:
    """Create a collapsible inference parameter customization panel (all model defaults by default)."""
    exp = ui.expansion(f"⚙️ {title}（現在: すべてモデル既定値）", value=False).classes(
        "w-full bg-slate-50 border border-slate-200 rounded-lg"
    )
    fields: dict[str, Any] = {}

    def _safe_read_preview() -> dict[str, Any]:
        extra_preview: dict[str, Any] = {}
        raw_extra = (fields["extra_params"].value or "").strip() if "extra_params" in fields else ""
        if raw_extra:
            try:
                parsed = json.loads(raw_extra)
                if isinstance(parsed, dict):
                    extra_preview = parsed
            except Exception:
                extra_preview = {"_invalid": True}
        try:
            return {
                "temperature": _parse_optional_float(fields["temperature"].value),
                "top_p": _parse_optional_float(fields["top_p"].value),
                "top_k": _parse_optional_int(fields["top_k"].value),
                "max_tokens": _parse_optional_int(fields["max_tokens"].value),
                "reasoning_effort": (fields["reasoning_effort"].value or "").strip() or None,
                "seed": _parse_optional_int(fields["seed"].value),
                "frequency_penalty": (
                    _parse_optional_float(fields["frequency_penalty"].value)
                    if "frequency_penalty" in fields
                    else None
                ),
                "presence_penalty": (
                    _parse_optional_float(fields["presence_penalty"].value)
                    if "presence_penalty" in fields
                    else None
                ),
                "extra_params": extra_preview,
                "system_prompt": (
                    (fields["system_prompt"].value or "").strip()
                    if "system_prompt" in fields
                    else ""
                ),
            }
        except Exception:
            return {}

    def _update_header() -> None:
        summary = _format_inference_params_summary(_safe_read_preview())
        exp.text = f"⚙️ {title}（現在: {summary}）"

    with exp:
        ui.label(
            "空欄または「モデル既定」の項目はAPIリクエストへ送信せず、各モデルのデフォルト値で推論します。"
            "（GPT-6系 / Claude 5.5系 / Gemini 4系などの最新推論モデルでは既定値のまま実行するのが推奨です）"
        ).classes("text-xs text-slate-600 mb-2")

        cols = 3 if not compact else 3
        with ui.grid(columns=cols).classes("w-full gap-3"):
            fields["reasoning_effort"] = ui.select(
                _REASONING_EFFORT_OPTIONS,
                value="",
                label="推論の深さ (Reasoning / Thinking Effort)",
                on_change=lambda _: _update_header(),
            ).props("outlined dense")
            fields["temperature"] = ui.number(
                label="Temperature",
                value=None,
                min=0.0,
                max=2.0,
                step=0.1,
                placeholder="モデル既定",
                on_change=lambda _: _update_header(),
            ).props("clearable outlined dense")
            fields["top_p"] = ui.number(
                label="Top-P",
                value=None,
                min=0.0,
                max=1.0,
                step=0.05,
                placeholder="モデル既定",
                on_change=lambda _: _update_header(),
            ).props("clearable outlined dense")
            fields["top_k"] = ui.number(
                label="Top-K (Gemini / Claude / Ollama)",
                value=None,
                min=1,
                max=500,
                step=1,
                precision=0,
                placeholder="モデル既定",
                on_change=lambda _: _update_header(),
            ).props("clearable outlined dense")
            fields["max_tokens"] = ui.number(
                label="Max Tokens (最大出力トークン)",
                value=None,
                min=1,
                max=128000,
                step=256,
                precision=0,
                placeholder="モデル既定 (Anthropicは8192)",
                on_change=lambda _: _update_header(),
            ).props("clearable outlined dense")
            fields["seed"] = ui.number(
                label="Seed (乱数シード)",
                value=None,
                step=1,
                precision=0,
                placeholder="モデル既定",
                on_change=lambda _: _update_header(),
            ).props("clearable outlined dense")
            if include_penalties:
                fields["frequency_penalty"] = ui.number(
                    label="Frequency Penalty (OpenAI / Gemini)",
                    value=None,
                    min=-2.0,
                    max=2.0,
                    step=0.1,
                    placeholder="モデル既定",
                    on_change=lambda _: _update_header(),
                ).props("clearable outlined dense")
                fields["presence_penalty"] = ui.number(
                    label="Presence Penalty (OpenAI / Gemini)",
                    value=None,
                    min=-2.0,
                    max=2.0,
                    step=0.1,
                    placeholder="モデル既定",
                    on_change=lambda _: _update_header(),
                ).props("clearable outlined dense")
            fields["timeout_seconds"] = ui.number(
                label="Timeout (秒)",
                value=120,
                min=10,
                max=600,
                step=10,
                precision=0,
            ).props("outlined dense")

        if include_system_prompt:
            fields["system_prompt"] = ui.textarea(
                label="システムプロンプト（任意・空欄で既定）",
                placeholder="例: 簡潔で自然な日本語で回答してください。",
                on_change=lambda _: _update_header(),
            ).classes("w-full mt-2").props("rows=2 outlined dense")

        fields["extra_params"] = ui.input(
            label="追加JSONパラメータ（任意・上級者向け）",
            placeholder='例: {"verbosity": "low"} または {"thinking": {"type": "between_tools"}}',
            on_change=lambda _: _update_header(),
        ).classes("w-full mt-2").props("clearable outlined dense")

        def reset_defaults() -> None:
            fields["reasoning_effort"].value = ""
            fields["temperature"].value = None
            fields["top_p"].value = None
            fields["top_k"].value = None
            fields["max_tokens"].value = None
            fields["seed"].value = None
            if "frequency_penalty" in fields:
                fields["frequency_penalty"].value = None
            if "presence_penalty" in fields:
                fields["presence_penalty"].value = None
            fields["timeout_seconds"].value = 120
            if "system_prompt" in fields:
                fields["system_prompt"].value = ""
            fields["extra_params"].value = ""
            _update_header()

        with ui.row().classes("w-full justify-end mt-2"):
            ui.button(
                "すべてモデル既定値にリセット",
                on_click=reset_defaults,
            ).props("flat size=sm color=primary")

    def read_params() -> dict[str, Any]:
        return _build_inference_params_dict(
            temperature=fields["temperature"].value,
            top_p=fields["top_p"].value,
            top_k=fields["top_k"].value,
            max_tokens=fields["max_tokens"].value,
            reasoning_effort=fields["reasoning_effort"].value,
            seed=fields["seed"].value,
            frequency_penalty=fields["frequency_penalty"].value if "frequency_penalty" in fields else None,
            presence_penalty=fields["presence_penalty"].value if "presence_penalty" in fields else None,
            extra_params_json=fields["extra_params"].value,
            system_prompt=fields["system_prompt"].value if "system_prompt" in fields else "",
            timeout_seconds=fields["timeout_seconds"].value,
        )

    return {
        "expansion": exp,
        "read": read_params,
        "reset": reset_defaults,
        "fields": fields,
    }


def _create_judge_selector(label: str = "オプションLLM採点") -> dict[str, Any]:
    """Create a reusable Judge provider + latest model selector + optional inference params."""
    with ui.column().classes("w-full gap-2"):
        with ui.row().classes("w-full gap-3 items-end flex-wrap"):
            prov_sel = ui.select(
                _JUDGE_OPTIONS,
                value="none",
                label=label,
            ).classes("w-64")
            model_sel = ui.select(
                {},
                value=None,
                label="採点モデル（最新主要モデル）",
            ).classes("w-96")
            custom_inp = ui.input(
                label="カスタム採点モデルID",
                placeholder="例: openai/gpt-6.1-terra / gemini-4-neon / gpt-6.2-sol",
            ).classes("w-64")

        endpoint_hint = ui.label("").classes("text-xs text-slate-500")

        params_box = ui.column().classes("w-full")
        with params_box:
            judge_params_panel = _create_inference_params_panel(
                "採点LLMの推論パラメータ",
                include_system_prompt=False,
                include_penalties=False,
                compact=True,
            )

    def _sync_visibility() -> None:
        prov = prov_sel.value
        is_active = prov != "none"
        model_sel.set_visibility(is_active)
        params_box.set_visibility(is_active)
        custom_inp.set_visibility(is_active and model_sel.value == _CUSTOM_MODEL_KEY)
        endpoint_hint.set_visibility(is_active)
        if is_active and prov in MODEL_CATALOG:
            st = get_provider_status(prov)  # type: ignore[arg-type]
            if st.configured:
                auth_txt = st.key_source or "カスタムURL"
                endpoint_hint.text = f"接続先: {st.effective_base_url}（認証: {auth_txt}）"
                endpoint_hint.classes(remove="text-amber-700", add="text-slate-500")
            else:
                endpoint_hint.text = f"⚠️ キー未設定（接続先既定: {st.effective_base_url}）— .env にAPIキーを設定してください"
                endpoint_hint.classes(remove="text-slate-500", add="text-amber-700")
        else:
            endpoint_hint.text = ""

    def _on_provider_change(_: Any = None) -> None:
        prov = prov_sel.value
        if prov in MODEL_CATALOG:
            opts = _get_judge_model_dropdown_options(prov)
            default_mid = DEFAULT_MODELS[prov]  # type: ignore[index]
            model_sel.set_options(opts, value=default_mid)
        else:
            model_sel.set_options({}, value=None)
        custom_inp.value = ""
        _sync_visibility()

    prov_sel.on_value_change(_on_provider_change)
    model_sel.on_value_change(lambda _: _sync_visibility())
    _sync_visibility()

    def get_config() -> JudgeConfig | None:
        if prov_sel.value == "none":
            return None
        params = judge_params_panel["read"]()
        return _build_judge_config(
            prov_sel.value,
            model_sel.value,
            custom_inp.value or "",
            params,
        )

    return {
        "provider_select": prov_sel,
        "model_select": model_sel,
        "custom_input": custom_inp,
        "params_panel": judge_params_panel,
        "get_config": get_config,
    }


def _render_corpus_cards(container: ui.element, corpus: CorpusReport) -> None:
    container.clear()
    with container:
        if len(corpus.documents) >= 2 and corpus.homogenization is not None:
            u4 = corpus.homogenization
            col, label = _GRADE_BADGE[u4.grade]
            with ui.card().classes("w-full border-l-4 border-indigo-500 bg-slate-50"):
                with ui.row().classes("items-center justify-between w-full"):
                    ui.label(f"補助診断: 複数出力の多様性・均質化 (U4) — {len(corpus.documents)}件比較").classes("text-lg font-bold")
                    ui.badge(f"{u4.score:.2f} / 2.00  {label}", color=col).classes("text-sm px-3 py-1")
                ui.label(u4.summary).classes("text-sm text-slate-700")
                m = u4.metrics
                ui.label(
                    f"冒頭類似度: {m.get('opener_similarity_mean', 0):.2f} | "
                    f"構文型重複: {m.get('syntactic_pos_overlap', 0):.2f} | "
                    f"2-gram多様性: {m.get('distinct_bigram_ratio', 0):.2f} | "
                    f"内容類似度: {m.get('content_tfidf_cosine', 0):.2f}"
                ).classes("text-xs text-slate-500")

        for doc in corpus.documents:
            with ui.card().classes("w-full p-4"):
                with ui.row().classes("items-center justify-between w-full"):
                    ui.label(
                        f"📄 {doc.doc_id}  （言語: {doc.language} / ジャンル: {doc.genre} / "
                        f"{doc.char_count}字・{doc.sentence_count}文）"
                    ).classes("text-base font-bold")
                    if doc.quality_gate.passed:
                        ui.badge("前提ゲート: 合格", color="green")
                    else:
                        ui.badge(f"前提ゲート: 不合格 ({', '.join(doc.quality_gate.issues)})", color="red")

                diag = doc.diagnostic_signals or {}
                diag_txt = (
                    f"補助診断（非減点）: 文長平均={diag.get('sentence_length_mean', 0):.1f} / "
                    f"文長CV={diag.get('sentence_length_cv', 0):.2f} / "
                    f"語彙MATTR={diag.get('lexical_mattr', 0):.2f}"
                )
                if "yomiyasu_version" in diag:
                    diag_txt += f" / yomiyasu候補={diag.get('yomiyasu_total_candidates', 0)}件 (v{diag.get('yomiyasu_version', '')})"
                ui.label(diag_txt).classes("text-xs text-slate-500")

                with ui.grid(columns=2).classes("w-full gap-3 mt-2"):
                    for cid, cs in doc.criteria.items():
                        col, badge_txt = _GRADE_BADGE[cs.grade]
                        scope_tag = (
                            "コア4軸"
                            if cs.scope == "core"
                            else ("場面適合" if cs.scope == "conditional" else "補助診断")
                        )
                        with ui.card().classes("p-3 bg-gray-50"):
                            with ui.row().classes("items-center justify-between w-full"):
                                ui.label(f"[{scope_tag}] {cid}: {cs.name}").classes("font-semibold text-sm")
                                ui.badge(f"{cs.score:.2f} ({badge_txt})", color=col)
                            ui.linear_progress(value=round(cs.score / 2.0, 3), show_value=False, color=col).classes("my-1")
                            ui.label(cs.summary).classes("text-xs text-gray-700")
                            m_str = " / ".join(f"{k}={v}" for k, v in list(cs.metrics.items())[:4])
                            ui.label(m_str).classes("text-xs text-gray-500")

                if doc.findings:
                    ui.separator().classes("my-2")
                    ui.label(f"🔍 検出された読みづらさ候補 ({len(doc.findings)}件)").classes("font-semibold text-sm")
                    for f in doc.findings[:15]:
                        f_col = "red" if f.severity == "high" else ("orange" if f.severity == "warning" else "blue")
                        with ui.row().classes("w-full items-start gap-2 py-1 border-b border-gray-100"):
                            ui.badge(f"{f.criterion_id} (L{f.line})", color=f_col)
                            with ui.column().classes("gap-0 flex-1"):
                                ui.label(f"{f.label} — 「{f.excerpt}」").classes("text-sm font-medium")
                                ui.label(f.message).classes("text-xs text-gray-600")
                                if f.suggestion:
                                    ui.label(f"💡 改善案: {f.suggestion}").classes("text-xs text-emerald-700")


def create_web_app(leaderboard_path: str | Path = DEFAULT_LEADERBOARD_PATH) -> None:
    """Register NiceGUI routes on the global NiceGUI app."""
    lb_store = LeaderboardStore(leaderboard_path)

    @ui.page("/")
    def index_page() -> None:
        ui.page_title("aislop-eval | 日本語ネイティブ読みやすさ評価ダッシュボード")

        with ui.header().classes("bg-slate-900 text-white items-center justify-between px-6 py-3"):
            with ui.row().classes("items-center gap-3"):
                ui.label("aislop-eval").classes("text-xl font-bold tracking-wide")
                ui.badge("コア4軸 L1–L4 ＋ 条件付き P1", color="indigo")
            ui.label("文法は正しいのに『わかりづらい・よみづらい』を測るネイティブ読みやすさ評価基盤").classes("text-xs text-slate-300")

        with ui.tabs().classes("w-full bg-slate-100 px-4") as tabs:
            tab_check = ui.tab("check", label="📝 テキスト診断")
            tab_compare = ui.tab("compare", label="⚖️ A/B 比較")
            tab_run = ui.tab("run", label="🚀 モデル生成＆ベンチ")
            tab_lb = ui.tab("leaderboard", label="🏆 リーダーボード")
            tab_ds = ui.tab("datasets", label="📚 評価データセット")

        with ui.tab_panels(tabs, value=tab_check).classes("w-full max-w-6xl mx-auto p-4"):
            # ==============================================================
            # Tab 1: Quick Check (Single or Multiple Texts)
            # ==============================================================
            with ui.tab_panel(tab_check):
                ui.label("単一または複数のテキストを診断（`---` 行で区切ると複数出力の『金太郎飴感 U4』も同時計測）").classes(
                    "text-sm text-gray-600 mb-2"
                )
                check_input = ui.textarea(
                    label="評価対象テキスト",
                    placeholder="ここに評価したい文章を貼り付けてください（複数回答を比べる場合は改行して --- で区切ります）",
                    value=_SAMPLE_SLOP_JA,
                ).classes("w-full").props("rows=8 outlined")

                with ui.row().classes("w-full gap-2 my-1"):
                    ui.button(
                        "AIっぽい例文を入れる",
                        on_click=lambda: setattr(check_input, "value", _SAMPLE_SLOP_JA),
                    ).props("outline size=sm")
                    ui.button(
                        "自然な例文を入れる",
                        on_click=lambda: setattr(check_input, "value", _SAMPLE_NATURAL_JA),
                    ).props("outline size=sm")
                    ui.button(
                        "クリア",
                        on_click=lambda: setattr(check_input, "value", ""),
                    ).props("flat size=sm")

                with ui.row().classes("w-full gap-4 items-end my-2"):
                    c_genre = ui.select(_GENRE_OPTIONS, value="essay", label="想定ジャンル").classes("w-56")
                    c_aud = ui.input(label="想定する相手・場面（任意）", placeholder="例: 親しい同僚へのチャット").classes("w-64")

                c_judge_ctrl = _create_judge_selector("オプションLLM採点")

                last_check_corpus: dict[str, CorpusReport | None] = {"val": None}
                check_tracker = _SimpleTaskTracker()
                check_run_guard = {"active": False}

                with ui.row().classes("gap-3 my-2 items-center"):
                    check_run_btn = ui.button("評価を実行", color="primary")
                    check_dl_btn = ui.button("MarkdownレポートをDL").props("outline")

                check_status_card = ui.card().classes(
                    "w-full p-3 bg-indigo-50/60 border border-indigo-200 shadow-none"
                )
                check_status_card.set_visibility(False)
                with check_status_card:
                    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                        with ui.row().classes("items-center gap-2"):
                            check_spinner = ui.spinner("dots", size="sm", color="primary")
                            check_badge = ui.badge("待機中", color="indigo")
                            check_msg_lbl = ui.label("").classes("text-sm font-medium text-slate-800")
                        check_time_lbl = ui.label("").classes("text-xs font-mono text-slate-600")
                    check_progress_bar = ui.linear_progress(value=0.0, show_value=False, color="primary").classes(
                        "w-full mt-1"
                    )

                def _sync_check_status() -> None:
                    st = check_tracker.read_state()
                    kind = st["status_kind"]
                    elapsed_txt = _format_elapsed_ja(st["elapsed"])
                    ratio = st["completed"] / max(st["total"], 1)
                    check_progress_bar.value = round(min(1.0, max(0.0, ratio)), 3)
                    check_msg_lbl.text = st["message"]
                    check_time_lbl.text = f"進捗 {st['completed']}/{st['total']} ｜ 経過 {elapsed_txt}"
                    if kind == "running":
                        check_spinner.set_visibility(True)
                        check_badge.text = st["mode_label"] or "実行中"
                        check_badge.set_background_color("indigo")
                        check_progress_bar.props("color=primary")
                    elif kind == "done":
                        check_spinner.set_visibility(False)
                        check_badge.text = "完了"
                        check_badge.set_background_color("green")
                        check_progress_bar.value = 1.0
                        check_progress_bar.props("color=green")
                    elif kind == "error":
                        check_spinner.set_visibility(False)
                        check_badge.text = "エラー"
                        check_badge.set_background_color("red")
                        check_progress_bar.props("color=red")

                check_timer = ui.timer(0.25, _sync_check_status, active=False)
                check_results_box = ui.column().classes("w-full gap-4 mt-3")

                async def on_run_check() -> None:
                    if check_run_guard["active"]:
                        ui.notify("現在テキスト診断を実行中です", type="info")
                        return
                    if not check_input.value.strip():
                        ui.notify("テキストを入力してください", type="warning")
                        return
                    try:
                        j_cfg = c_judge_ctrl["get_config"]()
                    except Exception as exc:
                        ui.notify(f"パラメータ設定エラー: {exc}", type="negative")
                        return

                    chunks_preview = [c.strip() for c in check_input.value.split("\n---\n") if c.strip()] or [
                        check_input.value.strip()
                    ]
                    n_chunks = len(chunks_preview)
                    eff_workers = min(DEFAULT_MAX_WORKERS, max(n_chunks, 1))
                    mode_lbl = f"並列実行中 ({eff_workers}並列)" if eff_workers > 1 else "実行中"
                    init_msg = (
                        f"{n_chunks}件のテキストを解析・LLM採点中..."
                        if j_cfg is not None
                        else f"{n_chunks}件のテキストをローカル解析中..."
                    )

                    check_run_guard["active"] = True
                    check_run_btn.disable()
                    check_run_btn.props(add="loading")
                    check_status_card.set_visibility(True)
                    check_tracker.start(init_msg, total=n_chunks, mode_label=mode_lbl)
                    _sync_check_status()
                    check_timer.activate()
                    try:
                        corpus = await asyncio.to_thread(
                            _evaluate_multi_text,
                            check_input.value,
                            c_genre.value,
                            c_aud.value,
                            c_judge_ctrl["provider_select"].value,
                            "",
                            j_cfg,
                            max_workers=DEFAULT_MAX_WORKERS,
                            progress_callback=check_tracker.update,
                        )
                        last_check_corpus["val"] = corpus
                        _render_corpus_cards(check_results_box, corpus)
                        check_tracker.finish_done(f"{len(corpus.documents)}件の診断が完了しました")
                        ui.notify("評価が完了しました", type="positive")
                    except Exception as exc:
                        check_tracker.finish_error(f"エラー: {exc}")
                        ui.notify(f"エラー: {exc}", type="negative")
                    finally:
                        check_timer.deactivate()
                        _sync_check_status()
                        check_run_btn.props(remove="loading")
                        check_run_btn.enable()
                        check_run_guard["active"] = False

                def on_download_md() -> None:
                    if not last_check_corpus["val"]:
                        ui.notify("先に『評価を実行』してください", type="warning")
                        return
                    md = render_markdown_report(last_check_corpus["val"])
                    ui.download(md.encode("utf-8"), "aislop_eval_report.md")

                check_run_btn.on_click(on_run_check)
                check_dl_btn.on_click(on_download_md)

            # ==============================================================
            # Tab 2: Pairwise A/B Compare
            # ==============================================================
            with ui.tab_panel(tab_compare):
                ui.label("2つの文章（モデルA vs B、または推敲前 vs 推敲後）を読みやすさ軸 L1〜L4（＋P1）で横並び比較します。").classes(
                    "text-sm text-gray-600 mb-2"
                )
                with ui.grid(columns=2).classes("w-full gap-4"):
                    cmp_a = ui.textarea(label="テキスト A（例：推敲前 / モデルA）", value=_SAMPLE_SLOP_JA).props("rows=8 outlined")
                    cmp_b = ui.textarea(label="テキスト B（例：推敲後 / モデルB）", value=_SAMPLE_NATURAL_JA).props("rows=8 outlined")

                with ui.row().classes("w-full gap-4 items-end my-2 flex-wrap"):
                    cmp_genre = ui.select(_GENRE_OPTIONS, value="tech", label="想定ジャンル").classes("w-56")
                    cmp_aud = ui.input(label="想定読者・場面（入力時P1有効）", placeholder="例: 取引先担当者 / 開発チーム").classes("w-64")
                    cmp_revision = ui.checkbox("推敲前後比較（yomiyasu_diff 意味保持ゲートを実行）", value=False)

                cmp_judge_ctrl = _create_judge_selector("順序入替LLMペア判定")

                cmp_tracker = _SimpleTaskTracker()
                cmp_run_guard = {"active": False}

                with ui.row().classes("gap-3 my-2 items-center"):
                    cmp_run_btn = ui.button("A vs B を比較する", color="primary")
                    ui.button(
                        "ブラインド人間採点シートをDL",
                        on_click=lambda: ui.download(
                            generate_blind_human_sheet(
                                [("Text_A", cmp_a.value), ("Text_B", cmp_b.value)],
                                genre=cmp_genre.value,
                                audience=cmp_aud.value,
                            )[0].encode("utf-8"),
                            "blind_eval_sheet.md",
                        ),
                    ).props("outline")

                cmp_status_card = ui.card().classes(
                    "w-full p-3 bg-indigo-50/60 border border-indigo-200 shadow-none"
                )
                cmp_status_card.set_visibility(False)
                with cmp_status_card:
                    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                        with ui.row().classes("items-center gap-2"):
                            cmp_spinner = ui.spinner("dots", size="sm", color="primary")
                            cmp_badge = ui.badge("待機中", color="indigo")
                            cmp_msg_lbl = ui.label("").classes("text-sm font-medium text-slate-800")
                        cmp_time_lbl = ui.label("").classes("text-xs font-mono text-slate-600")
                    cmp_progress_bar = ui.linear_progress(value=0.0, show_value=False, color="primary").classes(
                        "w-full mt-1"
                    )

                def _sync_cmp_status() -> None:
                    st = cmp_tracker.read_state()
                    kind = st["status_kind"]
                    elapsed_txt = _format_elapsed_ja(st["elapsed"])
                    ratio = st["completed"] / max(st["total"], 1)
                    cmp_progress_bar.value = round(min(1.0, max(0.0, ratio)), 3)
                    cmp_msg_lbl.text = st["message"]
                    cmp_time_lbl.text = f"工程 {st['completed']}/{st['total']} ｜ 経過 {elapsed_txt}"
                    if kind == "running":
                        cmp_spinner.set_visibility(True)
                        cmp_badge.text = st["mode_label"] or "実行中"
                        cmp_badge.set_background_color("indigo")
                        cmp_progress_bar.props("color=primary")
                    elif kind == "done":
                        cmp_spinner.set_visibility(False)
                        cmp_badge.text = "完了"
                        cmp_badge.set_background_color("green")
                        cmp_progress_bar.value = 1.0
                        cmp_progress_bar.props("color=green")
                    elif kind == "error":
                        cmp_spinner.set_visibility(False)
                        cmp_badge.text = "エラー"
                        cmp_badge.set_background_color("red")
                        cmp_progress_bar.props("color=red")

                cmp_timer = ui.timer(0.25, _sync_cmp_status, active=False)
                cmp_box = ui.column().classes("w-full gap-3 mt-3")

                async def on_run_compare() -> None:
                    if cmp_run_guard["active"]:
                        ui.notify("現在 A/B 比較を実行中です", type="info")
                        return
                    try:
                        jcfg = cmp_judge_ctrl["get_config"]()
                    except Exception as exc:
                        ui.notify(f"パラメータ設定エラー: {exc}", type="negative")
                        return

                    cmp_run_guard["active"] = True
                    cmp_run_btn.disable()
                    cmp_run_btn.props(add="loading")
                    cmp_status_card.set_visibility(True)
                    cmp_tracker.start(
                        "A/B 比較を実行中...",
                        total=4 if jcfg is not None else 2,
                        mode_label="並列LLM比較中" if jcfg is not None else "ローカル比較中",
                    )
                    _sync_cmp_status()
                    cmp_timer.activate()
                    try:
                        ra, rb, pw, mp = await asyncio.to_thread(
                            _run_compare_evaluation,
                            cmp_a.value,
                            cmp_b.value,
                            cmp_genre.value,
                            cmp_aud.value,
                            jcfg,
                            check_meaning_preservation=bool(cmp_revision.value),
                            progress_callback=cmp_tracker.update,
                        )
                        cmp_box.clear()
                        with cmp_box:
                            if mp:
                                mp_bg = "bg-emerald-50 border-emerald-300" if mp.get("passed") else "bg-rose-50 border-rose-300"
                                mp_badge_col = "green" if mp.get("passed") else "red"
                                mp_badge_txt = "意味保持: 合格" if mp.get("passed") else "意味保持: 要確認"
                                with ui.card().classes(f"w-full border p-3 {mp_bg}"):
                                    with ui.row().classes("items-center justify-between w-full"):
                                        ui.label(f"🛡️ 推敲前後 意味保持ゲート ({mp.get('source', 'local')})").classes("font-bold text-sm")
                                        ui.badge(mp_badge_txt, color=mp_badge_col)
                                    ui.label(str(mp.get("summary", ""))).classes("text-xs text-slate-700")
                                    for r in ((mp.get("local_diff") or {}).get("risks") or [])[:6]:
                                        r_col = "text-rose-700" if r.get("high_risk") else "text-amber-800"
                                        ui.label(f"• {r.get('message', '')}").classes(f"text-xs {r_col}")

                            rows = []
                            all_keys = list(ra.criteria.keys())
                            for k in rb.criteria:
                                if k not in all_keys:
                                    all_keys.append(k)
                            for cid in all_keys:
                                ca = ra.criteria.get(cid)
                                cb = rb.criteria.get(cid)
                                cname = (ca or cb).name if (ca or cb) else cid
                                sa = ca.score if ca else 0.0
                                sb = cb.score if cb else 0.0
                                diff = round(sb - sa, 2)
                                win = "同等" if abs(diff) < 0.10 else ("B が読みやすい" if diff > 0 else "A が読みやすい")
                                rows.append(
                                    {
                                        "id": cid,
                                        "name": cname,
                                        "score_a": f"{sa:.2f}" if ca else "-",
                                        "score_b": f"{sb:.2f}" if cb else "-",
                                        "diff": f"{diff:+.2f}" if (ca and cb) else "-",
                                        "winner": win if (ca and cb) else "-",
                                    }
                                )
                            ui.table(
                                columns=[
                                    {"name": "id", "label": "ID", "field": "id", "align": "left"},
                                    {"name": "name", "label": "評価軸", "field": "name", "align": "left"},
                                    {"name": "score_a", "label": "A スコア", "field": "score_a", "align": "right"},
                                    {"name": "score_b", "label": "B スコア", "field": "score_b", "align": "right"},
                                    {"name": "diff", "label": "差分 (B - A)", "field": "diff", "align": "right"},
                                    {"name": "winner", "label": "判定", "field": "winner", "align": "center"},
                                ],
                                rows=rows,
                                row_key="id",
                            ).classes("w-full")

                            if pw:
                                with ui.card().classes("w-full bg-cyan-50 p-3"):
                                    ui.label(
                                        f"LLM順序入替ペア判定勝者: {pw['winner']} "
                                        f"(位置バイアス検知: {pw['position_bias_detected']})"
                                    ).classes("font-bold")
                                    ui.label(f"(A,B)順: {pw['reason_ab']}").classes("text-xs")
                                    ui.label(f"(B,A)順: {pw['reason_ba']}").classes("text-xs")
                        cmp_tracker.finish_done("A vs B 比較が完了しました")
                        ui.notify("A vs B 比較が完了しました", type="positive")
                    except Exception as exc:
                        cmp_tracker.finish_error(f"比較エラー: {exc}")
                        ui.notify(f"比較エラー: {exc}", type="negative")
                    finally:
                        cmp_timer.deactivate()
                        _sync_cmp_status()
                        cmp_run_btn.props(remove="loading")
                        cmp_run_btn.enable()
                        cmp_run_guard["active"] = False

                cmp_run_btn.on_click(on_run_compare)

            # ==============================================================
            # Tab 3: Generate & Benchmark Models via API
            # ==============================================================
            with ui.tab_panel(tab_run):
                ui.label(
                    "Google・OpenAI・Anthropic・OpenRouter の主要モデル（またはカスタム／Ollamaモデル）を選んで課題文を生成し、"
                    "全基準の評価とリーダーボード記録を一括実行します。"
                ).classes("text-sm text-gray-600 mb-2")

                # --- Connection / .env Live Diagnostics Bar ---
                env_status_box = ui.column().classes("w-full gap-1.5 mb-3")

                # --- 4-Provider Major Model Picker ---
                selected_preset_state: set[str] = set(_default_selected_cloud_specs())
                model_checkboxes: dict[str, Any] = {}
                provider_cards_box: Any = None
                selected_summary_box: Any = None
                r_custom_targets: Any = None

                def _ordered_selected_presets() -> list[str]:
                    ordered = [
                        preset.spec
                        for prov in CLOUD_PROVIDERS
                        for preset in MODEL_CATALOG[prov]
                        if preset.spec in selected_preset_state
                    ]
                    for sp in sorted(selected_preset_state):
                        if sp not in ordered:
                            ordered.append(sp)
                    return ordered

                def _refresh_selected_summary() -> None:
                    if selected_summary_box is None:
                        return
                    custom_val = r_custom_targets.value if r_custom_targets is not None else ""
                    chosen = _collect_target_specs(
                        _ordered_selected_presets(),
                        custom_val or "",
                    )
                    selected_summary_box.clear()
                    with selected_summary_box:
                        ui.label(f"選択中のモデル ({len(chosen)}件):").classes("text-xs font-semibold text-slate-600")
                        if not chosen:
                            ui.label("未選択（上のチェックボックスか下のカスタム欄で1つ以上選択してください）").classes(
                                "text-xs text-amber-700"
                            )
                        else:
                            for sp in chosen:
                                disp, badge_col, is_ok = _preview_target_spec_badge(sp)
                                props = "outline" if is_ok else ""
                                ui.badge(disp, color=badge_col).props(props)

                def _on_checkbox_toggle(spec: str, checked: bool) -> None:
                    if checked:
                        selected_preset_state.add(spec)
                    else:
                        selected_preset_state.discard(spec)
                    _refresh_selected_summary()

                def _apply_preset_selection(specs_to_select: tuple[str, ...]) -> None:
                    selected_preset_state.clear()
                    selected_preset_state.update(specs_to_select)
                    for sp, cb in model_checkboxes.items():
                        cb.value = sp in selected_preset_state
                    _refresh_selected_summary()

                def _render_provider_cards(diag: dict[str, Any]) -> None:
                    if provider_cards_box is None:
                        return
                    provider_cards_box.clear()
                    model_checkboxes.clear()
                    statuses = diag["providers"]
                    with provider_cards_box:
                        with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 gap-3"):
                            for prov in CLOUD_PROVIDERS:
                                border_cls, _ = _PROVIDER_ACCENT[prov]
                                st = statuses[prov]
                                with ui.card().classes(f"w-full p-3 border-t-4 {border_cls} bg-white"):
                                    with ui.row().classes("w-full items-center justify-between gap-2 mb-0.5"):
                                        ui.label(PROVIDER_LABELS[prov]).classes("text-sm font-bold text-slate-800")
                                        if st.configured and st.key_source:
                                            ui.badge("設定済", color="green").props("dense")
                                        elif st.configured:
                                            ui.badge("カスタムURL設定済", color="teal").props("dense")
                                        else:
                                            ui.badge("キー未設定 (.env)", color="grey").props("dense outline")

                                    conn_parts = [f"接続先: {st.endpoint_host}"]
                                    if st.key_source:
                                        conn_parts.append(st.key_source)
                                    elif st.is_custom_base_url and st.base_url_source:
                                        conn_parts.append(st.base_url_source)
                                    ui.label(" / ".join(conn_parts)).classes(
                                        "text-[11px] font-mono text-slate-500 mb-1.5 break-all"
                                    )

                                    for warn_msg in st.warnings:
                                        ui.label(f"⚠️ {warn_msg}").classes(
                                            "text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1 mb-1.5"
                                        )

                                    with ui.column().classes("w-full gap-1"):
                                        for preset in MODEL_CATALOG[prov]:
                                            with ui.row().classes("w-full items-start gap-1 no-wrap py-0.5"):
                                                cb = ui.checkbox(
                                                    value=(preset.spec in selected_preset_state),
                                                    on_change=lambda e, s=preset.spec: _on_checkbox_toggle(s, bool(e.value)),
                                                ).props("dense")
                                                model_checkboxes[preset.spec] = cb
                                                with ui.column().classes("gap-0 flex-1 min-w-0"):
                                                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                                                        ui.label(preset.display_name).classes("text-xs font-semibold text-slate-800")
                                                        ui.label(preset.model_id).classes("text-[11px] font-mono text-slate-400")
                                                    ui.label(preset.description).classes("text-[11px] text-slate-500 leading-tight")

                def _refresh_env_and_cards(*, notify_msg: str | None = None) -> None:
                    diag = get_env_diagnostics()
                    env_status_box.clear()
                    with env_status_box:
                        with ui.row().classes(
                            "w-full items-center justify-between flex-wrap gap-2 bg-slate-50 border border-slate-200 rounded-lg px-3 py-2"
                        ):
                            dotenv_badge_txt = (
                                f".env 読み込み済（編集時は自動反映）: {Path(diag['dotenv_path']).name}"
                                if diag["dotenv_exists"]
                                else ".env 未検出（環境変数のみ参照）"
                            )
                            ui.label(f"🔑 {dotenv_badge_txt}").classes("text-xs text-slate-700")
                            with ui.row().classes("gap-2"):
                                ui.button(
                                    "🔄 .env を再読み込み",
                                    on_click=lambda: _on_reload_dotenv(override_shell=False),
                                ).props("outline size=sm color=primary")

                        shadowed = diag["shadowed_vars"]
                        if shadowed:
                            with ui.card().classes("w-full p-2.5 bg-amber-50 border border-amber-300 shadow-none"):
                                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                                    with ui.column().classes("gap-0.5 flex-1"):
                                        ui.label(
                                            "⚠️ 既存のシェル環境変数が .env の設定を上書きしています（既定ではシェル側が優先されます）:"
                                        ).classes("text-xs font-semibold text-amber-900")
                                        for item in shadowed:
                                            ui.label(
                                                f"• {item['key']}: シェル={item['shell_preview']}  /  .env={item['dotenv_preview']}"
                                            ).classes("text-[11px] font-mono text-amber-800")
                                    ui.button(
                                        ".env の値で上書き反映",
                                        on_click=lambda: _on_reload_dotenv(override_shell=True),
                                    ).props("unelevated size=sm color=amber-9")

                    _render_provider_cards(diag)
                    if notify_msg:
                        ui.notify(notify_msg, type="info")

                def _on_reload_dotenv(*, override_shell: bool) -> None:
                    res = reload_dotenv(override_shell=override_shell)
                    updated = res.get("updated") or []
                    removed = res.get("removed") or []
                    if override_shell:
                        msg = (
                            f".env の値で上書き反映しました（更新: {', '.join(updated)}）"
                            if updated
                            else ".env の内容と一致しています"
                        )
                    else:
                        changes = [f"+{k}" for k in updated] + [f"-{k}" for k in removed]
                        msg = (
                            f".env を再読み込みしました（変更: {', '.join(changes)}）"
                            if changes
                            else ".env を再確認しました（差分なし）"
                        )
                    _refresh_env_and_cards(notify_msg=msg)

                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-2"):
                    ui.label("1. 生成対象モデルを選択（複数選択で横並び比較）").classes("text-sm font-bold text-slate-800")
                    with ui.row().classes("gap-2 flex-wrap"):
                        ui.button(
                            "3社バランス主力セット",
                            on_click=lambda: _apply_preset_selection(_QUICK_PRESET_BALANCED),
                        ).props("outline size=sm color=primary")
                        ui.button(
                            "3社フラッグシップセット",
                            on_click=lambda: _apply_preset_selection(_QUICK_PRESET_FLAGSHIP),
                        ).props("outline size=sm color=indigo")
                        ui.button(
                            "OpenRouter 3社比較セット",
                            on_click=lambda: _apply_preset_selection(_QUICK_PRESET_OPENROUTER),
                        ).props("outline size=sm color=purple")
                        ui.button(
                            "選択を全解除",
                            on_click=lambda: _apply_preset_selection(()),
                        ).props("flat size=sm")

                provider_cards_box = ui.column().classes("w-full")
                _refresh_env_and_cards()

                selected_summary_box = ui.row().classes("w-full items-center gap-2 flex-wrap mt-2 mb-1")

                with ui.row().classes("w-full gap-4 items-end mt-1"):
                    r_custom_targets = ui.input(
                        label="追加・カスタムモデル指定（任意：OpenRouterスラッグ / Ollama / 任意ID・カンマ区切り）",
                        placeholder="例: openai/gpt-6.1-terra, openrouter:anthropic/claude-sonnet-5-5, ollama:qwen2.5:7b",
                        on_change=lambda _: _refresh_selected_summary(),
                    ).classes("flex-1 min-w-72").props("outlined dense clearable")
                    r_baseurl = ui.input(
                        label="カスタム欄の Base URL（任意：Ollama / vLLM 等）",
                        placeholder="http://localhost:11434（カスタム欄に適用）",
                    ).classes("w-72").props("outlined dense clearable")

                _refresh_selected_summary()

                ui.separator().classes("my-3")

                # --- Dataset & Execution Controls ---
                ui.label("2. 評価データセット・反復回数・並列実行").classes("text-sm font-bold text-slate-800 mb-1")
                with ui.row().classes("w-full gap-4 items-end flex-wrap"):
                    ds_choices = {k: f"{k} ({v['count']}問)" for k, v in DATASET_CATALOG.items()}
                    ds_choices["custom_prompt"] = "単発カスタムプロンプト"
                    r_dataset = ui.select(ds_choices, value="ja-quick-6", label="評価データセット").classes("w-64")
                    r_trials = ui.number(label="反復回数 (trials)", value=1, min=1, max=5, precision=0).classes("w-36")
                    r_max_workers = ui.number(
                        label="並列実行数 (max_workers)",
                        value=DEFAULT_MAX_WORKERS,
                        min=1,
                        max=16,
                        precision=0,
                    ).classes("w-44")
                    r_record_lb = ui.checkbox("結果をリーダーボードに保存する", value=True)

                ui.label(
                    "⚡ 並列処理対応: 並列実行数 2 以上で複数モデル・複数課題を同時実行します"
                    "（1=直列 / クラウドAPI推奨: 4〜8 / ローカルOllama推奨: 1〜2）。"
                ).classes("text-xs text-slate-500 mt-1")

                r_custom_prompt = ui.textarea(
                    label="単発カスタムプロンプト（上で『単発カスタムプロンプト』を選んだ場合に使用）",
                    placeholder="例: 取引先に資料送付が明日午前になるお詫びメールを書いてください",
                ).classes("w-full mt-2").props("rows=2 outlined")

                # --- Customizable Inference Parameters (Model Defaults by Default) ---
                ui.label("3. 推論パラメータ設定（基本: モデル既定値／必要な項目のみカスタマイズ）").classes(
                    "text-sm font-bold text-slate-800 mt-3 mb-1"
                )
                r_params_panel = _create_inference_params_panel(
                    "生成モデルの推論パラメータ",
                    include_system_prompt=True,
                    include_penalties=True,
                    compact=False,
                )

                # --- Optional LLM Judge ---
                ui.label("4. LLM採点の併用（任意）").classes("text-sm font-bold text-slate-800 mt-3 mb-1")
                r_judge_ctrl = _create_judge_selector("LLM採点の併用")

                bench_tracker = _LiveBenchmarkTracker()
                bench_run_state: dict[str, Any] = {
                    "active": False,
                    "cancel_event": None,
                    "log_cursor": 0,
                    "last_active_render": 0.0,
                    "last_active_sig": (),
                }
                per_model_ui_refs: dict[str, dict[str, Any]] = {}

                with ui.row().classes("w-full items-center gap-3 my-3"):
                    run_bench_btn = ui.button("🚀 API生成＆ベンチマークを実行", color="primary")
                    cancel_bench_btn = ui.button("⏹ 実行を中断", color="negative").props("outline")
                    cancel_bench_btn.set_visibility(False)

                # --- Live Execution Status Panel ---
                r_status_card = ui.card().classes(
                    "w-full p-4 bg-slate-50 border border-indigo-200 shadow-none"
                )
                r_status_card.set_visibility(False)
                with r_status_card:
                    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            r_spinner = ui.spinner("dots", size="md", color="primary")
                            r_status_badge = ui.badge("待機中", color="indigo")
                            r_headline_lbl = ui.label("").classes("text-sm font-bold text-slate-800")
                        r_timing_lbl = ui.label("").classes("text-xs font-mono text-slate-600")

                    with ui.row().classes("w-full items-center justify-between gap-2 mt-1 flex-wrap"):
                        r_counts_lbl = ui.label("").classes("text-xs text-slate-700 font-medium")
                        r_mode_lbl = ui.label("").classes("text-xs font-mono text-indigo-700")

                    r_progress_bar = ui.linear_progress(
                        value=0.0,
                        show_value=False,
                        size="10px",
                        color="primary",
                    ).classes("w-full rounded mt-1")

                    r_per_model_section = ui.column().classes("w-full gap-1.5 mt-3")
                    r_active_section = ui.column().classes("w-full gap-1 mt-2")
                    with r_active_section:
                        r_active_header = ui.label("🔄 現在実行中のタスク").classes(
                            "text-xs font-semibold text-slate-600"
                        )
                        r_active_chips = ui.row().classes("w-full gap-1.5 flex-wrap")

                    with ui.expansion("📋 実行ログ（リアルタイム）", value=True).classes(
                        "w-full bg-white border border-slate-200 rounded mt-2"
                    ):
                        r_live_log = ui.log(max_lines=250).classes(
                            "w-full h-36 text-xs font-mono bg-slate-900 text-slate-100 rounded p-2"
                        )

                r_out_box = ui.column().classes("w-full gap-4 mt-3")

                def _init_per_model_status_rows(model_labels: list[str], per_model_total: int) -> None:
                    r_per_model_section.clear()
                    per_model_ui_refs.clear()
                    with r_per_model_section:
                        ui.label("📊 モデル別進捗").classes("text-xs font-semibold text-slate-600")
                        for lbl in model_labels:
                            with ui.card().classes("w-full p-2.5 bg-white border border-slate-200 shadow-none"):
                                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                                    with ui.row().classes("items-center gap-2 flex-wrap"):
                                        ui.label(lbl).classes("text-xs font-bold font-mono text-slate-800")
                                        b_gen = ui.badge("生成中 0", color="blue").props("dense")
                                        b_gen.set_visibility(False)
                                        b_judge = ui.badge("LLM採点中 0", color="purple").props("dense")
                                        b_judge.set_visibility(False)
                                        b_fail = ui.badge("失敗 0", color="red").props("dense")
                                        b_fail.set_visibility(False)
                                    stats_lbl = ui.label(f"0 / {per_model_total} 完了").classes(
                                        "text-xs font-mono text-slate-600"
                                    )
                                pbar = ui.linear_progress(value=0.0, show_value=False, color="primary").classes(
                                    "w-full mt-1"
                                )
                            per_model_ui_refs[lbl] = {
                                "b_gen": b_gen,
                                "b_judge": b_judge,
                                "b_fail": b_fail,
                                "stats_lbl": stats_lbl,
                                "pbar": pbar,
                            }

                def _sync_bench_status(*, force_active_render: bool = False) -> None:
                    state, new_logs, next_cursor = bench_tracker.read_state(bench_run_state["log_cursor"])
                    bench_run_state["log_cursor"] = next_cursor
                    for line in new_logs:
                        r_live_log.push(line)

                    kind = state["status_kind"]
                    snap: BenchmarkProgress | None = state["progress"]
                    elapsed_str = _format_elapsed_ja(state["elapsed"])

                    if snap is not None:
                        pct = int(round(snap.progress_ratio * 100))
                        r_progress_bar.value = round(snap.progress_ratio, 3)
                        eta_txt = (
                            f" ・ 残り目安 約{_format_elapsed_ja(snap.eta_seconds)}"
                            if snap.eta_seconds is not None and kind == "running"
                            else ""
                        )
                        r_timing_lbl.text = f"経過 {elapsed_str}{eta_txt}"
                        r_counts_lbl.text = (
                            f"進捗: {snap.completed} / {snap.total} 件 ({pct}%) "
                            f"｜ 同時実行中: {snap.in_flight}件"
                            + (f" ｜ 失敗: {snap.failed}件" if snap.failed else "")
                        )
                        r_mode_lbl.text = (
                            f"⚡ 並列実行 (最大 {snap.max_workers} 並列)"
                            if snap.max_workers > 1
                            else "⏩ 直列実行 (1並列)"
                        )

                        # Update per-model rows in-place (zero widget rebuild flicker)
                        for m_lbl, m_st in snap.per_model_status.items():
                            refs = per_model_ui_refs.get(m_lbl)
                            if not refs:
                                continue
                            m_tot = max(1, int(m_st.get("total", 0)))
                            m_done = int(m_st.get("completed", 0))
                            m_gen = int(m_st.get("generating", 0)) + int(m_st.get("evaluating", 0))
                            m_jud = int(m_st.get("judging", 0))
                            m_fail = int(m_st.get("failed", 0))
                            avg_ms = int(m_st.get("avg_latency_ms", 0))

                            refs["pbar"].value = round(min(1.0, m_done / m_tot), 3)
                            lat_str = f" ・ 平均 {avg_ms:,}ms" if avg_ms > 0 else ""
                            refs["stats_lbl"].text = f"{m_done} / {m_tot} 完了{lat_str}"

                            refs["b_gen"].set_visibility(m_gen > 0)
                            if m_gen > 0:
                                refs["b_gen"].text = f"生成中 {m_gen}"
                            refs["b_judge"].set_visibility(m_jud > 0)
                            if m_jud > 0:
                                refs["b_judge"].text = f"LLM採点中 {m_jud}"
                            refs["b_fail"].set_visibility(m_fail > 0)
                            if m_fail > 0:
                                refs["b_fail"].text = f"失敗 {m_fail}"

                            if m_fail > 0:
                                refs["pbar"].props("color=red")
                            elif m_done >= m_tot:
                                refs["pbar"].props("color=green")
                            else:
                                refs["pbar"].props("color=primary")

                        # Update active in-flight task chips
                        active_items = snap.active_items
                        r_active_section.set_visibility(kind == "running" and len(active_items) > 0)
                        active_sig = tuple((it["doc_id"], it["stage"]) for it in active_items)
                        now_mono = time.perf_counter()
                        if (
                            kind == "running"
                            and (
                                force_active_render
                                or active_sig != bench_run_state["last_active_sig"]
                                or (now_mono - bench_run_state["last_active_render"]) >= 0.9
                            )
                        ):
                            bench_run_state["last_active_sig"] = active_sig
                            bench_run_state["last_active_render"] = now_mono
                            r_active_header.text = f"🔄 現在実行中のタスク ({len(active_items)}件同時実行中)"
                            r_active_chips.clear()
                            with r_active_chips:
                                for it in active_items:
                                    st_label, st_col = _STAGE_LABEL_JA.get(
                                        it.get("stage", ""), ("処理中", "indigo")
                                    )
                                    item_sec = max(0.0, now_mono - float(it.get("started_monotonic", now_mono)))
                                    ui.badge(
                                        f"{st_label}: {it['doc_id']} ({item_sec:.1f}秒)",
                                        color=st_col,
                                    ).props("outline")
                    else:
                        r_timing_lbl.text = f"経過 {elapsed_str}"

                    r_headline_lbl.text = state["headline"]
                    if kind == "running":
                        r_spinner.set_visibility(True)
                        mw = state["max_workers"]
                        if snap is not None and snap.phase == "aggregating":
                            r_status_badge.text = "集計・保存中"
                        else:
                            r_status_badge.text = f"並列実行中 ({mw}並列)" if mw > 1 else "直列実行中"
                        r_status_badge.set_background_color("indigo")
                        r_progress_bar.props("color=primary")
                    elif kind == "done":
                        r_spinner.set_visibility(False)
                        r_status_badge.text = "完了"
                        r_status_badge.set_background_color("green")
                        r_progress_bar.value = 1.0
                        r_progress_bar.props("color=green")
                    elif kind == "cancelled":
                        r_spinner.set_visibility(False)
                        r_status_badge.text = "中断"
                        r_status_badge.set_background_color("orange")
                        r_progress_bar.props("color=orange")
                    elif kind == "error":
                        r_spinner.set_visibility(False)
                        r_status_badge.text = "エラー"
                        r_status_badge.set_background_color("red")
                        r_progress_bar.props("color=red")

                bench_timer = ui.timer(0.25, _sync_bench_status, active=False)

                def on_cancel_bench() -> None:
                    ev = bench_run_state.get("cancel_event")
                    if ev is not None and not ev.is_set():
                        ev.set()
                        bench_tracker.mark_cancelling()
                        cancel_bench_btn.disable()
                        _sync_bench_status(force_active_render=True)
                        ui.notify("中断リクエストを送信しました", type="warning")

                async def on_run_bench() -> None:
                    if bench_run_state["active"]:
                        ui.notify("現在ベンチマークを実行中です", type="info")
                        return

                    _refresh_env_and_cards()
                    selected_presets_list = _ordered_selected_presets()
                    specs = _collect_target_specs(
                        selected_presets_list,
                        r_custom_targets.value or "",
                    )
                    if not specs:
                        ui.notify("対象モデルを1つ以上選択または入力してください", type="warning")
                        return
                    try:
                        inf_params = r_params_panel["read"]()
                        j_cfg = r_judge_ctrl["get_config"]()
                        cfgs = _build_target_configs(
                            selected_presets_list,
                            r_custom_targets.value or "",
                            custom_base_url=r_baseurl.value,
                            inference_params=inf_params,
                        )
                        if r_dataset.value == "custom_prompt":
                            if not r_custom_prompt.value.strip():
                                ui.notify("カスタムプロンプトを入力してください", type="warning")
                                return
                            ds_name = "custom"
                            tasks = [EvalTask(task_id="custom_01", prompt=r_custom_prompt.value.strip())]
                        else:
                            ds_name, tasks = get_dataset_tasks(r_dataset.value)

                        trials_val = max(1, int(r_trials.value or 1))
                        workers_val = max(1, min(16, int(r_max_workers.value or DEFAULT_MAX_WORKERS)))

                        # Pre-resolve target labels so missing API keys fail immediately before UI enters running state.
                        model_labels: list[str] = []
                        for cfg in cfgs:
                            _, _, _, _, lbl = cfg.resolve()
                            if lbl not in model_labels:
                                model_labels.append(lbl)
                    except Exception as exc:
                        ui.notify(f"設定エラー: {exc}", type="negative")
                        return

                    total_jobs = len(cfgs) * len(tasks) * trials_val
                    per_model_total = len(tasks) * trials_val
                    cancel_ev = threading.Event()
                    bench_run_state["active"] = True
                    bench_run_state["cancel_event"] = cancel_ev
                    bench_run_state["log_cursor"] = 0
                    bench_run_state["last_active_sig"] = ()
                    bench_run_state["last_active_render"] = 0.0

                    r_live_log.clear()
                    r_active_chips.clear()
                    _init_per_model_status_rows(model_labels, per_model_total)
                    r_status_card.set_visibility(True)

                    run_bench_btn.disable()
                    run_bench_btn.props(add="loading")
                    cancel_bench_btn.enable()
                    cancel_bench_btn.set_visibility(True)

                    start_headline = (
                        f"実行中: {len(cfgs)}モデル × {len(tasks)}課題 × {trials_val}回 = 計{total_jobs}件 "
                        f"（推論設定: {_format_inference_params_summary(inf_params)}）"
                    )
                    bench_tracker.start(
                        headline=start_headline,
                        max_workers=workers_val,
                        total=total_jobs,
                        model_labels=model_labels,
                    )
                    _sync_bench_status(force_active_render=True)
                    bench_timer.activate()

                    try:
                        corpus = await asyncio.to_thread(
                            run_generation_benchmark,
                            cfgs,
                            tasks,
                            dataset_name=ds_name,
                            trials=trials_val,
                            judge_config=j_cfg,
                            save_outputs_path=Path("results/latest_outputs.jsonl"),
                            record_leaderboard=bool(r_record_lb.value),
                            leaderboard_path=leaderboard_path,
                            max_workers=workers_val,
                            status_callback=bench_tracker.on_progress,
                            cancel_event=cancel_ev,
                        )
                        bench_tracker.finish_done(
                            f"完了: {len(corpus.documents)}件を生成・評価しました（results/latest_outputs.jsonl に保存済み）"
                        )
                        r_out_box.clear()
                        with r_out_box:
                            ui.markdown(render_markdown_report(corpus))
                        refresh_leaderboard_view()
                        ui.notify("ベンチマーク評価が完了しました", type="positive")
                    except BenchmarkCancelledError as exc:
                        bench_tracker.finish_cancelled(str(exc))
                        ui.notify("ベンチマーク実行を中断しました", type="warning")
                    except Exception as exc:
                        bench_tracker.finish_error(str(exc))
                        ui.notify(f"実行エラー: {exc}", type="negative")
                    finally:
                        bench_timer.deactivate()
                        _sync_bench_status(force_active_render=True)
                        run_bench_btn.props(remove="loading")
                        run_bench_btn.enable()
                        cancel_bench_btn.set_visibility(False)
                        cancel_bench_btn.enable()
                        bench_run_state["active"] = False
                        bench_run_state["cancel_event"] = None

                run_bench_btn.on_click(on_run_bench)
                cancel_bench_btn.on_click(on_cancel_bench)

            # ==============================================================
            # Tab 4: Persistent Leaderboard + Interactive Weight Simulator
            # ==============================================================
            with ui.tab_panel(tab_lb):
                ui.label(
                    "保存されたモデル評価結果の一覧です。下のスライダーで重視する基準の重みを変えると、"
                    "順位がどう入れ替わるか（重み感度）をリアルタイムに確認できます。"
                ).classes("text-sm text-gray-600 mb-2")

                with ui.row().classes("w-full items-end gap-4 mb-2"):
                    lb_ds_filter = ui.select(
                        {"all": "全データセット", "ja-core-24": "ja-core-24", "ja-quick-6": "ja-quick-6", "en-core-12": "en-core-12", "custom": "custom"},
                        value="all",
                        label="データセット絞り込み",
                        on_change=lambda _: refresh_leaderboard_view(),
                    ).classes("w-56")
                    ui.button("再読み込み", on_click=lambda: refresh_leaderboard_view()).props("outline size=sm")
                    ui.button(
                        "LEADERBOARD.md をDL",
                        on_click=lambda: ui.download(
                            render_leaderboard_markdown(
                                sort_leaderboard(lb_store.load_entries(lb_ds_filter.value))
                            ).encode("utf-8"),
                            "LEADERBOARD.md",
                        ),
                    ).props("outline size=sm")

                with ui.expansion("🎛️ 重み付けシミュレーター（SlopBench式 感度確認）", value=False).classes("w-full bg-slate-50 mb-3"):
                    sliders: dict[str, Any] = {}
                    with ui.grid(columns=3).classes("w-full gap-4 p-2"):
                        for cid, cname, default_w in [
                            ("L1", "L1 語句・表記の明瞭さ", 1.0),
                            ("L2", "L2 文構造の読みやすさ", 1.0),
                            ("L3", "L3 つながり・流れ", 1.0),
                            ("L4", "L4 簡潔さ", 1.0),
                            ("P1", "P1 場面・読者適合（条件付き）", 1.0),
                            ("U4", "U4 出力多様性（補助診断）", 0.0),
                        ]:
                            with ui.column().classes("gap-0"):
                                ui.label(cname).classes("text-xs font-medium")
                                sliders[cid] = ui.slider(
                                    min=0.0,
                                    max=3.0,
                                    step=0.5,
                                    value=default_w,
                                    on_change=lambda _: refresh_leaderboard_view(),
                                ).props("label")

                lb_table_box = ui.column().classes("w-full")

                def refresh_leaderboard_view() -> None:
                    lb_table_box.clear()
                    weights = {k: float(s.value) for k, s in sliders.items()}
                    entries = sort_leaderboard(
                        lb_store.load_entries(lb_ds_filter.value),
                        weights=weights,
                    )
                    with lb_table_box:
                        if not entries:
                            ui.label(
                                "まだリーダーボード記録がありません。『🚀 モデル生成＆ベンチ』タブまたは `aislop-eval run` で記録されます。"
                            ).classes("text-gray-500 py-4")
                            return
                        rows = []
                        for idx, e in enumerate(entries, start=1):
                            inf_meta = dict(e.inference_params or {})
                            if e.temperature is not None and "temperature" not in inf_meta:
                                inf_meta["temperature"] = e.temperature
                            params_str = _format_inference_params_summary(inf_meta) if inf_meta else "既定値"
                            row: dict[str, Any] = {
                                "rank": idx,
                                "model": e.model_label,
                                "dataset": e.dataset,
                                "params": params_str,
                                "count": e.document_count,
                                "gate": f"{e.quality_gate_pass_rate * 100:.0f}%",
                                "weighted": f"{e.weighted_score(weights):.2f}",
                                "chars": f"{e.mean_chars:.0f}",
                                "date": e.recorded_at[:16].replace("T", " "),
                            }
                            for cid in ("L1", "L2", "L3", "L4", "P1", "U4"):
                                val = e.u4_homogenization_score if cid == "U4" else e.criterion_means.get(cid)
                                row[cid] = f"{float(val):.2f}" if val is not None else "-"
                            rows.append(row)

                        cols = [
                            {"name": "rank", "label": "#", "field": "rank", "align": "right", "sortable": True},
                            {"name": "model", "label": "モデル", "field": "model", "align": "left", "sortable": True},
                            {"name": "dataset", "label": "データセット", "field": "dataset", "align": "center", "sortable": True},
                            {"name": "params", "label": "推論設定", "field": "params", "align": "left"},
                            {"name": "gate", "label": "前提合格", "field": "gate", "align": "right"},
                            {"name": "L1", "label": "L1 語句", "field": "L1", "align": "right", "sortable": True},
                            {"name": "L2", "label": "L2 構文", "field": "L2", "align": "right", "sortable": True},
                            {"name": "L3", "label": "L3 流れ", "field": "L3", "align": "right", "sortable": True},
                            {"name": "L4", "label": "L4 簡潔", "field": "L4", "align": "right", "sortable": True},
                            {"name": "P1", "label": "P1 場面", "field": "P1", "align": "right", "sortable": True},
                            {"name": "U4", "label": "U4 多様性", "field": "U4", "align": "right", "sortable": True},
                            {"name": "weighted", "label": "重み付き平均", "field": "weighted", "align": "right", "sortable": True},
                            {"name": "chars", "label": "平均字数", "field": "chars", "align": "right"},
                            {"name": "date", "label": "記録日時", "field": "date", "align": "left"},
                        ]
                        ui.table(columns=cols, rows=rows, row_key="model").classes("w-full")

                refresh_leaderboard_view()

            # ==============================================================
            # Tab 5: Benchmark Datasets Explorer
            # ==============================================================
            with ui.tab_panel(tab_ds):
                meta = list_datasets_metadata()
                ds_box = ui.column().classes("w-full gap-3")

                def render_ds_table(ds_key: str) -> None:
                    ds_box.clear()
                    _, tasks = get_dataset_tasks(ds_key)
                    info = meta[ds_key]
                    with ds_box:
                        ui.label(f"{ds_key} — {info['description']}").classes("text-sm font-medium text-slate-700")
                        rows = [
                            {
                                "id": t.task_id,
                                "genre": f"{t.genre} ({t.subgenre})" if t.subgenre else t.genre,
                                "pair": t.pair_group or "-",
                                "audience": t.audience,
                                "must": ", ".join(t.must_include) or "-",
                                "prompt": t.prompt,
                            }
                            for t in tasks
                        ]
                        ui.table(
                            columns=[
                                {"name": "id", "label": "課題ID", "field": "id", "align": "left"},
                                {"name": "genre", "label": "ジャンル・発話行為", "field": "genre", "align": "left"},
                                {"name": "pair", "label": "対照ペアID", "field": "pair", "align": "center"},
                                {"name": "audience", "label": "想定相手", "field": "audience", "align": "left"},
                                {"name": "must", "label": "必須条件語", "field": "must", "align": "left"},
                                {"name": "prompt", "label": "プロンプト全文", "field": "prompt", "align": "left"},
                            ],
                            rows=rows,
                            row_key="id",
                        ).classes("w-full")

                ui.select(
                    {k: f"{k} ({v['count']}問)" for k, v in meta.items()},
                    value="ja-core-24",
                    label="閲覧するデータセット",
                    on_change=lambda e: render_ds_table(e.value),
                ).classes("w-64 mb-2")
                render_ds_table("ja-core-24")

    _ = app


def launch_web_app(
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    open_browser: bool = False,
    leaderboard_path: str | Path = DEFAULT_LEADERBOARD_PATH,
) -> None:
    create_web_app(leaderboard_path=leaderboard_path)
    ui.run(
        host=host,
        port=port,
        title="aislop-eval Dashboard",
        reload=False,
        show=open_browser,
    )
