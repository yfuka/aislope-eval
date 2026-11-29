"""Multi-stage OpenRouter capability benchmark suites with discriminative-power diagnostics.

Combines:
  - Stage A (Generation): zero-shot business/technical writing tasks
  - Stage B (Revision): editing hard-to-read drafts with reference meaning-preservation checks
  - Cross-family LLM-as-a-Judge (optional, default enabled for curated OpenRouter suites)
  - Discriminative-power diagnostics (spread, ceiling alerts, cost/latency)
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from aislop_eval.benchmark.datasets import get_dataset_tasks
from aislop_eval.benchmark.leaderboard import DEFAULT_LEADERBOARD_PATH
from aislop_eval.benchmark.pairwise import (
    DEFAULT_PAIRWISE_PANEL_SPECS,
    PairingMode,
    PairwiseTournamentReport,
    render_pairwise_markdown,
    run_pairwise_tournament,
)
from aislop_eval.benchmark.runner import (
    DEFAULT_MAX_WORKERS,
    GeneratorFn,
    run_generation_benchmark,
)
from aislop_eval.core.evaluator import evaluate_document
from aislop_eval.core.models import CorpusReport, DocumentReport
from aislop_eval.llm.judge import JudgeConfig, call_llm_json
from aislop_eval.llm.providers import GenerationResult, ModelEndpointConfig, generate_text_from_api
from aislop_eval.reporting.human_sheet import generate_blind_human_sheet

DEFAULT_OPENROUTER_SAFE_MAX_TOKENS = 16384


@dataclass(frozen=True)
class BenchmarkSuiteSpec:
    """Curated multi-stage benchmark profile designed to expose capability differences."""

    suite_id: str
    title: str
    description: str
    targets: tuple[str, ...]
    generation_dataset: str
    revision_dataset: str
    default_judge_spec: str
    recommended_workers: int = 6


SUITE_CATALOG: dict[str, BenchmarkSuiteSpec] = {
    "openrouter-calibration": BenchmarkSuiteSpec(
        suite_id="openrouter-calibration",
        title="OpenRouter ビジネス文書能力キャリブレーション（5モデル・4階層）",
        description=(
            "フロンティア3社（Claude Sonnet 5.5 / GPT-6.2 Sol / Gemini 4 Hydrogen）＋"
            "高コスパ推論（DeepSeek V4 Pro）＋オープンウェイト基準線（Llama 4 Maverick）を、"
            "ビジネス文書（生成6問＋推敲6問）の純粋L1〜L4（リズム・言葉遣い込み）で比較"
            "（既定はモデル非依存ローカル単独採点、任意で軽量Judge追加可）"
        ),
        targets=(
            "openrouter:anthropic/claude-sonnet-5.5=Claude-Sonnet-5.5",
            "openrouter:openai/gpt-6.2-sol=GPT-6.2-Sol",
            "openrouter:google/gemini-4-hydrogen=Gemini-4-Hydrogen",
            "openrouter:deepseek/deepseek-v4-pro=DeepSeek-V4-Pro",
            "openrouter:meta-llama/llama-4-maverick=Llama-4-Maverick",
        ),
        generation_dataset="ja-biz-quick-6",
        revision_dataset="ja-biz-revision-quick-6",
        default_judge_spec="openrouter:qwen/qwen3.8-flash",
        recommended_workers=4,
    ),
    "openrouter-frontier": BenchmarkSuiteSpec(
        suite_id="openrouter-frontier",
        title="OpenRouter 主要6社フラッグシップ総合ベンチ（ビジネス生成24問＋推敲12問）",
        description=(
            "Anthropic / OpenAI / Google / Qwen / xAI / DeepSeek の主力6モデルを、"
            "日本語ビジネス文書フルセット（生成24問＋推敲12問＝計36問）で本格比較するスイート"
        ),
        targets=(
            "openrouter:anthropic/claude-sonnet-5.5=Claude-Sonnet-5.5",
            "openrouter:openai/gpt-6.2-sol=GPT-6.2-Sol",
            "openrouter:google/gemini-4-neon=Gemini-4-Neon",
            "openrouter:qwen/qwen4-max=Qwen4-Max",
            "openrouter:x-ai/grok-4.7=Grok-4.7",
            "openrouter:deepseek/deepseek-v4-pro=DeepSeek-V4-Pro",
        ),
        generation_dataset="ja-biz-24",
        revision_dataset="ja-biz-revision-12",
        default_judge_spec="openrouter:qwen/qwen3.8-flash",
        recommended_workers=4,
    ),
    "openrouter-cost": BenchmarkSuiteSpec(
        suite_id="openrouter-cost",
        title="OpenRouter 軽量・高コスパ帯 ビジネス文書適性ベンチ（7モデル）",
        description=(
            "実務でコスト重視採用されやすい軽量・高速モデル7種（Haiku 5.5 / GPT-6.1 Terra / "
            "Gemini 3.8 Flash / DeepSeek V4.1 Flash / Qwen 3.8 Flash / Mistral Small / Llama 4 Maverick）を"
            "ビジネス生成6問＋推敲6問で横並び比較するスイート（既定はローカル単独採点で超低コスト）"
        ),
        targets=(
            "openrouter:anthropic/claude-haiku-5.5=Claude-Haiku-5.5",
            "openrouter:openai/gpt-6.1-terra=GPT-6.1-Terra",
            "openrouter:google/gemini-3.8-flash=Gemini-3.8-Flash",
            "openrouter:deepseek/deepseek-v4.1-flash=DeepSeek-V4.1-Flash",
            "openrouter:qwen/qwen3.8-flash=Qwen3.8-Flash",
            "openrouter:mistralai/mistral-small-2603=Mistral-Small-2603",
            "openrouter:meta-llama/llama-4-maverick=Llama-4-Maverick",
        ),
        generation_dataset="ja-biz-quick-6",
        revision_dataset="ja-biz-revision-quick-6",
        default_judge_spec="openrouter:deepseek/deepseek-v4.1-flash",
        recommended_workers=5,
    ),
    "openrouter-tech": BenchmarkSuiteSpec(
        suite_id="openrouter-tech",
        title="OpenRouter 技術文書特化キャリブレーション（5モデル）",
        description=(
            "仕様書・ADR・障害ランブック・技術解説の生成6問＋推敲6問（ja-tech-quick-6 + ja-tech-revision-quick-6）"
            "に絞って技術文書作成・推敲能力を比較するスイート"
        ),
        targets=(
            "openrouter:anthropic/claude-sonnet-5.5=Claude-Sonnet-5.5",
            "openrouter:openai/gpt-6.2-sol=GPT-6.2-Sol",
            "openrouter:google/gemini-4-hydrogen=Gemini-4-Hydrogen",
            "openrouter:deepseek/deepseek-v4-pro=DeepSeek-V4-Pro",
            "openrouter:meta-llama/llama-4-maverick=Llama-4-Maverick",
        ),
        generation_dataset="ja-tech-quick-6",
        revision_dataset="ja-tech-revision-quick-6",
        default_judge_spec="openrouter:qwen/qwen3.8-flash",
        recommended_workers=4,
    ),
    "openrouter-frontier-audit": BenchmarkSuiteSpec(
        suite_id="openrouter-frontier-audit",
        title="OpenRouter フロンティア高難度吟味スイート（5モデル・ja-frontier-8）",
        description=(
            "フロンティア5モデル（Claude Sonnet 5.5 / GPT-6.2 Sol / Gemini 4 Neon / "
            "Gemini 4 Hydrogen / DeepSeek V4 Pro）を高難度8問（ja-frontier-gen-4 + ja-frontier-rev-4）"
            "で比較し、クロスファミリー・ペアワイズ審判（--pairwise-judge）で実務品質差とクセを浮き彫りにするスイート"
        ),
        targets=(
            "openrouter:anthropic/claude-sonnet-5.5=Claude-Sonnet-5.5",
            "openrouter:openai/gpt-6.2-sol=GPT-6.2-Sol",
            "openrouter:google/gemini-4-neon=Gemini-4-Neon",
            "openrouter:google/gemini-4-hydrogen=Gemini-4-Hydrogen",
            "openrouter:deepseek/deepseek-v4-pro=DeepSeek-V4-Pro",
        ),
        generation_dataset="ja-frontier-gen-4",
        revision_dataset="ja-frontier-rev-4",
        default_judge_spec="openrouter:qwen/qwen3.8-flash",
        recommended_workers=5,
    ),
}


@dataclass
class SuiteRunReport:
    """Integrated multi-stage benchmark output and discriminative-power diagnostics."""

    suite_id: str
    title: str
    started_at: str
    finished_at: str
    generation_dataset: str
    revision_dataset: str
    judge_used: str
    trials: int
    model_order: list[str]
    model_profiles: dict[str, dict[str, Any]]
    discriminative_diagnostics: dict[str, Any]
    generation_corpus: CorpusReport | None = None
    revision_corpus: CorpusReport | None = None
    pairwise_report: PairwiseTournamentReport | None = None
    output_dir: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "suite_id": self.suite_id,
            "title": self.title,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "generation_dataset": self.generation_dataset,
            "revision_dataset": self.revision_dataset,
            "judge_used": self.judge_used,
            "trials": self.trials,
            "model_order": self.model_order,
            "model_profiles": self.model_profiles,
            "discriminative_diagnostics": self.discriminative_diagnostics,
            "artifacts": self.artifacts,
        }
        if self.pairwise_report is not None:
            payload["pairwise_tournament"] = self.pairwise_report.to_dict()
        return payload


def list_suites_metadata() -> dict[str, dict[str, Any]]:
    return {k: asdict(v) for k, v in SUITE_CATALOG.items()}


def get_suite_spec(suite_id: str) -> BenchmarkSuiteSpec:
    if suite_id not in SUITE_CATALOG:
        avail = ", ".join(SUITE_CATALOG.keys())
        raise ValueError(f"不明なスイート名です: '{suite_id}'。利用可能: {avail}")
    return SUITE_CATALOG[suite_id]


def _judge_config_from_spec(
    spec: str | None,
    *,
    max_tokens: int | None = DEFAULT_OPENROUTER_SAFE_MAX_TOKENS,
    reasoning_effort: str | None = None,
) -> JudgeConfig | None:
    if not spec or spec.strip().lower() in ("none", "off", "false"):
        return None
    ep = ModelEndpointConfig.from_target_spec(spec.strip())
    return JudgeConfig(
        provider=ep.provider,
        model=ep.model,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
    )


def _build_resumable_generator(
    jsonl_path: Path,
    base_generator: GeneratorFn,
) -> tuple[GeneratorFn, int]:
    """Load previously saved JSONL (and partial .part) rows and reuse matching outputs."""
    cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    loaded = 0
    for candidate in (jsonl_path, Path(f"{jsonl_path}.part")):
        if not candidate.exists():
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except Exception:
                continue
            row_id = str(row.get("id", ""))
            if row_id and row_id in seen_ids:
                continue
            model_lbl = str(row.get("model", ""))
            prompt = str(row.get("prompt", ""))
            text = str(row.get("text", ""))
            if model_lbl and prompt and text.strip():
                if row_id:
                    seen_ids.add(row_id)
                cache.setdefault((model_lbl, prompt), []).append(row)
                loaded += 1

    if not cache:
        return base_generator, 0

    import threading

    cache_lock = threading.Lock()

    def _wrapped(prompt: str, cfg: ModelEndpointConfig) -> GenerationResult:
        prov, model_name, _, _, label = cfg.resolve()
        with cache_lock:
            bucket = cache.get((label, prompt))
            cached_row = bucket.pop(0) if bucket else None
        if cached_row is not None:
            return GenerationResult(
                text=str(cached_row["text"]),
                provider=str(cached_row.get("provider") or prov),
                model=str(cached_row.get("model_name") or model_name),
                label=label,
                latency_ms=int(cached_row.get("latency_ms", 0)),
                temperature=cached_row.get("temperature"),
                timestamp_utc=str(cached_row.get("timestamp_utc", "")),
                usage=dict(cached_row.get("usage") or {}),
                inference_params=dict(cached_row.get("inference_params") or {}),
            )
        return base_generator(prompt, cfg)

    return _wrapped, loaded


def _extract_doc_cost_usd(doc: DocumentReport) -> float | None:
    usage = (doc.generation_meta or {}).get("usage")
    if not isinstance(usage, dict):
        return None
    val = usage.get("cost")
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _extract_doc_tokens(doc: DocumentReport) -> tuple[int, int]:
    usage = (doc.generation_meta or {}).get("usage")
    if not isinstance(usage, dict):
        return (0, 0)
    p = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    c = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    return (p, c)


def _collect_top_findings(docs: list[DocumentReport], limit: int = 3) -> list[dict[str, str]]:
    severity_rank = {"high": 0, "warning": 1, "info": 2}
    scored: list[tuple[int, str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for d in docs:
        task_id = str((d.generation_meta or {}).get("task_id", d.doc_id))
        for f in d.findings:
            key = (f.criterion_id, f.excerpt[:24])
            if key in seen:
                continue
            seen.add(key)
            scored.append((severity_rank.get(f.severity, 2), f.criterion_id, task_id, f.label, f.excerpt[:60]))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [
        {"axis": ax, "task_id": tid, "label": lbl, "excerpt": ex}
        for _, ax, tid, lbl, ex in scored[:limit]
    ]


def _compute_discriminative_diagnostics(
    model_profiles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Quantify whether the benchmark meaningfully separates models across L1-L4."""
    metric_specs = [
        ("gen_core_mean", "生成 L1〜L4 平均", 0.15, 1.88),
        ("gen_L1", "生成 L1 (語句・表記)", 0.15, 1.90),
        ("gen_L2", "生成 L2 (文構造)", 0.15, 1.90),
        ("gen_L3", "生成 L3 (つながり・流れ)", 0.15, 1.90),
        ("gen_L4", "生成 L4 (簡潔さ)", 0.15, 1.90),
        ("rev_core_mean", "推敲 L1〜L4 平均", 0.15, 1.88),
        ("rev_L1", "推敲 L1 (語句・表記)", 0.15, 1.90),
        ("rev_L2", "推敲 L2 (文構造)", 0.15, 1.90),
        ("rev_L3", "推敲 L3 (つながり・流れ)", 0.15, 1.90),
        ("rev_L4", "推敲 L4 (簡潔さ)", 0.15, 1.90),
        ("rev_delta_mean", "推敲 改善幅 (Δ)", 0.15, 2.01),
    ]

    metrics_diag: dict[str, dict[str, Any]] = {}
    ceiling_warnings: list[str] = []
    strong_separators: list[str] = []

    for key, label, good_spread, ceiling_floor in metric_specs:
        vals: list[tuple[str, float]] = []
        for m_lbl, prof in model_profiles.items():
            v = prof.get(key)
            if isinstance(v, (int, float)):
                vals.append((m_lbl, float(v)))
        if len(vals) < 2:
            continue
        nums = [v for _, v in vals]
        hi_m, hi_v = max(vals, key=lambda x: x[1])
        lo_m, lo_v = min(vals, key=lambda x: x[1])
        spread = round(hi_v - lo_v, 3)
        stdev = round(statistics.stdev(nums), 3) if len(nums) >= 2 else 0.0
        ceiling_hit = lo_v >= ceiling_floor and spread < good_spread
        if ceiling_hit:
            ceiling_warnings.append(f"{label}（全モデル {lo_v:.2f}〜{hi_v:.2f} で天井張り付き傾向）")
        elif spread >= good_spread:
            strong_separators.append(f"{label}（幅 {spread:.2f}: 最高 {hi_m} / 最低 {lo_m}）")

        metrics_diag[key] = {
            "label": label,
            "min": round(lo_v, 3),
            "min_model": lo_m,
            "max": round(hi_v, 3),
            "max_model": hi_m,
            "spread": spread,
            "stdev": stdev,
            "ceiling_warning": ceiling_hit,
        }

    # Check local vs hybrid Judge delta if LLM Judge was active
    judge_deltas: list[float] = []
    for prof in model_profiles.values():
        jd = prof.get("judge_vs_local_abs_diff")
        if isinstance(jd, (int, float)):
            judge_deltas.append(float(jd))

    return {
        "models_compared": len(model_profiles),
        "metrics": metrics_diag,
        "strong_separators": strong_separators,
        "ceiling_warnings": ceiling_warnings,
        "mean_judge_vs_local_abs_diff": round(statistics.mean(judge_deltas), 3) if judge_deltas else None,
    }


def render_suite_markdown(report: SuiteRunReport) -> str:
    lines: list[str] = [
        f"# {report.title}",
        "",
        f"- **スイートID**: `{report.suite_id}`",
        f"- **生成データセット**: `{report.generation_dataset}` / **推敲データセット**: `{report.revision_dataset}`",
        f"- **採点方式**: {'ローカル + LLM Judge (' + report.judge_used + ')' if report.judge_used != 'none' else 'ローカル単独 (yomiyasu + SudachiPy)'}",
        f"- **反復回数 (trials)**: {report.trials} / **実行日時 (UTC)**: {report.started_at} 〜 {report.finished_at}",
        "",
        "## 1. モデル別 総合読みやすさプロファイル（コア4軸 L1〜L4 / 0.0〜2.0点、高いほど読みやすい）",
        "",
        "> Gate・P1 を除いた純粋な読みやすさ 4 軸（**L1 語句・表記 / L2 文構造 / L3 つながり・流れ / L4 簡潔さ**）について、生成・推敲の改善幅・速度・コストを並べて比較します。",
        "",
        "| モデル | 総合平均 | 生成 L1-L4 | 生成 L1 | 生成 L2 | 生成 L3 | 生成 L4 | 推敲 L1-L4 | 推敲改善 Δ | 平均字数 | 平均ms | 実測コスト(USD) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(v: Any, digits: int = 2, signed: bool = False) -> str:
        if v is None:
            return "-"
        return f"{float(v):+.{digits}f}" if signed else f"{float(v):.{digits}f}"

    for m_lbl in report.model_order:
        p = report.model_profiles[m_lbl]
        cost_str = f"${p['total_cost_usd']:.4f}" if p.get("total_cost_usd") is not None else "-"
        lines.append(
            f"| **{m_lbl}** | **{_fmt(p.get('overall_core_mean'))}** | {_fmt(p.get('gen_core_mean'))} "
            f"| {_fmt(p.get('gen_L1'))} | {_fmt(p.get('gen_L2'))} | {_fmt(p.get('gen_L3'))} | {_fmt(p.get('gen_L4'))} "
            f"| {_fmt(p.get('rev_core_mean'))} | {_fmt(p.get('rev_delta_mean'), signed=True)} "
            f"| {p.get('mean_chars', 0):.0f} | {p.get('mean_latency_ms', 0)} | {cost_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. 推敲軸別スコア・補助診断詳細",
            "",
            "| モデル | 推敲 L1 | 推敲 L2 | 推敲 L3 | 推敲 L4 | 推敲 Δ(L1) | 推敲 Δ(L2) | 推敲 Δ(L3) | 推敲 Δ(L4) | 生成 U4(参考) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m_lbl in report.model_order:
        p = report.model_profiles[m_lbl]
        rd = p.get("rev_delta_means") or {}
        lines.append(
            f"| **{m_lbl}** | {_fmt(p.get('rev_L1'))} | {_fmt(p.get('rev_L2'))} | {_fmt(p.get('rev_L3'))} "
            f"| {_fmt(p.get('rev_L4'))} | {_fmt(rd.get('L1'), signed=True)} | {_fmt(rd.get('L2'), signed=True)} "
            f"| {_fmt(rd.get('L3'), signed=True)} | {_fmt(rd.get('L4'), signed=True)} | {_fmt(p.get('gen_U4'))} |"
        )

    diag = report.discriminative_diagnostics
    lines.extend(
        [
            "",
            "## 3. ベンチマーク弁別力（能力差が測れているか）の診断",
            "",
            "| 指標 | 最低 (モデル) | 最高 (モデル) | レンジ幅 (Max−Min) | 標準偏差 | 判定 |",
            "|---|---|---|---:|---:|---|",
        ]
    )
    for m_info in diag.get("metrics", {}).values():
        status = "⚠️ 天井傾向" if m_info["ceiling_warning"] else ("✅ 差が鮮明" if m_info["spread"] >= 0.15 else "△ 小差")
        lines.append(
            f"| {m_info['label']} | {m_info['min']:.2f} ({m_info['min_model']}) "
            f"| {m_info['max']:.2f} ({m_info['max_model']}) | {m_info['spread']:.2f} | {m_info['stdev']:.2f} | {status} |"
        )

    if diag.get("strong_separators"):
        lines.append("")
        lines.append("### 能力差がはっきり出た軸")
        for s in diag["strong_separators"]:
            lines.append(f"- {s}")
    if diag.get("ceiling_warnings"):
        lines.append("")
        lines.append("### 天井効果（差が出にくい軸）の注意")
        for w in diag["ceiling_warnings"]:
            lines.append(f"- {w}")
    if diag.get("mean_judge_vs_local_abs_diff") is not None:
        lines.append("")
        lines.append(
            f"- **ローカル評価と LLM Judge の平均絶対差**: `{diag['mean_judge_vs_local_abs_diff']:.2f}`"
            "（ローカルだけでは拾えない係り受け・前提抜け・読者適合・意味変質の補正幅の目安）"
        )

    lines.extend(["", "## 4. モデル別の代表的な指摘サンプル（改善余地の具体像）", ""])
    for m_lbl in report.model_order:
        p = report.model_profiles[m_lbl]
        lines.append(f"### {m_lbl}")
        top_f = p.get("top_findings") or []
        if top_f:
            for tf in top_f:
                lines.append(f"- `[{tf['axis']}]` `{tf['task_id']}` — {tf['label']}: 「{tf['excerpt']}」")
        else:
            lines.append("- 目立った読みづらさ指摘なし")
        lines.append("")

    if report.pairwise_report is not None:
        pw = report.pairwise_report
        rel = pw.reliability
        lines.extend(
            [
                "## 5. ペアワイズ比較トーナメント（Bradley-Terry Elo ＆ 5観点勝率・クセ抽出）",
                "",
                f"- **審判パネル**: {', '.join(f'`{s}`' for s in pw.judge_specs)}"
                f"（自己ファミリー除外: `{'ON' if pw.exclude_self_judge else 'OFF'}`）",
                f"- **審判信頼性**: 対戦数 `{rel.get('total_matchups', 0)}`（不戦勝スキップ `{rel.get('walkover_matchups', 0)}` / "
                f"接戦・割れ `{rel.get('close_call_count', 0)}`）"
                f" / AB/BA 位置逆転率 `{rel.get('position_bias_rate', 0.0) * 100:.1f}%`"
                + (
                    f" / 審判間一致率 `{rel['inter_judge_agreement_rate'] * 100:.1f}%`"
                    if rel.get("inter_judge_agreement_rate") is not None
                    else ""
                )
                + f" / **審判実測コスト**: `${rel.get('total_cost_usd', 0.0):.4f}`",
                "",
                "| 順位 | モデル | BT Elo | 総合勝率 | 即用性・書式 | 敬語・言葉遣い | 読みやすさ | 簡潔さ | 忠実度・制約 |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        from aislop_eval.llm.judge import PAIRWISE_AXES

        for rank, m_lbl in enumerate(pw.models, start=1):
            ax_cells = " | ".join(
                f"{pw.axis_win_rates.get(m_lbl, {}).get(ax, 0.0):.0f}%"
                for ax in PAIRWISE_AXES
            )
            lines.append(
                f"| {rank} | **{m_lbl}** | {pw.elo_ratings.get(m_lbl, 1500.0):.1f} "
                f"| **{pw.win_rates.get(m_lbl, 0.0):.1f}%** | {ax_cells} |"
            )

        lines.extend(["", "### モデル別の強み・弱み（ペアワイズ審判による自動抽出）", ""])
        for m_lbl in pw.models:
            q = pw.model_quirks.get(m_lbl, {})
            s_str = ", ".join(f"{tag}({cnt})" for tag, cnt in q.get("strengths", [])[:5]) or "なし"
            w_str = ", ".join(f"{tag}({cnt})" for tag, cnt in q.get("weaknesses", [])[:5]) or "なし"
            lines.append(f"- **{m_lbl}**: 勝因=[{s_str}] / 敗因=[{w_str}]")
            for ex in (q.get("sample_excerpts") or [])[:2]:
                lines.append(f"  - 敗因抜粋: {ex}")
        lines.append("")

    if report.artifacts:
        sec_no = 6 if report.pairwise_report is not None else 5
        lines.extend([f"## {sec_no}. 保存された成果物", ""])
        for k, path_str in report.artifacts.items():
            lines.append(f"- **{k}**: `{path_str}`")
        lines.append("")

    return "\n".join(lines)


def _evaluate_saved_jsonl_corpus(jsonl_path: Path) -> CorpusReport:
    """Re-evaluate a saved benchmark JSONL locally (zero API calls) into a CorpusReport."""
    if not jsonl_path.exists():
        return CorpusReport(documents=[], model_summaries={})
    docs: list[DocumentReport] = []
    by_model: dict[str, list[DocumentReport]] = {}
    for idx, raw_line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        m_lbl = str(row.get("model") or row.get("model_label") or "unknown")
        t_id = str(row.get("task_id") or f"task_{idx}")
        doc_id = str(row.get("id") or f"{m_lbl}/{t_id}#t{row.get('trial', 1)}")
        doc = evaluate_document(str(row.get("text") or ""), doc_id=doc_id)
        doc.generation_meta = {
            "model_label": m_lbl,
            "model_name": str(row.get("model_name") or m_lbl),
            "provider": str(row.get("provider") or ""),
            "task_id": t_id,
            "trial": int(row.get("trial", 1)),
            "prompt": str(row.get("prompt") or ""),
            "latency_ms": int(row.get("latency_ms", 0)),
            "usage": dict(row.get("usage") or {}),
        }
        docs.append(doc)
        by_model.setdefault(m_lbl, []).append(doc)

    model_summaries: dict[str, dict[str, Any]] = {}
    for m_lbl, m_docs in by_model.items():
        crit_means: dict[str, float] = {}
        for cid in ("L1", "L2", "L3", "L4"):
            vals = [d.criteria[cid].score for d in m_docs if cid in d.criteria]
            if vals:
                crit_means[cid] = round(statistics.mean(vals), 2)
        model_summaries[m_lbl] = {
            "doc_count": len(m_docs),
            "criterion_means": crit_means,
        }
    return CorpusReport(documents=docs, model_summaries=model_summaries)


def run_benchmark_suite(
    suite_id: str = "openrouter-calibration",
    *,
    targets_override: list[str] | None = None,
    generation_dataset_override: str | None = None,
    revision_dataset_override: str | None = None,
    judge_spec: str | None = None,
    use_default_judge: bool = False,
    pairwise_judge_specs: list[str] | None = None,
    exclude_self_judge: bool = True,
    pairwise_pairing: PairingMode = "round_robin",
    pairwise_only: bool = False,
    pairwise_llm_caller=call_llm_json,
    max_tokens: int | None = DEFAULT_OPENROUTER_SAFE_MAX_TOKENS,
    resume: bool = False,
    trials: int = 1,
    max_workers: int | None = None,
    output_dir: str | Path | None = None,
    record_leaderboard: bool = True,
    leaderboard_path: str | Path = DEFAULT_LEADERBOARD_PATH,
    progress_callback: Callable[[str], None] | None = None,
    generator_fn: GeneratorFn = generate_text_from_api,
) -> SuiteRunReport:
    """Run a two-stage (generation + revision) benchmark suite with optional pairwise tournament."""
    spec = get_suite_spec(suite_id)
    target_specs = list(targets_override) if targets_override else list(spec.targets)
    effective_max_tokens = max_tokens if (max_tokens is None or max_tokens > 0) else None
    target_cfgs = [
        ModelEndpointConfig.from_target_spec(s, max_tokens=effective_max_tokens)
        for s in target_specs
    ]

    gen_ds_name = generation_dataset_override or spec.generation_dataset
    rev_ds_name = revision_dataset_override or spec.revision_dataset

    effective_judge_spec = judge_spec if judge_spec is not None else (spec.default_judge_spec if use_default_judge else None)
    judge_cfg = _judge_config_from_spec(effective_judge_spec, max_tokens=effective_max_tokens)
    judge_desc = f"{judge_cfg.provider}:{judge_cfg.model or 'default'}" if judge_cfg else "none"
    workers = max_workers if max_workers is not None else max(spec.recommended_workers, DEFAULT_MAX_WORKERS)

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out_root = Path(output_dir) if output_dir else Path("results") / f"suite_{suite_id}"
    out_root.mkdir(parents=True, exist_ok=True)

    gen_out_jsonl = out_root / "generation_outputs.jsonl"
    rev_out_jsonl = out_root / "revision_outputs.jsonl"

    resolved_gen_name, gen_tasks = get_dataset_tasks(gen_ds_name)
    resolved_rev_name, rev_tasks = get_dataset_tasks(rev_ds_name)

    if pairwise_only:
        existing_jsonls = [p for p in (gen_out_jsonl, rev_out_jsonl) if p.exists()]
        if not existing_jsonls:
            raise FileNotFoundError(
                f"--pairwise-only には保存済みの generation_outputs.jsonl または revision_outputs.jsonl が必要です: {out_root}"
            )
        if progress_callback:
            progress_callback(f"[pairwise-only] 保存済み出力を再利用してローカル再集計＋ペアワイズ対戦のみ実行します: {out_root}")
        gen_corpus = _evaluate_saved_jsonl_corpus(gen_out_jsonl)
        rev_corpus = _evaluate_saved_jsonl_corpus(rev_out_jsonl)
    else:
        gen_fn = generator_fn
        rev_fn = generator_fn
        if resume:
            gen_fn, gen_cached = _build_resumable_generator(gen_out_jsonl, generator_fn)
            rev_fn, rev_cached = _build_resumable_generator(rev_out_jsonl, generator_fn)
            if progress_callback and (gen_cached or rev_cached):
                progress_callback(f"キャッシュ再利用 (--resume): 生成 {gen_cached}件 / 推敲 {rev_cached}件")

        if progress_callback:
            progress_callback(f"[Stage 1/2] 生成ベンチ開始: {resolved_gen_name} ({len(gen_tasks)}問 × {len(target_cfgs)}モデル)")
        gen_corpus = run_generation_benchmark(
            target_cfgs,
            gen_tasks,
            dataset_name=resolved_gen_name,
            trials=trials,
            judge_config=judge_cfg,
            save_outputs_path=gen_out_jsonl,
            record_leaderboard=record_leaderboard,
            leaderboard_path=leaderboard_path,
            notes=f"suite:{suite_id}",
            max_workers=workers,
            progress_callback=progress_callback,
            generator_fn=gen_fn,
        )

        if progress_callback:
            progress_callback(f"[Stage 2/2] 推敲＆意味保持ベンチ開始: {resolved_rev_name} ({len(rev_tasks)}問 × {len(target_cfgs)}モデル)")
        rev_corpus = run_generation_benchmark(
            target_cfgs,
            rev_tasks,
            dataset_name=resolved_rev_name,
            trials=trials,
            judge_config=judge_cfg,
            save_outputs_path=rev_out_jsonl,
            record_leaderboard=record_leaderboard,
            leaderboard_path=leaderboard_path,
            notes=f"suite:{suite_id}",
            max_workers=workers,
            progress_callback=progress_callback,
            generator_fn=rev_fn,
        )

    # Optional Stage 3: Cross-family pairwise tournament over saved outputs
    effective_pw_specs = (
        list(pairwise_judge_specs)
        if pairwise_judge_specs
        else (list(DEFAULT_PAIRWISE_PANEL_SPECS) if pairwise_only else None)
    )
    pairwise_report: PairwiseTournamentReport | None = None
    if effective_pw_specs:
        pw_inputs = [p for p in (gen_out_jsonl, rev_out_jsonl) if p.exists()]
        if pw_inputs:
            if progress_callback:
                progress_callback(
                    f"[Pairwise] クロスファミリー審判パネルで総当たり比較開始 ({len(effective_pw_specs)}審判)..."
                )
            pairwise_report = run_pairwise_tournament(
                jsonl_paths=pw_inputs,
                judge_specs=effective_pw_specs,
                exclude_self_judge=exclude_self_judge,
                pairing=pairwise_pairing,
                max_workers=workers,
                output_dir=out_root,
                llm_caller=pairwise_llm_caller,
                progress_callback=progress_callback,
            )

    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Aggregate integrated model profiles
    model_order = list((gen_corpus.model_summaries or {}).keys())
    for m in (rev_corpus.model_summaries or {}).keys():
        if m not in model_order:
            model_order.append(m)

    model_profiles: dict[str, dict[str, Any]] = {}
    for m_lbl in model_order:
        g_sum = (gen_corpus.model_summaries or {}).get(m_lbl, {})
        r_sum = (rev_corpus.model_summaries or {}).get(m_lbl, {})
        g_docs = [d for d in gen_corpus.documents if (d.generation_meta or {}).get("model_label") == m_lbl]
        r_docs = [d for d in rev_corpus.documents if (d.generation_meta or {}).get("model_label") == m_lbl]
        all_docs = g_docs + r_docs

        g_means: dict[str, float] = g_sum.get("criterion_means", {})
        r_means: dict[str, float] = r_sum.get("criterion_means", {})
        g_core_vals = [g_means[k] for k in ("L1", "L2", "L3", "L4") if k in g_means]
        r_core_vals = [r_means[k] for k in ("L1", "L2", "L3", "L4") if k in r_means]

        rev_deltas = r_sum.get("revision_delta_means") or {}
        rev_delta_vals = [float(rev_deltas[k]) for k in ("L1", "L2", "L3", "L4") if k in rev_deltas]

        # Latency, tokens, cost
        latencies = [
            int(d.generation_meta["latency_ms"])
            for d in all_docs
            if d.generation_meta and "latency_ms" in d.generation_meta
        ]
        costs = [c for c in (_extract_doc_cost_usd(d) for d in all_docs) if c is not None]
        tok_pairs = [_extract_doc_tokens(d) for d in all_docs]
        prompt_toks = sum(p for p, _ in tok_pairs)
        comp_toks = sum(c for _, c in tok_pairs)

        # Local vs LLM Judge diff (measures how much semantic judgment shifted scores)
        jl_diffs: list[float] = []
        for d in all_docs:
            for c_obj in d.criteria.values():
                if "local_score" in c_obj.metrics and "llm_judge_score" in c_obj.metrics:
                    jl_diffs.append(abs(float(c_obj.metrics["llm_judge_score"]) - float(c_obj.metrics["local_score"])))

        g_core_mean = round(statistics.mean(g_core_vals), 2) if g_core_vals else None
        r_core_mean = round(statistics.mean(r_core_vals), 2) if r_core_vals else None
        overall_parts = [v for v in (g_core_mean, r_core_mean) if v is not None]
        overall_mean = round(statistics.mean(overall_parts), 2) if overall_parts else None

        model_profiles[m_lbl] = {
            "gen_doc_count": len(g_docs),
            "rev_doc_count": len(r_docs),
            "overall_core_mean": overall_mean,
            "gen_core_mean": g_core_mean,
            "gen_L1": g_means.get("L1"),
            "gen_L2": g_means.get("L2"),
            "gen_L3": g_means.get("L3"),
            "gen_L4": g_means.get("L4"),
            "gen_U4": g_sum.get("u4_homogenization_score"),
            "rev_core_mean": r_core_mean,
            "rev_L1": r_means.get("L1"),
            "rev_L2": r_means.get("L2"),
            "rev_L3": r_means.get("L3"),
            "rev_L4": r_means.get("L4"),
            "rev_delta_means": rev_deltas,
            "rev_delta_mean": round(statistics.mean(rev_delta_vals), 2) if rev_delta_vals else None,
            "mean_chars": round(statistics.mean(d.char_count for d in all_docs), 1) if all_docs else 0.0,
            "mean_latency_ms": round(statistics.mean(latencies)) if latencies else 0,
            "total_prompt_tokens": prompt_toks,
            "total_completion_tokens": comp_toks,
            "total_cost_usd": round(sum(costs), 6) if costs else None,
            "judge_vs_local_abs_diff": round(statistics.mean(jl_diffs), 3) if jl_diffs else None,
            "top_findings": _collect_top_findings(all_docs, limit=3),
        }

    # Sort models purely by L1-L4 readability mean (generation + revision combined)
    def _rank_key(m_lbl: str) -> tuple[float, float]:
        p = model_profiles[m_lbl]
        overall = float(p.get("overall_core_mean") or 0.0)
        delta = float(p.get("rev_delta_mean") or 0.0)
        return (round(overall, 4), round(delta, 4))

    model_order.sort(key=_rank_key, reverse=True)
    disc_diag = _compute_discriminative_diagnostics(model_profiles)

    # Generate blind human validation sheet on the first generation task for calibration
    artifacts: dict[str, str] = {
        "generation_outputs": str(gen_out_jsonl),
        "revision_outputs": str(rev_out_jsonl),
    }
    if gen_out_jsonl.exists() and gen_tasks:
        first_task = gen_tasks[0]
        rows = [json.loads(ln) for ln in gen_out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        sample_items = [
            (f"{r['model']}/{r['task_id']}", r["text"])
            for r in rows
            if r.get("task_id") == first_task.task_id and r.get("trial", 1) == 1
        ]
        if sample_items:
            sheet_md, sheet_key = generate_blind_human_sheet(
                sample_items,
                task_prompt=first_task.prompt,
                seed=42,
            )
            sheet_path = out_root / "human_eval_sheet.md"
            key_path = out_root / "human_eval_key.json"
            sheet_path.write_text(sheet_md, encoding="utf-8")
            key_path.write_text(json.dumps(sheet_key, ensure_ascii=False, indent=2), encoding="utf-8")
            artifacts["human_eval_sheet"] = str(sheet_path)
            artifacts["human_eval_key"] = str(key_path)

    if pairwise_report is not None:
        artifacts.update(pairwise_report.artifacts)

    report = SuiteRunReport(
        suite_id=spec.suite_id,
        title=spec.title,
        started_at=started_at,
        finished_at=finished_at,
        generation_dataset=resolved_gen_name,
        revision_dataset=resolved_rev_name,
        judge_used=judge_desc,
        trials=trials,
        model_order=model_order,
        model_profiles=model_profiles,
        discriminative_diagnostics=disc_diag,
        generation_corpus=gen_corpus,
        revision_corpus=rev_corpus,
        pairwise_report=pairwise_report,
        output_dir=str(out_root),
        artifacts=artifacts,
    )

    summary_path = out_root / "summary.json"
    report_path = out_root / "report.md"
    artifacts["summary_json"] = str(summary_path)
    artifacts["report_markdown"] = str(report_path)

    summary_path.write_text(
        json.dumps(report.to_summary_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_path.write_text(render_suite_markdown(report), encoding="utf-8")

    return report
