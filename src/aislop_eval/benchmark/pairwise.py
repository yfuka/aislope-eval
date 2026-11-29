"""Cross-family pairwise tournament evaluation, Bradley-Terry ratings, quirk profiling, and triage."""

from __future__ import annotations

import json
import math
import random
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Literal

from aislop_eval.benchmark.datasets import DATASET_CATALOG, get_dataset_tasks
from aislop_eval.core.models import CorpusReport
from aislop_eval.llm.judge import (
    DEFAULT_MIN_VALID_PAIRWISE_CHARS,
    PAIRWISE_AXES,
    PAIRWISE_AXIS_LABELS,
    JudgeConfig,
    call_llm_json,
    judge_pairwise_panel,
)
from aislop_eval.llm.providers import ModelEndpointConfig

DEFAULT_PAIRWISE_PANEL_SPECS: tuple[str, ...] = (
    "openrouter:anthropic/claude-haiku-5.5",
    "openrouter:openai/gpt-6-luna",
    "openrouter:qwen/qwen3.8-flash",
)

PairingMode = Literal["round_robin", "swiss"]


@dataclass
class PairwiseTournamentReport:
    """Aggregated Bradley-Terry ranking, per-axis win rates, model quirks, and reliability metrics."""

    models: list[str]
    elo_ratings: dict[str, float]
    win_rates: dict[str, float]
    record_counts: dict[str, dict[str, int]]
    axis_win_rates: dict[str, dict[str, float]]
    head_to_head: dict[str, dict[str, dict[str, float]]]
    model_quirks: dict[str, dict[str, Any]]
    reliability: dict[str, Any]
    judge_specs: list[str]
    exclude_self_judge: bool
    pairing_mode: str = "round_robin"
    matches: list[dict[str, Any]] = field(default_factory=list)
    close_calls: list[dict[str, Any]] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_bradley_terry_elos(
    models: list[str],
    matches: list[tuple[str, str, str]],
    *,
    base_elo: float = 1500.0,
    smoothing: float = 0.02,
    iterations: int = 200,
) -> dict[str, float]:
    """Compute iterative MM Bradley-Terry ratings converted to Elo scale (mean == base_elo)."""
    if not models:
        return {}
    if len(models) == 1:
        return {models[0]: round(base_elo, 1)}

    wins: dict[str, float] = {m: 0.0 for m in models}
    pair_games: dict[tuple[str, str], float] = defaultdict(float)

    for m_a, m_b, winner in matches:
        if m_a not in wins or m_b not in wins or m_a == m_b:
            continue
        pair_games[(m_a, m_b)] += 1.0
        pair_games[(m_b, m_a)] += 1.0
        if winner == "A":
            wins[m_a] += 1.0
        elif winner == "B":
            wins[m_b] += 1.0
        else:
            wins[m_a] += 0.5
            wins[m_b] += 0.5

    if smoothing > 0:
        for m_a, m_b in combinations(models, 2):
            pair_games[(m_a, m_b)] += smoothing
            pair_games[(m_b, m_a)] += smoothing
            wins[m_a] += smoothing / 2.0
            wins[m_b] += smoothing / 2.0

    strength = {m: 1.0 for m in models}
    for _ in range(iterations):
        next_s: dict[str, float] = {}
        for m in models:
            denom = sum(
                pair_games[(m, o)] / (strength[m] + strength[o])
                for o in models
                if o != m and pair_games[(m, o)] > 0
            )
            next_s[m] = (wins[m] / denom) if denom > 0 else strength[m]
        log_mean = sum(math.log(max(v, 1e-12)) for v in next_s.values()) / len(models)
        geo_mean = math.exp(log_mean)
        strength = {m: max(v / geo_mean, 1e-12) for m, v in next_s.items()}

    return {
        m: round(base_elo + 400.0 * math.log10(strength[m]), 1)
        for m in models
    }


def build_judge_panel_configs(
    judge_specs: list[str],
    *,
    max_tokens: int | None = 1536,
    reasoning_effort: str | None = None,
    timeout_seconds: float = 90.0,
) -> list[JudgeConfig]:
    """Build JudgeConfig instances from model specs, suppressing reasoning tokens on OpenRouter when requested."""
    configs: list[JudgeConfig] = []
    for raw_spec in judge_specs:
        spec = raw_spec.strip()
        if not spec:
            continue
        ep = ModelEndpointConfig.from_target_spec(spec)
        extra: dict[str, Any] = {}
        eff = reasoning_effort
        if ep.provider == "openrouter":
            model_l = (ep.model or "").lower()
            if eff is None:
                # Default lightweight reasoning suppression for OpenRouter pairwise judges
                if "gpt-6-luna" in model_l or "gpt-6" in model_l or "gemini" in model_l:
                    extra["reasoning"] = {"effort": "minimal"}
                else:
                    extra["reasoning"] = {"enabled": False}
            elif eff == "none":
                extra["reasoning"] = {"enabled": False}
                eff = None
            else:
                extra["reasoning"] = {"effort": eff}
                eff = None
        configs.append(
            JudgeConfig(
                provider=ep.provider,
                model=ep.model,
                max_tokens=max_tokens,
                reasoning_effort=eff,
                extra_params=extra,
                timeout_seconds=timeout_seconds,
            )
        )
    if not configs:
        raise ValueError("有効な審判モデル指定が1件もありません。")
    return configs


def _load_builtin_source_texts() -> dict[str, str]:
    sources: dict[str, str] = {}
    for ds_name, meta in DATASET_CATALOG.items():
        if meta.get("task_type") != "revision":
            continue
        try:
            _, tasks = get_dataset_tasks(ds_name)
        except Exception:
            continue
        for t in tasks:
            if t.source_text:
                sources[t.task_id] = t.source_text
    return sources


def _extract_source_text_from_prompt(prompt: str) -> str:
    marker = "【原文】"
    idx = prompt.find(marker)
    if idx < 0:
        return ""
    return prompt[idx + len(marker) :].lstrip("：\n: \t").strip()


def load_outputs_for_tournament(
    paths: list[str | Path],
    *,
    trial: int = 1,
) -> list[dict[str, Any]]:
    """Load saved benchmark JSONL file(s) into normalized tournament records."""
    builtin_sources = _load_builtin_source_texts()
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()

    for path_like in paths:
        p = Path(path_like)
        if not p.exists():
            raise FileNotFoundError(f"出力JSONLファイルが見つかりません: {p}")
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            row_trial = int(row.get("trial", 1))
            if trial > 0 and row_trial != trial:
                continue
            model_label = str(row.get("model") or row.get("model_label") or "").strip()
            task_id = str(row.get("task_id") or "").strip()
            if not model_label or not task_id:
                continue
            dedup_key = (model_label, task_id, row_trial)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            prompt = str(row.get("prompt") or "")
            source_text = (
                str(row.get("source_text") or "").strip()
                or builtin_sources.get(task_id, "")
                or _extract_source_text_from_prompt(prompt)
            )
            task_type = str(row.get("task_type") or ("revision" if source_text else "generation"))
            records.append(
                {
                    "model": model_label,
                    "model_name": str(row.get("model_name") or model_label),
                    "task_id": task_id,
                    "task_type": task_type,
                    "trial": row_trial,
                    "prompt": prompt,
                    "source_text": source_text,
                    "text": str(row.get("text") or ""),
                }
            )
    return records


def records_from_corpora(
    corpora: list[CorpusReport],
    *,
    raw_texts_by_doc_id: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Convert in-memory CorpusReport(s) into tournament records (using raw_texts map when available)."""
    builtin_sources = _load_builtin_source_texts()
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for corpus in corpora:
        for doc in corpus.documents:
            meta = doc.generation_meta or {}
            model_label = str(meta.get("model_label") or "").strip()
            task_id = str(meta.get("task_id") or "").strip()
            trial = int(meta.get("trial", 1))
            if not model_label or not task_id:
                continue
            dedup_key = (model_label, task_id, trial)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            prompt = str(meta.get("prompt") or "")
            source_text = (
                str(meta.get("source_text") or "").strip()
                or builtin_sources.get(task_id, "")
                or _extract_source_text_from_prompt(prompt)
            )
            text = (
                raw_texts_by_doc_id.get(doc.doc_id, "")
                if raw_texts_by_doc_id is not None
                else str(meta.get("text") or "")
            )
            records.append(
                {
                    "model": model_label,
                    "model_name": str(meta.get("model_name") or model_label),
                    "task_id": task_id,
                    "task_type": str(meta.get("task_type") or ("revision" if source_text else "generation")),
                    "trial": trial,
                    "prompt": prompt,
                    "source_text": source_text,
                    "text": text,
                }
            )
    return records


def _select_task_pairs(
    models: list[str],
    *,
    pairing: PairingMode,
    task_idx: int,
    swiss_pairs_per_task: int | None = None,
) -> list[tuple[str, str]]:
    if pairing == "round_robin" or len(models) <= 3:
        return list(combinations(models, 2))
    # Swiss-style rotating circle pairing so every model faces balanced opponents across tasks
    n = len(models)
    ring = list(models)
    if n % 2 == 1:
        ring.append("__BYE__")
    m = len(ring)
    rounds_needed = swiss_pairs_per_task if swiss_pairs_per_task and swiss_pairs_per_task > 0 else 1
    pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for r_off in range(min(rounds_needed, m - 1)):
        rot = (task_idx + r_off) % (m - 1)
        rotated = [ring[0]] + ring[1 + rot :] + ring[1 : 1 + rot]
        for i in range(m // 2):
            a, b = rotated[i], rotated[m - 1 - i]
            if "__BYE__" in (a, b):
                continue
            canon = (a, b) if a < b else (b, a)
            if canon not in seen_pairs:
                seen_pairs.add(canon)
                pairs.append(canon)
    return pairs


def _match_cache_key(
    task_id: str,
    model_a: str,
    model_b: str,
    judge_ids: list[str],
    exclude_self_judge: bool,
) -> str:
    return json.dumps(
        {
            "task_id": task_id,
            "model_a": model_a,
            "model_b": model_b,
            "judges": judge_ids,
            "exclude_self": exclude_self_judge,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def render_close_calls_markdown(
    report: PairwiseTournamentReport,
    *,
    seed: int = 42,
    max_items: int = 12,
) -> tuple[str, dict[str, Any]]:
    """Generate a blind A/B human triage sheet containing only close calls / judge disagreements."""
    rng = random.Random(seed)
    lines: list[str] = [
        "# 人間吟味用トリアージシート（接戦・判定割れペア抽出）",
        "",
        f"- **全対戦数**: {report.reliability.get('total_matchups', 0)} / **接戦・判定割れ**: {len(report.close_calls)}件",
        "- 匿名化された Candidate 1 / Candidate 2 を読み比べ、審判が割れた理由と自分の読後感を照合してください。",
        "- 対応表（モデル名の種明かし）は別ファイル `close_calls_key.json` に保存されています。",
        "",
    ]
    key_map: dict[str, Any] = {"seed": seed, "items": []}

    if not report.close_calls:
        lines.append("接戦・判定割れペアは検出されませんでした（全対戦で審判パネルが明確に一致しました）。")
        return "\n".join(lines), key_map

    for idx, cc in enumerate(report.close_calls[:max_items], start=1):
        swap = rng.choice([False, True])
        c1_model = cc["model_b"] if swap else cc["model_a"]
        c2_model = cc["model_a"] if swap else cc["model_b"]
        c1_text = cc.get("text_b", "") if swap else cc.get("text_a", "")
        c2_text = cc.get("text_a", "") if swap else cc.get("text_b", "")
        panel_w = cc.get("winner", "tie")
        if swap and panel_w in ("A", "B"):
            blind_w = "Candidate_2" if panel_w == "A" else "Candidate_1"
        elif panel_w in ("A", "B"):
            blind_w = "Candidate_1" if panel_w == "A" else "Candidate_2"
        else:
            blind_w = "tie"

        key_map["items"].append(
            {
                "case_id": f"Case_{idx:02d}",
                "task_id": cc["task_id"],
                "Candidate_1": c1_model,
                "Candidate_2": c2_model,
                "panel_winner_model": (
                    cc["model_a"] if panel_w == "A" else (cc["model_b"] if panel_w == "B" else "tie")
                ),
            }
        )

        lines.extend(
            [
                f"---",
                f"## Case {idx:02d}: `{cc['task_id']}`（パネル判定: `{blind_w}`）",
                "",
            ]
        )
        if cc.get("prompt"):
            lines.extend(["**【元の依頼】**", "", f"> {cc['prompt'].replace(chr(10), chr(10) + '> ')}", ""])
        if cc.get("source_text"):
            lines.extend(["**【推敲前の原文】**", "", f"> {cc['source_text'].replace(chr(10), chr(10) + '> ')}", ""])

        lines.extend(
            [
                "### Candidate 1",
                "",
                c1_text or "（空出力）",
                "",
                "### Candidate 2",
                "",
                c2_text or "（空出力）",
                "",
                "**審判パネルの割れメモ（参考）**:",
            ]
        )
        for pj in cc.get("per_judge") or []:
            jw = pj.get("winner", "tie")
            if swap and jw in ("A", "B"):
                jw_disp = "Candidate_2" if jw == "A" else "Candidate_1"
            elif jw in ("A", "B"):
                jw_disp = "Candidate_1" if jw == "A" else "Candidate_2"
            else:
                jw_disp = "tie"
            pb_tag = " [位置逆転]" if pj.get("position_bias_detected") else ""
            lines.append(f"- `{pj.get('judge_id')}` → **{jw_disp}**{pb_tag}: {pj.get('reason_ab', '')}")
        lines.extend(
            [
                "",
                "**人間メモ**: `[ ] Candidate 1 勝ち  [ ] Candidate 2 勝ち  [ ] 引き分け` / 理由: ",
                "",
            ]
        )

    return "\n".join(lines), key_map


def render_pairwise_markdown(report: PairwiseTournamentReport) -> str:
    """Render pairwise tournament rankings, 5-axis matrix, quirks, and reliability diagnostics."""
    rel = report.reliability
    lines: list[str] = [
        "# ペアワイズ比較トーナメントレポート（5観点・順序入替クロスファミリー審判）",
        "",
        f"- **審判パネル**: {', '.join(f'`{s}`' for s in report.judge_specs)}"
        f"（自己ファミリー除外: `{'ON' if report.exclude_self_judge else 'OFF'}`）",
        f"- **対戦数**: {rel.get('total_matchups', 0)}（うち不戦勝スキップ: {rel.get('walkover_matchups', 0)}件 / 接戦・判定割れ: {rel.get('close_call_count', 0)}件）",
        f"- **審判信頼性**: AB/BA 位置逆転率 `{rel.get('position_bias_rate', 0.0) * 100:.1f}%`"
        + (
            f" / 異審判間一致率（tie除く） `{rel['inter_judge_agreement_rate'] * 100:.1f}%`"
            if rel.get("inter_judge_agreement_rate") is not None
            else ""
        )
        + f" / **審判実測コスト**: `${rel.get('total_cost_usd', 0.0):.4f}`",
        "",
        "## 1. 総合ランキング（Bradley-Terry Elo ＆ 5観点別勝率）",
        "",
        "| 順位 | モデル | BT Elo | 総合勝率 | 勝-敗-分 (不戦敗) | "
        + " | ".join(PAIRWISE_AXIS_LABELS[ax] for ax in PAIRWISE_AXES)
        + " |",
        "|---:|---|---:|---:|---:|" + "---:|" * len(PAIRWISE_AXES),
    ]

    for rank, m in enumerate(report.models, start=1):
        rc = report.record_counts.get(m, {})
        wlt = f"{rc.get('wins', 0)}-{rc.get('losses', 0)}-{rc.get('ties', 0)} ({rc.get('walkover_losses', 0)})"
        ax_cells = " | ".join(
            f"{report.axis_win_rates.get(m, {}).get(ax, 0.0):.0f}%"
            for ax in PAIRWISE_AXES
        )
        lines.append(
            f"| {rank} | **{m}** | {report.elo_ratings.get(m, 1500.0):.1f} "
            f"| **{report.win_rates.get(m, 0.0):.1f}%** | {wlt} | {ax_cells} |"
        )

    lines.extend(["", "## 2. 直接対決マトリクス（行モデルの勝率）", ""])
    lines.append("| 行 \\ 列 | " + " | ".join(report.models) + " |")
    lines.append("|---|" + "---:|" * len(report.models))
    for m1 in report.models:
        cells: list[str] = []
        for m2 in report.models:
            if m1 == m2:
                cells.append("—")
            else:
                cell = (report.head_to_head.get(m1) or {}).get(m2)
                if cell and cell.get("games", 0) > 0:
                    cells.append(f"{cell['win_rate']:.0f}% ({cell['wins']:.1f}/{int(cell['games'])})")
                else:
                    cells.append("-")
        lines.append(f"| **{m1}** | " + " | ".join(cells) + " |")

    lines.extend(["", "## 3. モデル別の強み・弱み（クセ自動プロファイル）", ""])
    for m in report.models:
        q = report.model_quirks.get(m, {})
        s_str = ", ".join(f"{tag}({cnt})" for tag, cnt in q.get("strengths", [])[:5]) or "なし"
        w_str = ", ".join(f"{tag}({cnt})" for tag, cnt in q.get("weaknesses", [])[:5]) or "なし"
        lines.append(f"### {m}")
        lines.append(f"- **主な勝因タグ**: {s_str}")
        lines.append(f"- **主な敗因タグ**: {w_str}")
        excerpts = q.get("sample_excerpts") or []
        if excerpts:
            lines.append("- **敗因となった代表抜粋**:")
            for ex in excerpts[:3]:
                lines.append(f"  - {ex}")
        lines.append("")

    per_j = rel.get("per_judge_stats") or {}
    if per_j:
        lines.extend(
            [
                "## 4. 審判モデル別 安定性・コスト",
                "",
                "| 審判 | 判定回数 | 位置逆転率 | 実測コスト(USD) |",
                "|---|---:|---:|---:|",
            ]
        )
        for jid, st in per_j.items():
            lines.append(
                f"| `{jid}` | {st['judgments']} | {st['position_bias_rate'] * 100:.1f}% "
                f"| ${st['cost_usd']:.4f} |"
            )
        lines.append("")

    if report.artifacts:
        lines.extend(["## 5. 保存された成果物", ""])
        for k, path_str in report.artifacts.items():
            lines.append(f"- **{k}**: `{path_str}`")
        lines.append("")

    return "\n".join(lines)


def run_pairwise_tournament(
    *,
    records: list[dict[str, Any]] | None = None,
    jsonl_paths: list[str | Path] | None = None,
    corpora: list[CorpusReport] | None = None,
    raw_texts_by_doc_id: dict[str, str] | None = None,
    judge_configs: list[JudgeConfig] | None = None,
    judge_specs: list[str] | None = None,
    exclude_self_judge: bool = True,
    pairing: PairingMode = "round_robin",
    swiss_pairs_per_task: int = 1,
    models_filter: list[str] | None = None,
    tasks_filter: list[str] | None = None,
    min_valid_chars: int = DEFAULT_MIN_VALID_PAIRWISE_CHARS,
    max_workers: int = 6,
    cache_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    llm_caller=call_llm_json,
    progress_callback: Callable[[str], None] | None = None,
) -> PairwiseTournamentReport:
    """Run a pairwise tournament across saved or in-memory model outputs with .part cache resume."""
    all_records: list[dict[str, Any]] = []
    if records:
        all_records.extend(records)
    if jsonl_paths:
        all_records.extend(load_outputs_for_tournament(jsonl_paths))
    if corpora:
        all_records.extend(records_from_corpora(corpora, raw_texts_by_doc_id=raw_texts_by_doc_id))

    if not all_records:
        raise ValueError("ペアワイズ対戦の対象レコードが見つかりません。")

    if judge_configs is None:
        effective_specs = list(judge_specs) if judge_specs else list(DEFAULT_PAIRWISE_PANEL_SPECS)
        judge_configs = build_judge_panel_configs(effective_specs)
    else:
        effective_specs = [cfg.judge_id for cfg in judge_configs]

    if models_filter:
        allowed_m = set(models_filter)
        all_records = [r for r in all_records if r["model"] in allowed_m]
    if tasks_filter:
        allowed_t = set(tasks_filter)
        all_records = [r for r in all_records if r["task_id"] in allowed_t]

    # Organize by task_id -> model -> record
    by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    model_set: list[str] = []
    for r in all_records:
        m = str(r["model"])
        t = str(r["task_id"])
        if m not in model_set:
            model_set.append(m)
        by_task[t][m] = r

    if len(model_set) < 2:
        raise ValueError(f"ペアワイズ対戦には2モデル以上が必要です（検出: {model_set}）。")

    judge_ids = [cfg.judge_id for cfg in judge_configs]

    # Resolve cache (.part file for crash/resume safety)
    part_path: Path | None = None
    if cache_path is not None:
        part_path = Path(cache_path)
    elif output_dir is not None:
        part_path = Path(output_dir) / "pairwise_matches.jsonl.part"

    cached_results: dict[str, dict[str, Any]] = {}
    if part_path is not None and part_path.exists():
        for raw_line in part_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            try:
                obj = json.loads(raw_line)
                if "cache_key" in obj and "result" in obj:
                    cached_results[str(obj["cache_key"])] = obj["result"]
            except Exception:
                continue

    # Enumerate matchups
    jobs: list[dict[str, Any]] = []
    for t_idx, task_id in enumerate(sorted(by_task.keys())):
        task_models = [m for m in model_set if m in by_task[task_id]]
        pairs = _select_task_pairs(
            task_models,
            pairing=pairing,
            task_idx=t_idx,
            swiss_pairs_per_task=swiss_pairs_per_task,
        )
        for m_a, m_b in pairs:
            rec_a = by_task[task_id][m_a]
            rec_b = by_task[task_id][m_b]
            ckey = _match_cache_key(task_id, m_a, m_b, judge_ids, exclude_self_judge)
            jobs.append(
                {
                    "cache_key": ckey,
                    "task_id": task_id,
                    "task_type": rec_a.get("task_type") or rec_b.get("task_type") or "generation",
                    "prompt": rec_a.get("prompt") or rec_b.get("prompt") or "",
                    "source_text": rec_a.get("source_text") or rec_b.get("source_text") or "",
                    "model_a": m_a,
                    "model_b": m_b,
                    "model_a_name": rec_a.get("model_name") or m_a,
                    "model_b_name": rec_b.get("model_name") or m_b,
                    "text_a": rec_a.get("text") or "",
                    "text_b": rec_b.get("text") or "",
                }
            )

    pending_jobs = [j for j in jobs if j["cache_key"] not in cached_results]
    if progress_callback:
        progress_callback(
            f"ペアワイズ対戦: 全{len(jobs)}対戦（キャッシュ再利用 {len(jobs) - len(pending_jobs)}件 / 新規 {len(pending_jobs)}件）"
        )

    if part_path is not None:
        part_path.parent.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    completed = {"n": len(jobs) - len(pending_jobs)}

    def _run_job(job: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        res = judge_pairwise_panel(
            job["text_a"],
            job["text_b"],
            judge_configs,
            model_a_name=job["model_a_name"],
            model_b_name=job["model_b_name"],
            task_prompt=job["prompt"],
            source_text=job["source_text"],
            detailed=True,
            exclude_self_judge=exclude_self_judge,
            min_valid_chars=min_valid_chars,
            llm_caller=llm_caller,
            parallel=True,
        )
        with lock:
            cached_results[job["cache_key"]] = res
            if part_path is not None:
                with part_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "cache_key": job["cache_key"],
                                "task_id": job["task_id"],
                                "model_a": job["model_a"],
                                "model_b": job["model_b"],
                                "result": res,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            completed["n"] += 1
            if progress_callback:
                progress_callback(
                    f"ペアワイズ ({completed['n']}/{len(jobs)}): "
                    f"{job['task_id']} {job['model_a']} vs {job['model_b']} -> {res['winner']}"
                )
        return job["cache_key"], res

    if pending_jobs:
        workers = max(1, min(int(max_workers), len(pending_jobs)))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="aislop-pw") as pool:
                futs = [pool.submit(_run_job, j) for j in pending_jobs]
                for fut in as_completed(futs):
                    fut.result()
        else:
            for j in pending_jobs:
                _run_job(j)

    # ---------------- Aggregate Tournament Statistics ----------------
    bt_matches: list[tuple[str, str, str]] = []
    record_counts: dict[str, dict[str, int]] = {
        m: {"wins": 0, "losses": 0, "ties": 0, "walkover_wins": 0, "walkover_losses": 0, "games": 0}
        for m in model_set
    }
    win_points: dict[str, float] = {m: 0.0 for m in model_set}
    axis_points: dict[str, dict[str, float]] = {m: {ax: 0.0 for ax in PAIRWISE_AXES} for m in model_set}
    axis_games: dict[str, dict[str, int]] = {m: {ax: 0 for ax in PAIRWISE_AXES} for m in model_set}
    h2h_raw: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])

    strength_tags: dict[str, Counter[str]] = defaultdict(Counter)
    weakness_tags: dict[str, Counter[str]] = defaultdict(Counter)
    sample_excerpts: dict[str, list[str]] = defaultdict(list)

    per_judge_pb: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [pb, total]
    per_judge_cost: dict[str, float] = defaultdict(float)
    agree_num = 0
    agree_den = 0
    total_pb_num = 0
    total_pb_den = 0
    total_cost_usd = 0.0
    walkover_count = 0

    matches_summary: list[dict[str, Any]] = []
    close_calls: list[dict[str, Any]] = []

    for job in jobs:
        res = cached_results[job["cache_key"]]
        m_a, m_b = job["model_a"], job["model_b"]
        winner = str(res.get("winner", "tie"))
        is_walkover = bool(res.get("walkover"))
        if is_walkover:
            walkover_count += 1

        bt_matches.append((m_a, m_b, winner))
        record_counts[m_a]["games"] += 1
        record_counts[m_b]["games"] += 1
        h2h_raw[(m_a, m_b)][1] += 1.0
        h2h_raw[(m_b, m_a)][1] += 1.0

        if winner == "A":
            win_points[m_a] += 1.0
            record_counts[m_a]["wins"] += 1
            record_counts[m_b]["losses"] += 1
            h2h_raw[(m_a, m_b)][0] += 1.0
            if is_walkover:
                record_counts[m_a]["walkover_wins"] += 1
                record_counts[m_b]["walkover_losses"] += 1
        elif winner == "B":
            win_points[m_b] += 1.0
            record_counts[m_b]["wins"] += 1
            record_counts[m_a]["losses"] += 1
            h2h_raw[(m_b, m_a)][0] += 1.0
            if is_walkover:
                record_counts[m_b]["walkover_wins"] += 1
                record_counts[m_a]["walkover_losses"] += 1
        else:
            win_points[m_a] += 0.5
            win_points[m_b] += 0.5
            record_counts[m_a]["ties"] += 1
            record_counts[m_b]["ties"] += 1
            h2h_raw[(m_a, m_b)][0] += 0.5
            h2h_raw[(m_b, m_a)][0] += 0.5

        ax_w = res.get("axis_winners") or {}
        for ax in PAIRWISE_AXES:
            aw = str(ax_w.get(ax, "tie"))
            axis_games[m_a][ax] += 1
            axis_games[m_b][ax] += 1
            if aw == "A":
                axis_points[m_a][ax] += 1.0
            elif aw == "B":
                axis_points[m_b][ax] += 1.0
            else:
                axis_points[m_a][ax] += 0.5
                axis_points[m_b][ax] += 0.5

        if winner in ("A", "B"):
            win_m = m_a if winner == "A" else m_b
            lose_m = m_b if winner == "A" else m_a
            for tag in res.get("winner_strengths") or []:
                strength_tags[win_m][str(tag)] += 1
            for tag in res.get("loser_weaknesses") or []:
                weakness_tags[lose_m][str(tag)] += 1
            ex_map = res.get("decisive_excerpts") or {}
            lose_side = "B" if winner == "A" else "A"
            for ex in ex_map.get(lose_side) or []:
                entry = f"[{job['task_id']}] {ex}"
                if entry not in sample_excerpts[lose_m] and len(sample_excerpts[lose_m]) < 6:
                    sample_excerpts[lose_m].append(entry)

        total_cost_usd += float(res.get("cost_usd") or 0.0)
        per_j_list = res.get("per_judge") or []
        decisive_j_votes: list[str] = []
        for pj in per_j_list:
            jid = str(pj.get("judge_id", "unknown"))
            per_judge_pb[jid][1] += 1
            total_pb_den += 1
            if pj.get("position_bias_detected"):
                per_judge_pb[jid][0] += 1
                total_pb_num += 1
            per_judge_cost[jid] += float(pj.get("cost_usd") or 0.0)
            jw = str(pj.get("winner", "tie"))
            if jw in ("A", "B"):
                decisive_j_votes.append(jw)
        for v1, v2 in combinations(decisive_j_votes, 2):
            agree_den += 1
            if v1 == v2:
                agree_num += 1

        match_compact = {
            "task_id": job["task_id"],
            "task_type": job["task_type"],
            "model_a": m_a,
            "model_b": m_b,
            "winner": winner,
            "axis_winners": dict(ax_w),
            "is_close_call": bool(res.get("is_close_call")),
            "walkover": is_walkover,
            "api_skipped": bool(res.get("api_skipped")),
            "cost_usd": round(float(res.get("cost_usd") or 0.0), 6),
            "excluded_judges": list(res.get("excluded_judges") or []),
            "per_judge": per_j_list,
        }
        matches_summary.append(match_compact)

        if res.get("is_close_call") and not is_walkover:
            close_calls.append(
                {
                    **match_compact,
                    "prompt": job["prompt"],
                    "source_text": job["source_text"],
                    "text_a": job["text_a"],
                    "text_b": job["text_b"],
                }
            )

    elos = compute_bradley_terry_elos(model_set, bt_matches)
    win_rates = {
        m: round((win_points[m] / record_counts[m]["games"] * 100.0) if record_counts[m]["games"] else 0.0, 1)
        for m in model_set
    }
    sorted_models = sorted(model_set, key=lambda m: (elos[m], win_rates[m]), reverse=True)

    axis_win_rates: dict[str, dict[str, float]] = {}
    for m in sorted_models:
        axis_win_rates[m] = {
            ax: round((axis_points[m][ax] / axis_games[m][ax] * 100.0) if axis_games[m][ax] else 0.0, 1)
            for ax in PAIRWISE_AXES
        }

    head_to_head: dict[str, dict[str, dict[str, float]]] = {}
    for m1 in sorted_models:
        head_to_head[m1] = {}
        for m2 in sorted_models:
            if m1 == m2:
                continue
            w, g = h2h_raw[(m1, m2)]
            head_to_head[m1][m2] = {
                "wins": round(w, 2),
                "games": round(g, 2),
                "win_rate": round((w / g * 100.0) if g else 0.0, 1),
            }

    model_quirks: dict[str, dict[str, Any]] = {}
    for m in sorted_models:
        model_quirks[m] = {
            "strengths": strength_tags[m].most_common(8),
            "weaknesses": weakness_tags[m].most_common(8),
            "sample_excerpts": sample_excerpts[m][:6],
        }

    per_judge_stats = {
        jid: {
            "judgments": tot,
            "position_bias_count": pb,
            "position_bias_rate": round(pb / tot, 4) if tot else 0.0,
            "cost_usd": round(per_judge_cost[jid], 6),
        }
        for jid, (pb, tot) in per_judge_pb.items()
    }

    reliability = {
        "total_matchups": len(jobs),
        "walkover_matchups": walkover_count,
        "close_call_count": len(close_calls),
        "position_bias_rate": round(total_pb_num / total_pb_den, 4) if total_pb_den else 0.0,
        "inter_judge_agreement_rate": round(agree_num / agree_den, 4) if agree_den else None,
        "total_cost_usd": round(total_cost_usd, 6),
        "per_judge_stats": per_judge_stats,
    }

    report = PairwiseTournamentReport(
        models=sorted_models,
        elo_ratings=elos,
        win_rates=win_rates,
        record_counts=record_counts,
        axis_win_rates=axis_win_rates,
        head_to_head=head_to_head,
        model_quirks=model_quirks,
        reliability=reliability,
        judge_specs=effective_specs,
        exclude_self_judge=exclude_self_judge,
        pairing_mode=pairing,
        matches=matches_summary,
        close_calls=close_calls,
    )

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        pw_md_path = out_root / "pairwise_report.md"
        pw_json_path = out_root / "pairwise_summary.json"
        cc_md_path = out_root / "close_calls.md"
        cc_key_path = out_root / "close_calls_key.json"

        cc_md, cc_key = render_close_calls_markdown(report)
        cc_md_path.write_text(cc_md, encoding="utf-8")
        cc_key_path.write_text(json.dumps(cc_key, ensure_ascii=False, indent=2), encoding="utf-8")

        report.artifacts["pairwise_report_markdown"] = str(pw_md_path)
        report.artifacts["pairwise_summary_json"] = str(pw_json_path)
        report.artifacts["close_calls_markdown"] = str(cc_md_path)
        report.artifacts["close_calls_key_json"] = str(cc_key_path)
        if part_path is not None:
            report.artifacts["pairwise_cache_jsonl"] = str(part_path)

        pw_md_path.write_text(render_pairwise_markdown(report), encoding="utf-8")
        pw_json_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    return report
