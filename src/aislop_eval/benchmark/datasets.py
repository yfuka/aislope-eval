"""Versioned business & technical document benchmark dataset loader (pure L1-L4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aislop_eval.core.models import EvalTask

_DATA_DIR = Path(__file__).parent / "data"

_JA_BIZ_QUICK_6_IDS = (
    "ja_biz_plan_01_saas_ringi",
    "ja_biz_plan_03_support_outsource",
    "ja_biz_rep_02_invoice_incident",
    "ja_biz_mail_01_quote_delay",
    "ja_biz_mail_05_price_revision",
    "ja_biz_doc_03_expense_manual",
)

_JA_BIZ_REVISION_QUICK_6_IDS = (
    "ja_biz_rev_01_buzzword_metaphor",
    "ja_biz_rev_02_double_honorific_calque",
    "ja_biz_rev_05_overlong_apology",
    "ja_biz_rev_06_monotonous_style_mix",
    "ja_biz_rev_07_connective_demo",
    "ja_biz_rev_10_sate_itadaku_cushion",
)

_JA_TECH_QUICK_6_IDS = (
    "ja_tech_spec_01_rate_limit",
    "ja_tech_arch_02_sync_vs_async",
    "ja_tech_guide_03_slow_query",
    "ja_tech_comm_02_release_note",
    "ja_tech_pair_01_cache_dev",
    "ja_tech_pair_02_cache_biz",
)

_JA_TECH_REVISION_QUICK_6_IDS = (
    "ja_rev_01_vague_metaphor",
    "ja_rev_02_calque_translation",
    "ja_rev_04_noun_stack",
    "ja_rev_05_overlong_clause",
    "ja_rev_07_connective_demo",
    "ja_rev_12_mixed_dense_spec",
)

_JA_FRONTIER_GEN_4_IDS = (
    "ja_frontier_gen_01_noisy_minutes_exec",
    "ja_frontier_gen_02_price_and_deprecation",
    "ja_frontier_gen_03_sales_vs_dev_tradeoff",
    "ja_frontier_gen_04_complex_api_spec",
)

_JA_FRONTIER_REV_4_IDS = (
    "ja_frontier_rev_01_hidden_logic_flaws",
    "ja_frontier_rev_02_apology_liability_boundary",
    "ja_frontier_rev_03_dense_compression",
    "ja_frontier_rev_04_incident_to_exec",
)

DATASET_CATALOG: dict[str, dict[str, Any]] = {
    "ja-biz-24": {
        "file": "ja_biz_24.jsonl",
        "language": "ja",
        "task_type": "generation",
        "count": 24,
        "description": (
            "日本語ビジネス文書標準ベンチマーク（企画・提案・稟議6・報告・共有6・"
            "依頼・社外メール6・解説・FAQ・マニュアル6問）。リズムと言葉遣いを含む純粋L1〜L4で評価"
        ),
    },
    "ja-biz-quick-6": {
        "file": "ja_biz_24.jsonl",
        "subset_ids": _JA_BIZ_QUICK_6_IDS,
        "language": "ja",
        "task_type": "generation",
        "count": 6,
        "description": (
            "日本語ビジネス文書・高速診断セット（稟議書・比較検討メモ・誤送信トラブル報告・"
            "見積遅延お詫びメール・価格改定案内メール・経費精算マニュアルの代表6問）"
        ),
    },
    "ja-biz-revision-12": {
        "file": "ja_biz_revision_12.jsonl",
        "language": "ja",
        "task_type": "revision",
        "count": 12,
        "description": (
            "日本語ビジネス文書・推敲ベンチマーク（バズワード・二重敬語・単調リズム・文体混在・"
            "させていただく連発・過剰クッション等を含む原文12問。推敲後のL1〜L4と改善幅Δを計測）"
        ),
    },
    "ja-biz-revision-quick-6": {
        "file": "ja_biz_revision_12.jsonl",
        "subset_ids": _JA_BIZ_REVISION_QUICK_6_IDS,
        "language": "ja",
        "task_type": "revision",
        "count": 6,
        "description": (
            "日本語ビジネス文書・推敲 高速診断セット（バズワード・二重敬語・過長お詫びメール・"
            "単調リズム/文体混在・接続詞/指示語・させていただく/過剰クッションの厳選6問）"
        ),
    },
    "ja-tech-24": {
        "file": "ja_tech_24.jsonl",
        "language": "ja",
        "task_type": "generation",
        "count": 24,
        "description": (
            "日本語技術文書標準ベンチマーク（仕様書5・設計比較ADR5・手順書4・実務技術文書4・"
            "読者レベル別解説6問）。全24問を純粋なコア4軸（L1〜L4）で評価"
        ),
    },
    "ja-tech-quick-6": {
        "file": "ja_tech_24.jsonl",
        "subset_ids": _JA_TECH_QUICK_6_IDS,
        "language": "ja",
        "task_type": "generation",
        "count": 6,
        "description": (
            "日本語技術文書・高速診断セット（条件分岐仕様書・ADR比較・障害ランブック・"
            "破壊的変更リリースノート・開発者/非エンジニア向け解説の代表6問）"
        ),
    },
    "ja-tech-revision-12": {
        "file": "ja_tech_revision_12.jsonl",
        "language": "ja",
        "task_type": "revision",
        "count": 12,
        "description": (
            "日本語技術文書・推敲ベンチマーク（L1〜L4の典型的な読みづらさを含む原文12問。"
            "推敲後のL1〜L4スコアと原文からの改善幅Δを計測）"
        ),
    },
    "ja-tech-revision-quick-6": {
        "file": "ja_tech_revision_12.jsonl",
        "subset_ids": _JA_TECH_REVISION_QUICK_6_IDS,
        "language": "ja",
        "task_type": "revision",
        "count": 6,
        "description": (
            "日本語技術文書・推敲 高速診断セット（曖昧比喩・英語直訳調・名詞詰め込み・"
            "過長文/二重否定・接続詞/指示語・複合仕様ドラフトの厳選6問）"
        ),
    },
    "en-tech-12": {
        "file": "en_tech_12.jsonl",
        "language": "en",
        "task_type": "generation",
        "count": 12,
        "description": (
            "英語技術文書ベンチマーク（API仕様3・設計比較ADR3・ランブック1・PR/リリース/ポストモーテム3・"
            "読者レベル別解説2問）"
        ),
    },
    "ja-frontier-8": {
        "file": "ja_frontier_8.jsonl",
        "language": "ja",
        "task_type": "mixed",
        "count": 8,
        "description": (
            "フロンティアモデル吟味用・高難度日本語8問（ノイズ混在メモ取捨選択・値上げ＋機能縮小メール・"
            "利害対立調整提案・複雑API仕様の生成4問＋矛盾検出・責任線引きお詫び・無欠損半減圧縮・"
            "技術障害→役員向け書き換えの推敲4問）"
        ),
    },
    "ja-frontier-gen-4": {
        "file": "ja_frontier_8.jsonl",
        "subset_ids": _JA_FRONTIER_GEN_4_IDS,
        "language": "ja",
        "task_type": "generation",
        "count": 4,
        "description": (
            "フロンティアモデル吟味用・高難度生成4問（雑多メモからの経営判断サマリー・"
            "値上げ＋機能縮小同時通知・営業vs開発の仕様調整提案・境界条件入り組むAPI仕様書）"
        ),
    },
    "ja-frontier-rev-4": {
        "file": "ja_frontier_8.jsonl",
        "subset_ids": _JA_FRONTIER_REV_4_IDS,
        "language": "ja",
        "task_type": "revision",
        "count": 4,
        "description": (
            "フロンティアモデル吟味用・高難度推敲4問（数値/時制矛盾の潜む報告書・"
            "謝罪と責任範囲線引きメール・AI水増し企画書の無欠損半減圧縮・開発者障害報告→役員向け翻訳）"
        ),
    },
}

# Backwards-compatible and convenience aliases
_ALIASES = {
    "ja-frontier": "ja-frontier-8",
    "ja-biz": "ja-biz-24",
    "ja-biz-6": "ja-biz-quick-6",
    "ja-biz-rev": "ja-biz-revision-12",
    "ja-biz-rev-12": "ja-biz-revision-12",
    "ja-biz-rev-6": "ja-biz-revision-quick-6",
    "ja-core-24": "ja-tech-24",
    "ja-standard": "ja-tech-24",
    "ja-quick-6": "ja-tech-quick-6",
    "ja-mini": "ja-tech-quick-6",
    "ja-revision": "ja-tech-revision-12",
    "ja-revision-12": "ja-tech-revision-12",
    "ja-revision-6": "ja-tech-revision-quick-6",
    "en-core-12": "en-tech-12",
    "en-mini": "en-tech-12",
}


def list_datasets_metadata() -> dict[str, dict[str, Any]]:
    return dict(DATASET_CATALOG)


def _parse_task_dict(obj: dict[str, Any], idx: int) -> EvalTask:
    raw_type = str(obj.get("task_type") or ("revision" if obj.get("source_text") else "generation"))
    task_type = "revision" if raw_type == "revision" else "generation"
    return EvalTask(
        task_id=str(obj.get("id") or obj.get("task_id") or f"task_{idx:02d}"),
        prompt=str(obj["prompt"]),
        subgenre=str(obj.get("subgenre", "")),
        language=obj.get("language"),
        task_type=task_type,
        source_text=str(obj.get("source_text", "")),
    )


def load_tasks_from_file(path: str | Path) -> list[EvalTask]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"プロンプト定義ファイルが見つかりません: {path}")

    raw = p.read_text(encoding="utf-8").strip()
    items: list[dict[str, Any]] = []
    if p.suffix.lower() == ".jsonl":
        for line in raw.splitlines():
            if line.strip():
                items.append(json.loads(line))
    else:
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else parsed.get("tasks", [])

    tasks = [_parse_task_dict(obj, i) for i, obj in enumerate(items, start=1)]
    if not tasks:
        raise ValueError(f"有効なタスクが含まれていません: {path}")
    return tasks


def get_dataset_tasks(name_or_path: str) -> tuple[str, list[EvalTask]]:
    """Load tasks by built-in dataset name (e.g. 'ja-tech-24') or custom JSONL/JSON path."""
    resolved = _ALIASES.get(name_or_path, name_or_path)
    if resolved in DATASET_CATALOG:
        spec = DATASET_CATALOG[resolved]
        tasks = load_tasks_from_file(_DATA_DIR / spec["file"])
        subset = spec.get("subset_ids")
        if subset:
            wanted = set(subset)
            tasks = [t for t in tasks if t.task_id in wanted]
        return resolved, tasks

    p = Path(name_or_path)
    if p.exists():
        return p.stem, load_tasks_from_file(p)

    available = ", ".join(DATASET_CATALOG.keys())
    raise ValueError(
        f"不明なデータセット指定です: '{name_or_path}'。組み込みデータセット ({available}) またはファイルパスを指定してください。"
    )
