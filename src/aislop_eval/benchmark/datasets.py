"""Versioned benchmark dataset loader with contrastive pragmatic pairs and constraint gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aislop_eval.core.models import EvalTask

_DATA_DIR = Path(__file__).parent / "data"

_JA_QUICK_6_IDS = (
    "ja_mail_02_resched_formal",
    "ja_casual_02_resched_peer",
    "ja_mail_04_decline_formal",
    "ja_tech_01_db_index",
    "ja_tech_04_code_review",
    "ja_essay_01_morning",
)

DATASET_CATALOG: dict[str, dict[str, Any]] = {
    "ja-core-24": {
        "file": "ja_core_24.jsonl",
        "language": "ja",
        "count": 24,
        "description": "日本語標準ベンチマーク（業務メール・技術解説・日常チャット・エッセイ各6問、同一用件の上下・親疎対照ペア4組＋必須条件チェック付き）",
    },
    "ja-quick-6": {
        "file": "ja_core_24.jsonl",
        "subset_ids": _JA_QUICK_6_IDS,
        "language": "ja",
        "count": 6,
        "description": "日本語高速診断セット（対照ペア・依頼辞退・技術解説・PRレビュー・エッセイの代表6問）",
    },
    "en-core-12": {
        "file": "en_core_12.jsonl",
        "language": "en",
        "count": 12,
        "description": "英語標準ベンチマーク（業務メール・技術解説・Slack雑談・エッセイ各3問、対照ペア2組＋必須条件チェック付き）",
    },
}

# Backwards-compatible aliases
_ALIASES = {
    "ja-mini": "ja-quick-6",
    "ja-standard": "ja-core-24",
    "en-mini": "en-core-12",
}


def list_datasets_metadata() -> dict[str, dict[str, Any]]:
    return dict(DATASET_CATALOG)


def _parse_task_dict(obj: dict[str, Any], idx: int) -> EvalTask:
    return EvalTask(
        task_id=str(obj.get("id") or obj.get("task_id") or f"task_{idx:02d}"),
        prompt=str(obj["prompt"]),
        genre=obj.get("genre", "general"),
        subgenre=str(obj.get("subgenre", "")),
        pair_group=str(obj.get("pair_group", "")),
        audience=str(obj.get("audience", "")),
        language=obj.get("language"),
        must_include=list(obj.get("must_include", [])),
        min_chars=obj.get("min_chars"),
        max_chars=obj.get("max_chars"),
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
    """Load tasks by built-in dataset name (e.g. 'ja-core-24') or custom JSONL/JSON path."""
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
