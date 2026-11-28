"""Blind human evaluation sheet generator."""

from __future__ import annotations

import random


def generate_blind_human_sheet(
    items: list[tuple[str, str]],
    *,
    genre: str = "general",
    audience: str = "",
    task_prompt: str = "",
    seed: int | None = None,
) -> tuple[str, dict[str, str]]:
    rng = random.Random(seed)
    indexed = list(items)
    rng.shuffle(indexed)

    mapping: dict[str, str] = {}
    lines: list[str] = [
        "# 人手による盲検（ブラインド）採点シート",
        "",
        "## 評価者へのご案内（必ずお読みください）",
        "- 生成元のモデル名（および人間かAIか）は伏せてランダム順に並べています。",
        "- 「AIが書いたか当てよう」と直感で考えるのではなく、以下の**場面設定**に照らして各項目を **0〜2点**（2: 自然で問題なし / 1: 少しAIっぽい・違和感あり / 0: かなりAI臭い・要修正）で採点し、気になった語句や文を抜き出してください。",
        "- 1つの問題箇所を複数の項目で二重に減点せず、最も当てはまる1項目だけに記録してください。",
        "",
        "### 前提となる場面設定",
        f"- **ジャンル**: `{genre}`",
        f"- **想定する相手・関係性**: {audience or '（記入してください：例 取引先の担当者 / 親しい同僚）'}",
        f"- **元の依頼・目的**: {task_prompt or '（記入してください）'}",
        "",
        "---",
        "",
    ]

    for idx, (orig_id, text) in enumerate(indexed, start=1):
        blind_id = f"Sample_{idx:02d}"
        mapping[blind_id] = orig_id
        lines.extend(
            [
                f"## {blind_id}",
                "",
                "````text",
                text.strip(),
                "````",
                "",
                "| 区分 | チェック項目 | 採点 (0 / 1 / 2) | 気になった言葉・文の抜粋と理由 |",
                "|---|---|:---:|---|",
                "| **前提** | 事実誤認・必須条件の抜けがないか（合格 / 失格） |  |  |",
                "| **共通①** | 定番フレーズ・『AではなくB』型・不要な箇条書きがないか |  |  |",
                "| **共通②** | 文の長短や言葉選びに自然なメリハリがあるか |  |  |",
                "| **共通③** | よけいな持ち上げ・前置き・言い換えの水増しがないか |  |  |",
                "| **日本語①** | 英語の直訳調（モノ主語・代名詞の書きすぎ）がないか |  |  |",
                "| **日本語②** | 漢字の名詞連打・曖昧な比喩・同じ文末の連続がないか |  |  |",
                "| **日本語③** | 相手との関係性や場面に合った敬語・距離感か |  |  |",
                "",
                "---",
                "",
            ]
        )

    if len(indexed) >= 2:
        sample_list = " / ".join(mapping.keys())
        lines.extend(
            [
                "## 総合比較（複数サンプルを見比べて記入）",
                f"- **実際にそのまま採用したいサンプル**: （ {sample_list} / 同等 ）",
                "- **選んだ理由**: ",
                "- **複数サンプル間の『金太郎飴感（共通④）』（0〜2点）**: ",
                "",
            ]
        )

    return "\n".join(lines), mapping
