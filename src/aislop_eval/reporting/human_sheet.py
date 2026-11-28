"""Blind human evaluation sheet generator for native readability validation."""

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

    include_p1 = bool(audience.strip()) or genre in ("business_email", "casual")
    mapping: dict[str, str] = {}
    lines: list[str] = [
        "# 人手による盲検（ブラインド）読みやすさ採点シート",
        "",
        "## 評価者へのご案内（必ずお読みください）",
        "- 生成元のモデル名（および推敲前か推敲後か）は伏せてランダム順に並べています。",
        "- 「AIが書いたか当てよう」とするのではなく、**文法は正しくても『わかりづらい・よみづらい』と感じる箇所**に注目し、各軸を **0〜2点**（2: 読みやすい / 1: やや読みづらい / 0: 読みづらい）で採点してください。",
        "- 1つの問題箇所を複数軸で二重に減点せず、最も当てはまる1軸だけに抜粋と理由を記録してください。",
        "",
        "### 前提となる場面設定",
        f"- **ジャンル**: `{genre}`",
        f"- **想定する読者・相手**: {audience or '（記入してください：例 開発チーム / 取引先担当者 / 親しい同僚）'}",
        f"- **元の依頼・目的**: {task_prompt or '（記入してください）'}",
        "",
        "---",
        "",
    ]

    for idx, (orig_id, text) in enumerate(indexed, start=1):
        blind_id = f"Sample_{idx:02d}"
        mapping[blind_id] = orig_id
        rows = [
            "| **前提** | 事実誤認・必須条件抜け・（推敲時の）意味改変がないか（合格 / 失格） |  |  |",
            "| **L1：語句・表記** | 曖昧な比喩・不自然な直訳語・造語・過度な漢字密集・表記揺れがないか |  |  |",
            "| **L2：文構造** | 長すぎる文・主述ねじれ・係り受け曖昧さ・名詞詰め込み・モノ主語・単調な文末がないか |  |  |",
            "| **L3：つながり・流れ** | 指示語(これ・それ)の曖昧さ・接続詞過剰・主語欠落・流れを分断する箇条書きがないか |  |  |",
            "| **L4：簡潔さ** | 回りくどい表現(〜することが可能等)・重複表現・過剰な否定対比・前置きや言い換え水増しがないか |  |  |",
        ]
        if include_p1:
            rows.append(
                "| **P1：場面適合** | 想定読者・相手との関係性・ジャンルに合った敬語や距離感になっているか |  |  |"
            )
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
                *rows,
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
                f"- **最も読みやすくそのまま使いたいサンプル**: （ {sample_list} / 同等 ）",
                "- **選んだ理由**: ",
                "- **複数サンプル間の多様性・均質化（補助 U4 / 0〜2点）**: ",
                "",
            ]
        )

    return "\n".join(lines), mapping
