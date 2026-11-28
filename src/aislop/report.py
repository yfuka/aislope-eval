"""Terminal (Rich), Markdown, JSON, and Blind Human Evaluation Sheet formatters."""

from __future__ import annotations

import json
import random
from typing import Any

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aislop.models import CorpusReport, CriterionScore, DocumentReport

_GRADE_STYLE = {
    "good": ("green", "◎ 自然"),
    "warn": ("yellow", "△ ややAI風"),
    "bad": ("red", "× 強いAI臭"),
}

_GRADE_MD = {
    "good": "◎ 自然",
    "warn": "△ ややAIっぽい",
    "bad": "× 強いAI臭さ",
}


def _scope_label(scope: str) -> str:
    if scope == "universal":
        return "言語共通"
    if scope == "japanese":
        return "日本語特有"
    return "複数出力"


def render_terminal_report(corpus: CorpusReport, console: Console | None = None) -> None:
    """Render a CorpusReport (1 or N documents) to the terminal using Rich."""
    con = console or Console()

    # 1. Pairwise comparison header if present
    if corpus.pairwise_comparison is not None and len(corpus.documents) == 2:
        _render_pairwise_terminal(corpus, con)
        return

    # 2. Multi-document overview + Criterion U4 (金太郎飴感)
    if len(corpus.documents) >= 2 and corpus.homogenization is not None:
        u4 = corpus.homogenization
        color, badge = _GRADE_STYLE[u4.grade]
        con.print(
            Panel(
                f"[bold]評価文書数:[/bold] {len(corpus.documents)}件  |  "
                f"[bold]共通④ 金太郎飴感 (U4):[/bold] [{color}]{u4.score:.2f} / 2.00 ({badge})[/{color}]\n"
                f"{u4.summary}\n"
                f"[dim]冒頭類似度={u4.metrics.get('opener_similarity_mean', 0):.2f} / "
                f"構文型重複={u4.metrics.get('syntactic_pos_overlap', 0):.2f} / "
                f"2-gram多様性={u4.metrics.get('distinct_bigram_ratio', 0):.2f} / "
                f"内容類似度={u4.metrics.get('content_tfidf_cosine', 0):.2f}[/dim]",
                title="[bold cyan]複数出力コレクション評価サマリー[/bold cyan]",
                border_style=color,
            )
        )

        overview = Table(title="文書別 スコア一覧 (0.0〜2.0: 高いほど自然)", box=box.SIMPLE_HEAVY)
        overview.add_column("文書ID", style="bold")
        overview.add_column("言語", justify="center")
        overview.add_column("文字数", justify="right")
        overview.add_column("前提品質", justify="center")
        all_cids = list(corpus.documents[0].criteria.keys())
        for d in corpus.documents[1:]:
            for k in d.criteria:
                if k not in all_cids:
                    all_cids.append(k)
        for cid in all_cids:
            overview.add_column(cid, justify="right")

        for d in corpus.documents:
            gate_txt = "[green]PASS[/green]" if d.quality_gate.passed else "[red]FAIL[/red]"
            row = [d.doc_id, d.language, str(d.char_count), gate_txt]
            for cid in all_cids:
                if cid in d.criteria:
                    cs = d.criteria[cid]
                    c_col, _ = _GRADE_STYLE[cs.grade]
                    row.append(f"[{c_col}]{cs.score:.2f}[/{c_col}]")
                else:
                    row.append("-")
            overview.add_row(*row)
        con.print(overview)

    # 3. Detailed per-document report (show full detail for <= 5 docs, or summary note for large batches)
    for doc in corpus.documents[:5]:
        _render_single_doc_terminal(doc, con)
    if len(corpus.documents) > 5:
        con.print(
            f"[dim]※ 全{len(corpus.documents)}件中、先頭5件の詳細を表示しました。"
            "全件の詳細は --format json または --format markdown で出力できます。[/dim]"
        )


def _render_single_doc_terminal(doc: DocumentReport, con: Console) -> None:
    gate_str = (
        "[bold green]合格 (問題なし)[/bold green]"
        if doc.quality_gate.passed
        else f"[bold red]不合格: {'; '.join(doc.quality_gate.issues)}[/bold red]"
    )
    con.print(
        Panel(
            f"[bold]ID:[/bold] {doc.doc_id}  |  [bold]言語:[/bold] {doc.language}  |  "
            f"[bold]ジャンル:[/bold] {doc.genre}  |  [bold]文字数:[/bold] {doc.char_count} "
            f"(散文 {doc.prose_char_count}字 / {doc.sentence_count}文)\n"
            f"[bold]前提ゲート (事実・指示条件):[/bold] {gate_str}",
            title=f"[bold]評価レポート: {doc.doc_id}[/bold]",
            border_style="blue",
        )
    )

    tbl = Table(box=box.ROUNDED, show_lines=False)
    tbl.add_column("区分", style="dim", width=10)
    tbl.add_column("ID", style="bold", width=4)
    tbl.add_column("評価基準", width=34)
    tbl.add_column("スコア", justify="right", width=11)
    tbl.add_column("判定", width=12)
    tbl.add_column("主な計測値・コメント")

    for cid, cs in doc.criteria.items():
        color, badge = _GRADE_STYLE[cs.grade]
        metric_preview = _format_key_metrics(cid, cs)
        tbl.add_row(
            _scope_label(cs.scope),
            cid,
            cs.name,
            f"[{color}]{cs.score:.2f} / 2.00[/{color}]",
            f"[{color}]{badge}[/{color}]",
            f"{cs.summary}\n[dim]{metric_preview}[/dim]",
        )
    con.print(tbl)

    if doc.findings:
        ftbl = Table(title=f"検出された問題箇所 ({len(doc.findings)}件)", box=box.SIMPLE)
        ftbl.add_column("行", justify="right", style="dim", width=4)
        ftbl.add_column("基準", style="bold", width=5)
        ftbl.add_column("種類", width=26)
        ftbl.add_column("該当箇所と改善ヒント")
        for f in doc.findings[:12]:
            sev_col = "red" if f.severity == "high" else ("yellow" if f.severity == "warning" else "cyan")
            detail = f"[bold]「{f.excerpt}」[/bold]\n{f.message}"
            if f.suggestion:
                detail += f"\n[green]→ 改善案: {f.suggestion}[/green]"
            ftbl.add_row(str(f.line), f"[{sev_col}]{f.criterion_id}[/{sev_col}]", f.label, detail)
        con.print(ftbl)


def _render_pairwise_terminal(corpus: CorpusReport, con: Console) -> None:
    doc_a, doc_b = corpus.documents[0], corpus.documents[1]
    pw = corpus.pairwise_comparison or {}
    con.print(
        Panel(
            f"[bold]A:[/bold] {doc_a.doc_id} ({doc_a.char_count}字)   vs   "
            f"[bold]B:[/bold] {doc_b.doc_id} ({doc_b.char_count}字)",
            title="[bold magenta]2文書 比較レポート (A vs B)[/bold magenta]",
            border_style="magenta",
        )
    )

    tbl = Table(title="基準別スコア比較 (0.0〜2.0: 高いほど自然)", box=box.ROUNDED)
    tbl.add_column("ID", style="bold")
    tbl.add_column("評価基準")
    tbl.add_column(f"A: {doc_a.doc_id}", justify="right")
    tbl.add_column(f"B: {doc_b.doc_id}", justify="right")
    tbl.add_column("差分 (B - A)", justify="right")
    tbl.add_column("優位", justify="center")

    all_keys = list(doc_a.criteria.keys())
    for k in doc_b.criteria:
        if k not in all_keys:
            all_keys.append(k)

    for k in all_keys:
        ca = doc_a.criteria.get(k)
        cb = doc_b.criteria.get(k)
        name = (ca or cb).name if (ca or cb) else k
        sa = ca.score if ca else None
        sb = cb.score if cb else None
        if sa is not None and sb is not None:
            diff = sb - sa
            diff_str = f"{diff:+.2f}"
            if abs(diff) < 0.10:
                better = "[dim]同等[/dim]"
            elif diff > 0:
                better = "[bold green]B が自然[/bold green]"
            else:
                better = "[bold cyan]A が自然[/bold cyan]"
            tbl.add_row(k, name, f"{sa:.2f}", f"{sb:.2f}", diff_str, better)
        else:
            tbl.add_row(k, name, f"{sa:.2f}" if sa is not None else "-", f"{sb:.2f}" if sb is not None else "-", "-", "-")

    con.print(tbl)

    if "llm_pairwise" in pw and pw["llm_pairwise"]:
        lp = pw["llm_pairwise"]
        bias_note = (
            " [yellow](※順番入替で判定が反転したため位置バイアスを検知し引き分け扱い)[/yellow]"
            if lp.get("position_bias_detected")
            else " [green](A/B両順で判定一致)[/green]"
        )
        con.print(
            Panel(
                f"[bold]LLMペア選好勝者:[/bold] {lp.get('winner')}{bias_note}\n"
                f"[dim]順1 (A,B):[/dim] {lp.get('reason_ab', '')}\n"
                f"[dim]順2 (B,A):[/dim] {lp.get('reason_ba', '')}",
                title="LLM-as-a-Judge 順序入替ペア判定",
                border_style="cyan",
            )
        )


def _format_key_metrics(cid: str, cs: CriterionScore) -> str:
    parts = [f"{k}={v}" for k, v in cs.metrics.items() if k not in ("local_score",)]
    if cs.source == "hybrid":
        parts.insert(0, f"方式=ローカル+LLM統合")
    return " / ".join(parts[:4])


def render_markdown_report(corpus: CorpusReport) -> str:
    """Render a CorpusReport into clean GitHub-Flavored Markdown."""
    lines: list[str] = ["# AIっぽさ（AI-Likeness）評価レポート", ""]

    if corpus.pairwise_comparison is not None and len(corpus.documents) == 2:
        doc_a, doc_b = corpus.documents[0], corpus.documents[1]
        lines.append(f"## ペア比較：`{doc_a.doc_id}` vs `{doc_b.doc_id}`")
        lines.append("")
        lines.append("| ID | 評価基準 | A スコア | B スコア | 差分 (B - A) | 優位 |")
        lines.append("|---|---|---:|---:|---:|---|")
        for cid in doc_a.criteria:
            sa = doc_a.criteria[cid].score
            sb = doc_b.criteria[cid].score if cid in doc_b.criteria else 0.0
            diff = sb - sa
            win = "同等" if abs(diff) < 0.10 else ("**B**" if diff > 0 else "**A**")
            lines.append(f"| {cid} | {doc_a.criteria[cid].name} | {sa:.2f} | {sb:.2f} | {diff:+.2f} | {win} |")
        lines.append("")
        lp = (corpus.pairwise_comparison or {}).get("llm_pairwise")
        if lp:
            lines.append(f"- **LLM順序入替ペア判定**: `{lp.get('winner')}` （位置バイアス検知: `{lp.get('position_bias_detected')}`）")
            lines.append(f"  - (A, B)順の理由: {lp.get('reason_ab')}")
            lines.append(f"  - (B, A)順の理由: {lp.get('reason_ba')}")
            lines.append("")

    if len(corpus.documents) >= 2 and corpus.homogenization is not None:
        u4 = corpus.homogenization
        lines.extend(
            [
                "## 複数出力の均質化（共通④：金太郎飴感）",
                "",
                f"- **スコア**: **{u4.score:.2f} / 2.00** （{_GRADE_MD[u4.grade]}）",
                f"- **講評**: {u4.summary}",
                f"- **主要指標**: 冒頭類似度 `{u4.metrics.get('opener_similarity_mean', 0):.2f}` / "
                f"構文型重複 `{u4.metrics.get('syntactic_pos_overlap', 0):.2f}` / "
                f"2-gram多様性 `{u4.metrics.get('distinct_bigram_ratio', 0):.2f}` / "
                f"内容類似度 `{u4.metrics.get('content_tfidf_cosine', 0):.2f}`",
                "",
            ]
        )

    for doc in corpus.documents:
        gate = "合格" if doc.quality_gate.passed else f"不合格（{', '.join(doc.quality_gate.issues)}）"
        lines.extend(
            [
                f"## 文書レポート：`{doc.doc_id}`",
                "",
                f"- **言語**: `{doc.language}` / **想定ジャンル**: `{doc.genre}` / **文字数**: {doc.char_count}字（散文 {doc.prose_char_count}字・{doc.sentence_count}文）",
                f"- **前提ゲート**: {gate}",
                "",
                "| 区分 | ID | 評価基準 | スコア (0〜2) | 判定 | サマリー |",
                "|---|---|---|---:|---|---|",
            ]
        )
        for cid, cs in doc.criteria.items():
            lines.append(
                f"| {_scope_label(cs.scope)} | **{cid}** | {cs.name} | **{cs.score:.2f}** | {_GRADE_MD[cs.grade]} | {cs.summary} |"
            )
        lines.append("")

        if doc.findings:
            lines.append("### 検出された問題箇所")
            lines.append("")
            lines.append("| 行 | 基準 | 種類 | 該当箇所 | 指摘と改善ヒント |")
            lines.append("|---:|---|---|---|---|")
            for f in doc.findings[:20]:
                esc_ex = f.excerpt.replace("|", "\\|").replace("\n", " ")
                hint = f"{f.message}" + (f" （改善案: {f.suggestion}）" if f.suggestion else "")
                lines.append(f"| {f.line} | {f.criterion_id} | {f.label} | `{esc_ex}` | {hint} |")
            lines.append("")

    return "\n".join(lines)


def render_json_report(corpus: CorpusReport, include_pos_templates: bool = False) -> str:
    """Serialize a CorpusReport into clean UTF-8 JSON."""
    payload = corpus.to_dict()
    if not include_pos_templates:
        for d in payload.get("documents", []):
            rm = d.get("raw_metrics", {})
            if "pos_templates" in rm:
                rm["pos_template_count"] = len(rm.pop("pos_templates"))
    return json.dumps(payload, ensure_ascii=False, indent=2)


def generate_blind_human_sheet(
    items: list[tuple[str, str]],
    *,
    genre: str = "general",
    audience: str = "",
    task_prompt: str = "",
    seed: int | None = None,
) -> tuple[str, dict[str, str]]:
    """Create a randomized, anonymized Markdown evaluation sheet + secret ID mapping."""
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
