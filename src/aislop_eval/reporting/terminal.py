"""Rich terminal formatters for native readability reports, leaderboards, and datasets."""

from __future__ import annotations

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aislop_eval.core.models import (
    CorpusReport,
    CriterionScore,
    DocumentReport,
    EvalTask,
    LeaderboardEntry,
    score_to_grade,
)

GRADE_STYLE = {
    "good": ("green", "◎ 読みやすい"),
    "warn": ("yellow", "△ やや読みづらい"),
    "bad": ("red", "× 読みづらい"),
}


def scope_label(scope: str) -> str:
    if scope == "core":
        return "コア4軸"
    if scope == "conditional":
        return "場面適合"
    if scope == "diagnostic":
        return "補助診断"
    if scope == "universal":
        return "言語共通"
    if scope == "japanese":
        return "日本語特有"
    return "複数出力"


def _leaderboard_columns(entries: list[LeaderboardEntry]) -> list[str]:
    has_new = any(
        any(k in e.criterion_means for k in ("L1", "L2", "L3", "L4"))
        for e in entries
    )
    if has_new or not entries:
        return ["L1", "L2", "L3", "L4", "P1", "U4"]
    return ["U1", "U2", "U3", "U4", "J1", "J2", "J3"]


def render_terminal_report(corpus: CorpusReport, console: Console | None = None) -> None:
    con = console or Console()

    if corpus.pairwise_comparison is not None and len(corpus.documents) == 2:
        _render_pairwise_terminal(corpus, con)
        return

    if corpus.model_summaries:
        _render_model_summaries_terminal(corpus.model_summaries, corpus.dataset_name, con)

    if len(corpus.documents) >= 2 and corpus.homogenization is not None and not corpus.model_summaries:
        u4 = corpus.homogenization
        color, badge = GRADE_STYLE[u4.grade]
        con.print(
            Panel(
                f"[bold]評価文書数:[/bold] {len(corpus.documents)}件  |  "
                f"[bold]複数出力の多様性 (補助診断 U4):[/bold] [{color}]{u4.score:.2f} / 2.00 ({badge})[/{color}]\n"
                f"{u4.summary}\n"
                f"[dim]冒頭類似度={u4.metrics.get('opener_similarity_mean', 0):.2f} / "
                f"構文型重複={u4.metrics.get('syntactic_pos_overlap', 0):.2f} / "
                f"2-gram多様性={u4.metrics.get('distinct_bigram_ratio', 0):.2f} / "
                f"内容類似度={u4.metrics.get('content_tfidf_cosine', 0):.2f}[/dim]",
                title="[bold cyan]複数出力コレクション 補助診断サマリー[/bold cyan]",
                border_style=color,
            )
        )

    if len(corpus.documents) >= 2:
        overview = Table(title="文書別 読みやすさスコア一覧 (0.0〜2.0: 高いほど読みやすい)", box=box.SIMPLE_HEAVY)
        overview.add_column("文書ID", style="bold")
        overview.add_column("ジャンル", justify="center")
        overview.add_column("文字数", justify="right")
        overview.add_column("前提", justify="center")
        all_cids: list[str] = []
        for d in corpus.documents:
            for k in d.criteria:
                if k not in all_cids:
                    all_cids.append(k)
        for cid in all_cids:
            overview.add_column(cid, justify="right")

        for d in corpus.documents[:30]:
            gate_txt = "[green]PASS[/green]" if d.quality_gate.passed else "[red]FAIL[/red]"
            row = [d.doc_id, d.genre, str(d.char_count), gate_txt]
            for cid in all_cids:
                if cid in d.criteria:
                    cs = d.criteria[cid]
                    c_col, _ = GRADE_STYLE[cs.grade]
                    row.append(f"[{c_col}]{cs.score:.2f}[/{c_col}]")
                else:
                    row.append("-")
            overview.add_row(*row)
        con.print(overview)

    for doc in corpus.documents[:5]:
        _render_single_doc_terminal(doc, con)
    if len(corpus.documents) > 5:
        con.print(
            f"[dim]※ 全{len(corpus.documents)}件中、先頭5件の個別詳細を表示しました。"
            "全件の詳細は --format json または --format markdown で保存できます。[/dim]"
        )


def _render_model_summaries_terminal(
    model_summaries: dict[str, dict],
    dataset_name: str,
    con: Console,
) -> None:
    all_cids: list[str] = []
    for summary in model_summaries.values():
        for k in summary.get("criterion_means", {}):
            if k not in all_cids:
                all_cids.append(k)

    ds_title = f" [{dataset_name}]" if dataset_name else ""
    tbl = Table(
        title=f"モデル別『読みやすさ』比較プロファイル{ds_title} (0.0〜2.0: 高いほど読みやすい)",
        box=box.ROUNDED,
    )
    tbl.add_column("モデル", style="bold cyan")
    tbl.add_column("件数", justify="right")
    tbl.add_column("前提合格", justify="right")
    for cid in all_cids:
        tbl.add_column(cid, justify="right")
    tbl.add_column("U4(多様性)", justify="right")
    tbl.add_column("平均字数", justify="right")
    tbl.add_column("平均ms", justify="right")

    for m_label, info in model_summaries.items():
        pass_rate = info.get("quality_gate_pass_rate", 1.0) * 100.0
        pr_col = "green" if pass_rate >= 99.9 else ("yellow" if pass_rate >= 80.0 else "red")
        row = [
            m_label,
            str(info.get("document_count", 0)),
            f"[{pr_col}]{pass_rate:.0f}%[/{pr_col}]",
        ]
        means = info.get("criterion_means", {})
        for cid in all_cids:
            if cid in means:
                val = float(means[cid])
                col, _ = GRADE_STYLE[score_to_grade(val)]
                row.append(f"[{col}]{val:.2f}[/{col}]")
            else:
                row.append("-")

        u4_val = info.get("u4_homogenization_score")
        if u4_val is not None:
            u4_col, _ = GRADE_STYLE[score_to_grade(float(u4_val))]
            row.append(f"[{u4_col}]{float(u4_val):.2f}[/{u4_col}]")
        else:
            row.append("[dim]-[/dim]")

        row.append(f"{info.get('mean_chars', 0):.0f}")
        row.append(str(info.get("mean_latency_ms", 0)))
        tbl.add_row(*row)

    con.print(tbl)


def _render_single_doc_terminal(doc: DocumentReport, con: Console) -> None:
    gate_str = (
        "[bold green]合格 (問題なし)[/bold green]"
        if doc.quality_gate.passed
        else f"[bold red]不合格: {'; '.join(doc.quality_gate.issues)}[/bold red]"
    )
    diag = doc.diagnostic_signals or {}
    diag_line = (
        f"[dim]補助診断 (非減点): 文長平均={diag.get('sentence_length_mean', 0):.1f} / "
        f"文長CV={diag.get('sentence_length_cv', 0):.2f} / "
        f"語彙MATTR={diag.get('lexical_mattr', 0):.2f}"
        + (
            f" / yomiyasu候補={diag.get('yomiyasu_total_candidates', 0)}件 (v{diag.get('yomiyasu_version', '')})"
            if "yomiyasu_version" in diag
            else ""
        )
        + "[/dim]"
    )
    con.print(
        Panel(
            f"[bold]ID:[/bold] {doc.doc_id}  |  [bold]言語:[/bold] {doc.language}  |  "
            f"[bold]ジャンル:[/bold] {doc.genre}  |  [bold]文字数:[/bold] {doc.char_count} "
            f"(散文 {doc.prose_char_count}字 / {doc.sentence_count}文)\n"
            f"[bold]前提ゲート (事実・指示条件):[/bold] {gate_str}\n"
            f"{diag_line}",
            title=f"[bold]読みやすさ評価レポート: {doc.doc_id}[/bold]",
            border_style="blue",
        )
    )

    tbl = Table(box=box.ROUNDED, show_lines=False)
    tbl.add_column("区分", style="dim", width=10)
    tbl.add_column("ID", style="bold", width=4)
    tbl.add_column("評価軸", width=30)
    tbl.add_column("スコア", justify="right", width=11)
    tbl.add_column("判定", width=16)
    tbl.add_column("主な計測値・コメント")

    for cid, cs in doc.criteria.items():
        color, badge = GRADE_STYLE[cs.grade]
        metric_preview = _format_key_metrics(cs)
        tbl.add_row(
            scope_label(cs.scope),
            cid,
            cs.name,
            f"[{color}]{cs.score:.2f} / 2.00[/{color}]",
            f"[{color}]{badge}[/{color}]",
            f"{cs.summary}\n[dim]{metric_preview}[/dim]",
        )
    con.print(tbl)

    if doc.findings:
        ftbl = Table(title=f"検出された読みづらさ候補 ({len(doc.findings)}件)", box=box.SIMPLE)
        ftbl.add_column("行", justify="right", style="dim", width=4)
        ftbl.add_column("軸", style="bold", width=5)
        ftbl.add_column("種類", width=28)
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
            title="[bold magenta]2文書 読みやすさ比較レポート (A vs B)[/bold magenta]",
            border_style="magenta",
        )
    )

    mp = pw.get("meaning_preservation")
    if mp:
        mp_col = "green" if mp.get("passed") else "red"
        mp_badge = "合格 (重大リスクなし)" if mp.get("passed") else "要確認 (意味改変リスク検出)"
        local_d = mp.get("local_diff") or {}
        lines = [
            f"[bold]意味保持ゲート ({mp.get('source', 'local')}):[/bold] [{mp_col}]{mp_badge}[/{mp_col}]",
            str(mp.get("summary", "")),
        ]
        for r in (local_d.get("risks") or [])[:5]:
            tag = "[red][高][/red]" if r.get("high_risk") else "[yellow][確認][/yellow]"
            lines.append(f"  {tag} {r.get('message', '')}")
        con.print(
            Panel(
                "\n".join(lines),
                title="推敲前後 意味保持ゲート (yomiyasu_diff + LLM)",
                border_style=mp_col,
            )
        )

    tbl = Table(title="軸別スコア比較 (0.0〜2.0: 高いほど読みやすい)", box=box.ROUNDED)
    tbl.add_column("ID", style="bold")
    tbl.add_column("評価軸")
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
                better = "[bold green]B が読みやすい[/bold green]"
            else:
                better = "[bold cyan]A が読みやすい[/bold cyan]"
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


def render_leaderboard_terminal(
    entries: list[LeaderboardEntry],
    *,
    sort_by: str = "mean",
    console: Console | None = None,
) -> None:
    con = console or Console()
    if not entries:
        con.print("[yellow]リーダーボードの記録がまだありません（`aislop-eval run` で自動記録されます）。[/yellow]")
        return

    cols = _leaderboard_columns(entries)
    tbl = Table(
        title=f"🏆 aislop-eval 読みやすさリーダーボード (並び順: {sort_by} / 0.0〜2.0 高いほど読みやすい)",
        box=box.ROUNDED,
    )
    tbl.add_column("#", justify="right", style="dim")
    tbl.add_column("モデル", style="bold cyan")
    tbl.add_column("データセット", justify="center")
    tbl.add_column("件数", justify="right")
    tbl.add_column("前提合格", justify="right")
    for cid in cols:
        tbl.add_column(cid, justify="right")
    tbl.add_column("参考平均", justify="right", style="bold")
    tbl.add_column("記録日時", style="dim")

    for rank, e in enumerate(entries, start=1):
        pr = e.quality_gate_pass_rate * 100.0
        pr_col = "green" if pr >= 99.9 else ("yellow" if pr >= 80.0 else "red")
        row = [
            str(rank),
            e.model_label,
            e.dataset or "custom",
            str(e.document_count),
            f"[{pr_col}]{pr:.0f}%[/{pr_col}]",
        ]
        for cid in cols:
            val = e.u4_homogenization_score if cid == "U4" else e.criterion_means.get(cid)
            if val is not None:
                c_col, _ = GRADE_STYLE[score_to_grade(float(val))]
                row.append(f"[{c_col}]{float(val):.2f}[/{c_col}]")
            else:
                row.append("[dim]-[/dim]")
        row.append(f"{e.reference_mean:.2f}")
        row.append(e.recorded_at[:16].replace("T", " "))
        tbl.add_row(*row)

    con.print(tbl)
    con.print(
        "[dim]※ 参考平均はコア読みやすさ軸の平均です（U4多様性は独立の補助診断）。"
        "用途に応じて L1〜L4・P1 の個別列を確認してください。[/dim]"
    )


def render_datasets_terminal(
    suites_meta: dict[str, dict],
    tasks: list[EvalTask] | None = None,
    selected_name: str = "",
    console: Console | None = None,
) -> None:
    con = console or Console()
    if tasks is None:
        tbl = Table(title="組み込み評価データセット一覧", box=box.ROUNDED)
        tbl.add_column("データセット名", style="bold cyan")
        tbl.add_column("言語", justify="center")
        tbl.add_column("課題数", justify="right")
        tbl.add_column("対象ジャンルと設計意図")
        for name, info in suites_meta.items():
            tbl.add_row(name, info["language"], str(info["count"]), info["description"])
        con.print(tbl)
        return

    tbl = Table(title=f"データセット詳細: {selected_name} ({len(tasks)}課題)", box=box.ROUNDED)
    tbl.add_column("ID", style="bold")
    tbl.add_column("ジャンル", justify="center")
    tbl.add_column("対照ペア", justify="center", style="magenta")
    tbl.add_column("想定相手・場面", width=22)
    tbl.add_column("プロンプト（抜粋）")
    tbl.add_column("必須語条件", width=16)
    for t in tasks:
        short_p = t.prompt if len(t.prompt) <= 56 else t.prompt[:55] + "…"
        tbl.add_row(
            t.task_id,
            t.genre,
            t.pair_group or "-",
            t.audience,
            short_p,
            ", ".join(t.must_include) or "-",
        )
    con.print(tbl)


def _format_key_metrics(cs: CriterionScore) -> str:
    parts = [f"{k}={v}" for k, v in cs.metrics.items() if k not in ("local_score",)]
    if cs.source == "hybrid":
        parts.insert(0, "方式=ローカル+LLM統合")
    return " / ".join(parts[:4])
