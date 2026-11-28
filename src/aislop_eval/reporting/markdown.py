"""Markdown and JSON formatters for native readability reports and leaderboards."""

from __future__ import annotations

import json

from aislop_eval.core.models import CorpusReport, LeaderboardEntry
from aislop_eval.reporting.terminal import _leaderboard_columns, scope_label

_GRADE_MD = {
    "good": "◎ 読みやすい",
    "warn": "△ やや読みづらい",
    "bad": "× 読みづらい",
}


def render_markdown_report(corpus: CorpusReport) -> str:
    lines: list[str] = ["# ネイティブ読みやすさ評価レポート", ""]

    if corpus.model_summaries:
        all_cids: list[str] = []
        for s in corpus.model_summaries.values():
            for k in s.get("criterion_means", {}):
                if k not in all_cids:
                    all_cids.append(k)
        ds_label = f"（データセット: `{corpus.dataset_name}`）" if corpus.dataset_name else ""
        lines.append(f"## モデル別 比較プロファイル{ds_label}（0.0〜2.0：高いほど読みやすい）")
        lines.append("")
        header = "| モデル | 件数 | 前提合格率 | " + " | ".join(all_cids) + " | U4 (多様性) | 平均文字数 |"
        sep = "|---|---:|---:|" + "---:|" * len(all_cids) + "---:|---:|"
        lines.extend([header, sep])
        for m_label, info in corpus.model_summaries.items():
            means = info.get("criterion_means", {})
            c_cells = [f"{means[k]:.2f}" if k in means else "-" for k in all_cids]
            u4_v = info.get("u4_homogenization_score")
            u4_str = f"{float(u4_v):.2f}" if u4_v is not None else "-"
            pr = info.get("quality_gate_pass_rate", 1.0) * 100.0
            lines.append(
                f"| `{m_label}` | {info.get('document_count', 0)} | {pr:.0f}% | "
                + " | ".join(c_cells)
                + f" | {u4_str} | {info.get('mean_chars', 0):.0f} |"
            )
        lines.append("")

    if corpus.pairwise_comparison is not None and len(corpus.documents) == 2:
        doc_a, doc_b = corpus.documents[0], corpus.documents[1]
        lines.append(f"## ペア比較：`{doc_a.doc_id}` vs `{doc_b.doc_id}`")
        lines.append("")
        mp = (corpus.pairwise_comparison or {}).get("meaning_preservation")
        if mp:
            status_txt = "合格（重大リスクなし）" if mp.get("passed") else "要確認（意味改変リスク検出）"
            lines.append(f"- **意味保持ゲート ({mp.get('source', 'local')})**: {status_txt} — {mp.get('summary', '')}")
            for r in ((mp.get("local_diff") or {}).get("risks") or [])[:8]:
                sev_lbl = "高リスク" if r.get("high_risk") else "要確認"
                lines.append(f"  - [{sev_lbl}] {r.get('message', '')}")
            lines.append("")

        lines.append("| ID | 評価軸 | A スコア | B スコア | 差分 (B - A) | 優位 |")
        lines.append("|---|---|---:|---:|---:|---|")
        all_keys = list(doc_a.criteria.keys())
        for k in doc_b.criteria:
            if k not in all_keys:
                all_keys.append(k)
        for cid in all_keys:
            ca = doc_a.criteria.get(cid)
            cb = doc_b.criteria.get(cid)
            cname = (ca or cb).name if (ca or cb) else cid
            sa = ca.score if ca else None
            sb = cb.score if cb else None
            if sa is not None and sb is not None:
                diff = sb - sa
                win = "同等" if abs(diff) < 0.10 else ("**B**" if diff > 0 else "**A**")
                lines.append(f"| {cid} | {cname} | {sa:.2f} | {sb:.2f} | {diff:+.2f} | {win} |")
            else:
                lines.append(f"| {cid} | {cname} | {f'{sa:.2f}' if sa is not None else '-'} | {f'{sb:.2f}' if sb is not None else '-'} | - | - |")
        lines.append("")
        lp = (corpus.pairwise_comparison or {}).get("llm_pairwise")
        if lp:
            lines.append(f"- **LLM順序入替ペア判定**: `{lp.get('winner')}` （位置バイアス検知: `{lp.get('position_bias_detected')}`）")
            lines.append(f"  - (A, B)順の理由: {lp.get('reason_ab')}")
            lines.append(f"  - (B, A)順の理由: {lp.get('reason_ba')}")
            lines.append("")

    if len(corpus.documents) >= 2 and corpus.homogenization is not None and not corpus.model_summaries:
        u4 = corpus.homogenization
        lines.extend(
            [
                "## 複数出力の多様性・均質化（補助診断 U4）",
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
        diag = doc.diagnostic_signals or {}
        diag_summary = (
            f"文長平均 `{diag.get('sentence_length_mean', 0):.1f}` / "
            f"文長CV `{diag.get('sentence_length_cv', 0):.2f}` / "
            f"語彙MATTR `{diag.get('lexical_mattr', 0):.2f}`"
        )
        if "yomiyasu_version" in diag:
            diag_summary += f" / yomiyasu候補 `{diag.get('yomiyasu_total_candidates', 0)}件 (v{diag.get('yomiyasu_version', '')})`"
        lines.extend(
            [
                f"## 文書レポート：`{doc.doc_id}`",
                "",
                f"- **言語**: `{doc.language}` / **想定ジャンル**: `{doc.genre}` / **文字数**: {doc.char_count}字（散文 {doc.prose_char_count}字・{doc.sentence_count}文）",
                f"- **前提ゲート**: {gate}",
                f"- **補助診断（非減点）**: {diag_summary}",
                "",
                "| 区分 | ID | 評価軸 | スコア (0〜2) | 判定 | サマリー |",
                "|---|---|---|---:|---|---|",
            ]
        )
        for cid, cs in doc.criteria.items():
            lines.append(
                f"| {scope_label(cs.scope)} | **{cid}** | {cs.name} | **{cs.score:.2f}** | {_GRADE_MD[cs.grade]} | {cs.summary} |"
            )
        lines.append("")

        if doc.findings:
            lines.append("### 検出された読みづらさ候補")
            lines.append("")
            lines.append("| 行 | 軸 | 種類 | 該当箇所 | 指摘と改善ヒント |")
            lines.append("|---:|---|---|---|---|")
            for f in doc.findings[:20]:
                esc_ex = f.excerpt.replace("|", "\\|").replace("\n", " ")
                hint = f"{f.message}" + (f" （改善案: {f.suggestion}）" if f.suggestion else "")
                lines.append(f"| {f.line} | {f.criterion_id} | {f.label} | `{esc_ex}` | {hint} |")
            lines.append("")

    return "\n".join(lines)


def render_leaderboard_markdown(entries: list[LeaderboardEntry]) -> str:
    cols = _leaderboard_columns(entries)
    lines = [
        "# 🏆 aislop-eval モデル別 読みやすさリーダーボード",
        "",
        "> 各基準は **0.00〜2.00点**（高いほどネイティブにとって読みやすい）。参考平均はコア読みやすさ軸の平均で、U4（出力多様性）は独立した補助診断です。",
        "",
        "| # | モデル | データセット | 件数 | 前提合格 | " + " | ".join(cols) + " | 参考平均 | 平均字数 | 記録日時 |",
        "|---:|---|---|---:|---:|" + "---:|" * len(cols) + "---:|---:|---|",
    ]
    for rank, e in enumerate(entries, start=1):
        cells: list[str] = []
        for cid in cols:
            v = e.u4_homogenization_score if cid == "U4" else e.criterion_means.get(cid)
            cells.append(f"{float(v):.2f}" if v is not None else "-")
        lines.append(
            f"| {rank} | `{e.model_label}` | `{e.dataset or 'custom'}` | {e.document_count} | "
            f"{e.quality_gate_pass_rate * 100:.0f}% | " + " | ".join(cells) +
            f" | **{e.reference_mean:.2f}** | {e.mean_chars:.0f} | {e.recorded_at[:16].replace('T', ' ')} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_json_report(corpus: CorpusReport, include_pos_templates: bool = False) -> str:
    payload = corpus.to_dict()
    if not include_pos_templates:
        for d in payload.get("documents", []):
            rm = d.get("raw_metrics", {})
            if "pos_templates" in rm:
                rm["pos_template_count"] = len(rm.pop("pos_templates"))
    return json.dumps(payload, ensure_ascii=False, indent=2)
