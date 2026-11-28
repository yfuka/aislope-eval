"""NiceGUI web dashboard for checking, comparing, benchmarking, and viewing leaderboards."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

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
from aislop_eval.benchmark.runner import run_generation_benchmark
from aislop_eval.core.diversity import evaluate_homogenization
from aislop_eval.core.evaluator import evaluate_document
from aislop_eval.core.models import CorpusReport, DocumentReport, EvalTask, Genre
from aislop_eval.llm.judge import (
    JudgeConfig,
    apply_llm_judge_to_document,
    judge_pairwise_position_swapped,
)
from aislop_eval.llm.providers import ModelEndpointConfig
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
    "good": ("green", "◎ 自然"),
    "warn": ("orange", "△ ややAI風"),
    "bad": ("red", "× 強いAI臭"),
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
    "gemini": "Gemini API (GEMINI_API_KEY)",
    "openai": "OpenAI / 互換API (OPENAI_API_KEY)",
    "anthropic": "Anthropic API (ANTHROPIC_API_KEY)",
    "ollama": "Ollama ローカル (APIキー不要)",
}


def _evaluate_multi_text(
    raw_input: str,
    genre: Genre,
    audience: str,
    judge_prov: str,
    judge_model: str,
) -> CorpusReport:
    chunks = [c.strip() for c in raw_input.split("\n---\n") if c.strip()]
    if not chunks:
        chunks = [raw_input.strip()]
    j_cfg = (
        JudgeConfig(provider=judge_prov, model=judge_model.strip() or None)  # type: ignore[arg-type]
        if judge_prov != "none"
        else None
    )
    docs: list[DocumentReport] = []
    for i, ch in enumerate(chunks, start=1):
        rep = evaluate_document(
            ch,
            doc_id=f"Sample_{i:02d}",
            genre=genre,
            audience=audience,
        )
        if j_cfg is not None:
            rep = apply_llm_judge_to_document(ch, rep, j_cfg)
        docs.append(rep)

    homog = None
    c_metrics: dict[str, Any] = {}
    if len(docs) >= 2:
        homog, c_metrics = evaluate_homogenization(docs, chunks)
    return CorpusReport(documents=docs, homogenization=homog, corpus_metrics=c_metrics)


def _render_corpus_cards(container: ui.element, corpus: CorpusReport) -> None:
    container.clear()
    with container:
        if len(corpus.documents) >= 2 and corpus.homogenization is not None:
            u4 = corpus.homogenization
            col, label = _GRADE_BADGE[u4.grade]
            with ui.card().classes("w-full border-l-4 border-indigo-500 bg-slate-50"):
                with ui.row().classes("items-center justify-between w-full"):
                    ui.label(f"共通④ 複数出力の金太郎飴感 (U4) — {len(corpus.documents)}件比較").classes("text-lg font-bold")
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

                with ui.grid(columns=2).classes("w-full gap-3 mt-2"):
                    for cid, cs in doc.criteria.items():
                        col, badge_txt = _GRADE_BADGE[cs.grade]
                        scope_tag = "言語共通" if cs.scope == "universal" else "日本語特有"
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
                    ui.label(f"🔍 検出された問題箇所 ({len(doc.findings)}件)").classes("font-semibold text-sm")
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
        ui.page_title("aislop-eval | AIっぽさ評価ダッシュボード")

        with ui.header().classes("bg-slate-900 text-white items-center justify-between px-6 py-3"):
            with ui.row().classes("items-center gap-3"):
                ui.label("aislop-eval").classes("text-xl font-bold tracking-wide")
                ui.badge("言語共通4基準 ＋ 日本語特有3基準", color="indigo")
            ui.label("先行研究に基づく『AIっぽさ』生成・評価オールインワン基盤").classes("text-xs text-slate-300")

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
                    c_judge = ui.select(_JUDGE_OPTIONS, value="none", label="オプションLLM採点").classes("w-64")
                    c_jmodel = ui.input(label="採点モデル名（空欄で既定）", placeholder="例: gemini-2.5-flash").classes("w-48")

                last_check_corpus: dict[str, CorpusReport | None] = {"val": None}
                check_results_box = ui.column().classes("w-full gap-4 mt-3")

                async def on_run_check() -> None:
                    if not check_input.value.strip():
                        ui.notify("テキストを入力してください", type="warning")
                        return
                    try:
                        corpus = await asyncio.to_thread(
                            _evaluate_multi_text,
                            check_input.value,
                            c_genre.value,
                            c_aud.value,
                            c_judge.value,
                            c_jmodel.value,
                        )
                        last_check_corpus["val"] = corpus
                        _render_corpus_cards(check_results_box, corpus)
                        ui.notify("評価が完了しました", type="positive")
                    except Exception as exc:
                        ui.notify(f"エラー: {exc}", type="negative")

                def on_download_md() -> None:
                    if not last_check_corpus["val"]:
                        ui.notify("先に『評価を実行』してください", type="warning")
                        return
                    md = render_markdown_report(last_check_corpus["val"])
                    ui.download(md.encode("utf-8"), "aislop_eval_report.md")

                with ui.row().classes("gap-3 my-2"):
                    ui.button("評価を実行", on_click=on_run_check, color="primary")
                    ui.button("MarkdownレポートをDL", on_click=on_download_md).props("outline")

            # ==============================================================
            # Tab 2: Pairwise A/B Compare
            # ==============================================================
            with ui.tab_panel(tab_compare):
                ui.label("2つの文章（モデルA vs B、または推敲前 vs 推敲後）を7基準で横並び比較します。").classes(
                    "text-sm text-gray-600 mb-2"
                )
                with ui.grid(columns=2).classes("w-full gap-4"):
                    cmp_a = ui.textarea(label="テキスト A（例：推敲前 / モデルA）", value=_SAMPLE_SLOP_JA).props("rows=8 outlined")
                    cmp_b = ui.textarea(label="テキスト B（例：推敲後 / モデルB）", value=_SAMPLE_NATURAL_JA).props("rows=8 outlined")

                with ui.row().classes("w-full gap-4 items-end my-2"):
                    cmp_genre = ui.select(_GENRE_OPTIONS, value="essay", label="想定ジャンル").classes("w-56")
                    cmp_aud = ui.input(label="想定読者・場面", placeholder="例: 取引先担当者").classes("w-64")
                    cmp_judge = ui.select(_JUDGE_OPTIONS, value="none", label="順序入替LLMペア判定").classes("w-64")

                cmp_box = ui.column().classes("w-full gap-3 mt-3")

                async def on_run_compare() -> None:
                    try:
                        def _do_cmp() -> tuple[DocumentReport, DocumentReport, dict[str, Any] | None]:
                            ra = evaluate_document(cmp_a.value, doc_id="Text_A", genre=cmp_genre.value, audience=cmp_aud.value)
                            rb = evaluate_document(cmp_b.value, doc_id="Text_B", genre=cmp_genre.value, audience=cmp_aud.value)
                            pw = None
                            if cmp_judge.value != "none":
                                jcfg = JudgeConfig(provider=cmp_judge.value)  # type: ignore[arg-type]
                                ra = apply_llm_judge_to_document(cmp_a.value, ra, jcfg)
                                rb = apply_llm_judge_to_document(cmp_b.value, rb, jcfg)
                                pw = judge_pairwise_position_swapped(
                                    cmp_a.value, cmp_b.value, jcfg, genre=cmp_genre.value, audience=cmp_aud.value
                                )
                            return ra, rb, pw

                        ra, rb, pw = await asyncio.to_thread(_do_cmp)
                        cmp_box.clear()
                        with cmp_box:
                            rows = []
                            for cid, ca in ra.criteria.items():
                                sb = rb.criteria[cid].score if cid in rb.criteria else 0.0
                                diff = round(sb - ca.score, 2)
                                win = "同等" if abs(diff) < 0.10 else ("B が自然" if diff > 0 else "A が自然")
                                rows.append(
                                    {
                                        "id": cid,
                                        "name": ca.name,
                                        "score_a": f"{ca.score:.2f}",
                                        "score_b": f"{sb:.2f}",
                                        "diff": f"{diff:+.2f}",
                                        "winner": win,
                                    }
                                )
                            ui.table(
                                columns=[
                                    {"name": "id", "label": "ID", "field": "id", "align": "left"},
                                    {"name": "name", "label": "評価基準", "field": "name", "align": "left"},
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
                    except Exception as exc:
                        ui.notify(f"比較エラー: {exc}", type="negative")

                with ui.row().classes("gap-3 my-2"):
                    ui.button("A vs B を比較する", on_click=on_run_compare, color="primary")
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

            # ==============================================================
            # Tab 3: Generate & Benchmark Models via API
            # ==============================================================
            with ui.tab_panel(tab_run):
                ui.label(
                    "モデルAPIを呼び出して課題文を生成し、全基準の評価とリーダーボード記録を一括実行します。"
                ).classes("text-sm text-gray-600 mb-2")

                with ui.row().classes("w-full gap-4 items-end"):
                    r_targets = ui.input(
                        label="生成対象モデル（カンマ区切りで複数指定可）",
                        value="gemini:gemini-2.5-flash",
                        placeholder="例: gemini:gemini-2.5-flash, ollama:qwen2.5:7b",
                    ).classes("w-96")
                    ds_choices = {k: f"{k} ({v['count']}問)" for k, v in DATASET_CATALOG.items()}
                    ds_choices["custom_prompt"] = "単発カスタムプロンプト"
                    r_dataset = ui.select(ds_choices, value="ja-quick-6", label="評価データセット").classes("w-60")
                    r_trials = ui.number(label="反復回数 (trials)", value=1, min=1, max=5, precision=0).classes("w-36")
                    r_temp = ui.number(label="Temperature", value=0.7, min=0.0, max=1.5, step=0.1).classes("w-32")

                r_custom_prompt = ui.textarea(
                    label="単発カスタムプロンプト（上で『単発カスタムプロンプト』を選んだ場合に使用）",
                    placeholder="例: 取引先に資料送付が明日午前になるお詫びメールを書いてください",
                ).classes("w-full mt-2").props("rows=2 outlined")

                with ui.row().classes("w-full gap-4 items-center my-2"):
                    r_baseurl = ui.input(label="カスタムBase URL（任意：Ollama / vLLM等）", placeholder="http://localhost:11434").classes("w-72")
                    r_judge = ui.select(_JUDGE_OPTIONS, value="none", label="LLM採点の併用").classes("w-64")
                    r_record_lb = ui.checkbox("結果をリーダーボードに保存する", value=True)

                r_status = ui.label("").classes("text-sm text-indigo-700 font-medium")
                r_out_box = ui.column().classes("w-full gap-4 mt-2")

                async def on_run_bench() -> None:
                    specs = [s.strip() for s in r_targets.value.split(",") if s.strip()]
                    if not specs:
                        ui.notify("対象モデルを指定してください", type="warning")
                        return
                    r_status.text = "モデルAPI呼び出し・評価を実行中..."
                    try:
                        cfgs = [
                            ModelEndpointConfig.from_target_spec(
                                sp,
                                base_url=r_baseurl.value.strip() or None,
                                temperature=float(r_temp.value or 0.7),
                            )
                            for sp in specs
                        ]
                        if r_dataset.value == "custom_prompt":
                            if not r_custom_prompt.value.strip():
                                ui.notify("カスタムプロンプトを入力してください", type="warning")
                                r_status.text = ""
                                return
                            ds_name = "custom"
                            tasks = [EvalTask(task_id="custom_01", prompt=r_custom_prompt.value.strip())]
                        else:
                            ds_name, tasks = get_dataset_tasks(r_dataset.value)

                        j_cfg = (
                            JudgeConfig(provider=r_judge.value)  # type: ignore[arg-type]
                            if r_judge.value != "none"
                            else None
                        )
                        corpus = await asyncio.to_thread(
                            run_generation_benchmark,
                            cfgs,
                            tasks,
                            dataset_name=ds_name,
                            trials=int(r_trials.value or 1),
                            judge_config=j_cfg,
                            save_outputs_path=Path("results/latest_outputs.jsonl"),
                            record_leaderboard=bool(r_record_lb.value),
                            leaderboard_path=leaderboard_path,
                        )
                        r_status.text = f"完了: {len(corpus.documents)}件を生成・評価しました（results/latest_outputs.jsonl に保存済み）"
                        r_out_box.clear()
                        with r_out_box:
                            ui.markdown(render_markdown_report(corpus))
                        refresh_leaderboard_view()
                        ui.notify("ベンチマーク評価が完了しました", type="positive")
                    except Exception as exc:
                        r_status.text = f"エラー: {exc}"
                        ui.notify(f"実行エラー: {exc}", type="negative")

                ui.button("API生成＆ベンチマークを実行", on_click=on_run_bench, color="primary").classes("my-2")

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
                    with ui.grid(columns=4).classes("w-full gap-4 p-2"):
                        for cid, cname in [
                            ("U1", "U1 定番句・装飾"),
                            ("U2", "U2 リズム単調さ"),
                            ("U3", "U3 愛想・中身の濃さ"),
                            ("U4", "U4 金太郎飴回避"),
                            ("J1", "J1 直訳調のなさ"),
                            ("J2", "J2 名詞連打・文末"),
                            ("J3", "J3 敬語・距離感"),
                        ]:
                            with ui.column().classes("gap-0"):
                                ui.label(cname).classes("text-xs font-medium")
                                sliders[cid] = ui.slider(
                                    min=0.0,
                                    max=3.0,
                                    step=0.5,
                                    value=1.0,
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
                            row: dict[str, Any] = {
                                "rank": idx,
                                "model": e.model_label,
                                "dataset": e.dataset,
                                "count": e.document_count,
                                "gate": f"{e.quality_gate_pass_rate * 100:.0f}%",
                                "weighted": f"{e.weighted_score(weights):.2f}",
                                "chars": f"{e.mean_chars:.0f}",
                                "date": e.recorded_at[:16].replace("T", " "),
                            }
                            for cid in ("U1", "U2", "U3", "U4", "J1", "J2", "J3"):
                                val = e.u4_homogenization_score if cid == "U4" else e.criterion_means.get(cid)
                                row[cid] = f"{float(val):.2f}" if val is not None else "-"
                            rows.append(row)

                        cols = [
                            {"name": "rank", "label": "#", "field": "rank", "align": "right", "sortable": True},
                            {"name": "model", "label": "モデル", "field": "model", "align": "left", "sortable": True},
                            {"name": "dataset", "label": "データセット", "field": "dataset", "align": "center", "sortable": True},
                            {"name": "gate", "label": "前提合格", "field": "gate", "align": "right"},
                            {"name": "U1", "label": "U1", "field": "U1", "align": "right", "sortable": True},
                            {"name": "U2", "label": "U2", "field": "U2", "align": "right", "sortable": True},
                            {"name": "U3", "label": "U3", "field": "U3", "align": "right", "sortable": True},
                            {"name": "U4", "label": "U4", "field": "U4", "align": "right", "sortable": True},
                            {"name": "J1", "label": "J1", "field": "J1", "align": "right", "sortable": True},
                            {"name": "J2", "label": "J2", "field": "J2", "align": "right", "sortable": True},
                            {"name": "J3", "label": "J3", "field": "J3", "align": "right", "sortable": True},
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
