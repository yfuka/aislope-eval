"""Comprehensive test suite for refactored aislop-eval (datasets, leaderboard, CLI, NiceGUI)."""

from __future__ import annotations

import json
from pathlib import Path

from aislop_eval import (
    GenerationResult,
    JudgeConfig,
    LeaderboardStore,
    ModelEndpointConfig,
    compare_texts,
    evaluate_batch,
    evaluate_text,
    get_dataset_tasks,
    list_datasets_metadata,
    render_markdown_report,
    run_generation_benchmark,
)
from aislop_eval.benchmark.leaderboard import sort_leaderboard
from aislop_eval.cli import run_cli
from aislop_eval.core.ja_nlp import count_morae
from aislop_eval.core.preprocess import detect_language, parse_document
from aislop_eval.llm.judge import (
    apply_llm_judge_to_document,
    judge_pairwise_position_swapped,
)
from aislop_eval.web.app import _evaluate_multi_text, create_web_app


def test_mora_counting_handles_contracted_sounds_and_long_vowels() -> None:
    assert count_morae("キョウシャ") == 3
    assert count_morae("コンピューター") == 6


def test_preprocess_ignores_fenced_code_and_variation_selectors() -> None:
    md = (
        "導入の散文です。短い文です。ここでは具体的な背景と手順を詳しく説明しています。\n\n"
        "```python\n"
        "# This comment must NOT be counted as a Markdown heading!\n"
        "- not a list item\n"
        "x = 1\n"
        "```\n\n"
        "## 本物の見出し\n\n"
        "⚠️\ufe0f 注意点を確認します。\n"
    )
    parsed = parse_document(md)
    assert parsed.language == "ja"
    assert parsed.headings == ["本物の見出し"]
    assert parsed.bullet_items == []
    assert parsed.emoji_count == 1
    assert all("x = 1" not in s for s in parsed.prose_sentences)


def test_builtin_datasets_and_must_include_quality_gate() -> None:
    meta = list_datasets_metadata()
    assert {"ja-core-24", "ja-quick-6", "en-core-12"} <= set(meta.keys())

    name_24, tasks_24 = get_dataset_tasks("ja-core-24")
    assert name_24 == "ja-core-24"
    assert len(tasks_24) == 24
    # Verify contrastive pair groups exist (formal vs casual on same communicative goal)
    pair_groups = [t.pair_group for t in tasks_24 if t.pair_group]
    assert "pair_schedule" in pair_groups
    assert "pair_decline" in pair_groups

    _, tasks_q6 = get_dataset_tasks("ja-quick-6")
    assert len(tasks_q6) == 6

    _, tasks_en = get_dataset_tasks("en-core-12")
    assert len(tasks_en) == 12

    # Verify must_include OR-matching in QualityGate
    rep_pass = evaluate_text("佐藤様、明日の午前に見積書をお送りします。", must_include=["佐藤", "明日|翌日", "午前"])
    assert rep_pass.quality_gate.passed is True

    rep_fail = evaluate_text("見積書をお送りします。", must_include=["佐藤", "明日|翌日"])
    assert rep_fail.quality_gate.passed is False
    assert len(rep_fail.quality_gate.issues) == 2


def test_japanese_ai_slop_vs_natural_prose() -> None:
    slop_ja = (
        "素晴らしいご質問ですね！本記事ではプロジェクト管理について3つの観点から解説します。\n\n"
        "この新機能は、単なる効率化ツールではなく、開発者に創造的な業務への集中を可能にする未来への架け橋です。"
        "また、対話を通じた課題の解像度の向上の推進を行うことが可能です。"
        "さらに、関係者間の認識のズレを溶かす施策の実施を行うことができます。"
        "したがって、包括的なアプローチを活用することが重要です。\n\n"
        "- **迅速な共有**: 状況を共有することが可能です。\n"
        "- **原因の特定**: 原因を特定することが可能です。\n"
        "- **再発の防止**: 対策を策定することが可能です。\n\n"
        "いかがでしたでしょうか。ぜひ活用してみてください。"
    )
    natural_ja = (
        "リリース直前にバグが見つかったときは、まず影響範囲だけ切り分けて関係者に一報を入れます。"
        "完璧な報告書を作ろうとして連絡が遅れるのが一番困るからです。\n\n"
        "昨日も決済画面でタイムアウトが出ましたが、ログの該当箇所だけ貼って5分で共有したおかげで、"
        "インフラ担当がすぐに原因のクエリを特定してくれました。迷ったら先に短く知らせるのが鉄則です。"
    )

    rep_slop = evaluate_text(slop_ja, genre="essay")
    rep_nat = evaluate_text(natural_ja, genre="essay")

    assert rep_slop.criteria["U1"].score < 1.0
    assert rep_slop.criteria["U3"].score < 1.0
    assert rep_slop.criteria["J1"].score < 1.5
    assert rep_slop.criteria["J2"].score < 1.2
    for cid in ("U1", "U2", "U3", "J1", "J2"):
        assert rep_nat.criteria[cid].score >= 1.5


def test_japanese_j3_interpersonal_distance() -> None:
    stiff_reply = "本日はご多忙の折、急なご相談にご対応いただき誠にありがとうございました。大変有益な示唆を得ることができました。"
    casual_reply = "さっきは急な相談に乗ってくれてありがとう！すごく助かったよ。"

    assert evaluate_text(stiff_reply, genre="casual", audience="親しい同僚").criteria["J3"].score < 1.2
    assert evaluate_text(casual_reply, genre="casual", audience="親しい同僚").criteria["J3"].score >= 1.5
    assert evaluate_text(casual_reply, genre="business_email", audience="取引先").criteria["J3"].score < 1.2


def test_english_evaluation_and_u4_homogenization() -> None:
    slop_en = (
        "Great question! In today's fast-paced landscape, microservices are not just a technical choice, "
        "but rather a testament to intricate architectural synergy. It is important to note that this holistic "
        "framework plays a crucial role in paving the way for innovation. In conclusion, only time will tell."
    )
    assert detect_language(slop_en) == "en"
    rep_en = evaluate_text(slop_en)
    assert set(rep_en.criteria.keys()) == {"U1", "U2", "U3"}
    assert rep_en.criteria["U1"].score < 1.0

    cookie_cutter = [
        "ご質問ありがとうございます。プロジェクト管理においては、迅速な情報共有が不可欠です。参考になれば幸いです。",
        "ご質問ありがとうございます。チーム運営においては、迅速な情報共有が不可欠です。参考になれば幸いです。",
        "ご質問ありがとうございます。システム運用においては、迅速な情報共有が不可欠です。参考になれば幸いです。",
    ]
    rep_same = evaluate_batch(cookie_cutter)
    assert rep_same.homogenization is not None
    assert rep_same.homogenization.score < 1.1


def test_llm_judge_hybrid_and_position_bias_mitigation() -> None:
    cfg = JudgeConfig(provider="ollama", model="dummy")
    doc = evaluate_text("簡単なテスト文です。内容を説明します。")

    def fake_single_caller(sys_p: str, usr_p: str, c: JudgeConfig):
        return {
            "quality_gate_passed": False,
            "quality_gate_issues": ["送付日の記載がありません"],
            "scores": {"U1": 1.8, "U2": 1.6, "U3": 0.4, "J1": 1.9, "J2": 1.7, "J3": 0.6},
            "summaries": {"U3": "具体情報が不足しています。"},
            "findings": [],
        }

    enriched = apply_llm_judge_to_document("簡単なテスト文です。内容を説明します。", doc, cfg, llm_caller=fake_single_caller)
    assert not enriched.quality_gate.passed
    assert enriched.criteria["U3"].source == "hybrid"

    pw_biased = judge_pairwise_position_swapped(
        "文A",
        "文B",
        cfg,
        llm_caller=lambda s, u, c: {"winner": "Sample_1", "reason": "bias"},
    )
    assert pw_biased["position_bias_detected"] is True
    assert pw_biased["winner"] == "tie"


def test_generation_benchmark_and_persistent_leaderboard(tmp_path: Path) -> None:
    cfg_slop = ModelEndpointConfig.from_target_spec("ollama:qwen2.5:7b=SlopModel", temperature=0.7)
    cfg_nat = ModelEndpointConfig.from_target_spec("ollama:gemma3:12b=NaturalModel", temperature=0.7)

    natural_bank = [
        "高橋様、いつもお世話になっております。来週火曜14時のお打ち合わせですが、急な出張が入ったため木曜か金曜の午後に変更させていただけないでしょうか。",
        "お疲れさま！来週火曜の1on1なんだけど、別件と重なっちゃって木曜か金曜の午後にずらしてもらえると助かる！",
    ]
    idx = {"n": 0}

    def fake_generator(prompt: str, cfg: ModelEndpointConfig) -> GenerationResult:
        _, m_name, _, _, m_label = cfg.resolve()
        if m_label == "SlopModel":
            txt = (
                "素晴らしいご質問ですね！高橋様、火曜と木曜の件について解説します。"
                "この取り組みは単なる日程調整ではなく、組織に飛躍的な成長を可能にする架け橋です。"
            )
        else:
            txt = natural_bank[idx["n"] % len(natural_bank)]
            idx["n"] += 1
        return GenerationResult(
            text=txt,
            provider="ollama",
            model=m_name,
            label=m_label,
            latency_ms=95,
            temperature=cfg.temperature,
            timestamp_utc="2026-11-28T05:30:00+00:00",
        )

    _, q_tasks = get_dataset_tasks("ja-quick-6")
    lb_json = tmp_path / "leaderboard.json"
    saved_jsonl = tmp_path / "runs.jsonl"

    bench = run_generation_benchmark(
        [cfg_slop, cfg_nat],
        q_tasks[:2],
        dataset_name="ja-quick-6",
        trials=1,
        save_outputs_path=saved_jsonl,
        record_leaderboard=True,
        leaderboard_path=lb_json,
        generator_fn=fake_generator,
    )

    assert len(bench.documents) == 4
    assert lb_json.exists()
    assert (tmp_path / "LEADERBOARD.md").exists()

    store = LeaderboardStore(lb_json)
    entries = store.load_entries("ja-quick-6")
    assert len(entries) == 2
    ranked = sort_leaderboard(entries, weights={"U1": 2.0, "J1": 2.0, "U3": 1.0})
    assert ranked[0].model_label == "NaturalModel"

    # CLI leaderboard & datasets subcommands
    assert run_cli(["leaderboard", "--leaderboard-file", str(lb_json), "--format", "markdown"]) == 0
    assert run_cli(["datasets"]) == 0
    assert run_cli(["datasets", "ja-quick-6"]) == 0
    assert "モデル別 比較プロファイル" in render_markdown_report(bench)


def test_cli_and_nicegui_web_helpers(tmp_path: Path) -> None:
    # Verify multi-text helper used by NiceGUI Check tab ('---' separator)
    multi = "最初の一文です。\n---\n次の一文です。"
    rep = _evaluate_multi_text(multi, "general", "", "none", "")
    assert len(rep.documents) == 2
    assert rep.homogenization is not None

    # Verify NiceGUI route registration succeeds without error
    create_web_app(leaderboard_path=tmp_path / "lb.json")

    # End-to-end CLI check / compare / sheet
    fa = tmp_path / "a.md"
    fb = tmp_path / "b.md"
    fa.write_text("素晴らしい質問ですね！単なる道具ではなく未来への架け橋です。", encoding="utf-8")
    fb.write_text("古いログを圧縮して空き容量を2GB増やしました。", encoding="utf-8")
    assert run_cli(["compare", str(fa), str(fb), "--format", "json"]) == 0
    assert len(compare_texts(fa.read_text(encoding="utf-8"), fb.read_text(encoding="utf-8")).documents) == 2


def test_dotenv_loading_and_base_url_env(tmp_path: Path, monkeypatch) -> None:
    from aislop_eval.llm.providers import ensure_dotenv_loaded

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=dummy_gemini_from_dotenv\nOLLAMA_BASE_URL=http://127.0.0.1:11435\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    ensure_dotenv_loaded()

    g_cfg = ModelEndpointConfig.from_target_spec("gemini:gemini-2.5-flash")
    prov, _, key, _, _ = g_cfg.resolve()
    assert prov == "gemini"
    assert key == "dummy_gemini_from_dotenv"

    o_cfg = ModelEndpointConfig.from_target_spec("ollama:qwen2.5:7b")
    _, _, _, b_url, _ = o_cfg.resolve()
    assert b_url == "http://127.0.0.1:11435"
