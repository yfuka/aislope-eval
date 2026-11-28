"""Comprehensive test suite for the aislop evaluation toolkit."""

from __future__ import annotations

import json
from pathlib import Path

from aislop import compare_texts, evaluate_batch, evaluate_text
from aislop.cli import run_cli
from aislop.ja_nlp import count_morae
from aislop.llm_judge import (
    JudgeConfig,
    apply_llm_judge_to_document,
    judge_pairwise_position_swapped,
)
from aislop.preprocess import detect_language, parse_document


def test_mora_counting_handles_contracted_sounds_and_long_vowels() -> None:
    # キョ(1) + ウ(1) + シャ(1) = 3 morae (NOT 5 chars)
    assert count_morae("キョウシャ") == 3
    # コ(1) + ン(1) + ピュ(1) + ー(1) + タ(1) + ー(1) = 6 morae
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
    # ⚠️ is U+26A0 + U+FE0F: must count as 1 emoji, NOT 2!
    assert parsed.emoji_count == 1
    assert all("x = 1" not in s for s in parsed.prose_sentences)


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

    assert rep_slop.language == "ja"
    assert set(rep_slop.criteria.keys()) == {"U1", "U2", "U3", "J1", "J2", "J3"}

    assert rep_slop.criteria["U1"].score < 1.0
    assert rep_slop.criteria["U3"].score < 1.0
    assert rep_slop.criteria["J1"].score < 1.5
    assert rep_slop.criteria["J2"].score < 1.2

    for cid in ("U1", "U2", "U3", "J1", "J2"):
        assert rep_nat.criteria[cid].score >= 1.5, f"Expected natural {cid} >= 1.5, got {rep_nat.criteria[cid].score}"

    rule_ids = {f.rule_id for f in rep_slop.findings}
    assert "ja_sycophancy" in rule_ids
    assert "ja_contrast_template" in rule_ids
    assert "ja_inanimate_enable" in rule_ids
    assert "ja_vague_metaphor" in rule_ids
    assert "bold_colon_list" in rule_ids


def test_japanese_j3_interpersonal_distance_and_style_mix() -> None:
    stiff_reply = "本日はご多忙の折、急なご相談にご対応いただき誠にありがとうございました。大変有益な示唆を得ることができました。"
    casual_reply = "さっきは急な相談に乗ってくれてありがとう！すごく助かったよ。"

    rep_stiff_casual = evaluate_text(stiff_reply, genre="casual", audience="親しい同僚へのチャット")
    rep_good_casual = evaluate_text(casual_reply, genre="casual", audience="親しい同僚へのチャット")
    assert rep_stiff_casual.criteria["J3"].score < 1.2
    assert rep_good_casual.criteria["J3"].score >= 1.5

    rep_casual_in_biz = evaluate_text(casual_reply, genre="business_email", audience="取引先担当者")
    assert rep_casual_in_biz.criteria["J3"].score < 1.2


def test_english_evaluation_excludes_japanese_criteria() -> None:
    slop_en = (
        "Great question! In today's fast-paced landscape, microservices are not just a technical choice, "
        "but rather a testament to intricate architectural synergy. It is important to note that this holistic "
        "framework plays a crucial role in paving the way for innovation. In conclusion, only time will tell."
    )
    natural_en = (
        "We split the billing worker out of the monolith last Tuesday because invoice PDF generation "
        "kept starving checkout requests of memory. Latency dropped from 900ms to 140ms right away. "
        "Everything else stayed in the main app—no need for a dozen tiny services."
    )

    assert detect_language(slop_en) == "en"
    rep_slop = evaluate_text(slop_en)
    rep_nat = evaluate_text(natural_en)

    assert set(rep_slop.criteria.keys()) == {"U1", "U2", "U3"}
    assert rep_slop.criteria["U1"].score < 1.0
    assert rep_slop.criteria["U3"].score < 1.0
    assert rep_nat.criteria["U1"].score >= 1.6
    assert rep_nat.criteria["U3"].score >= 1.6


def test_u4_multi_output_homogenization() -> None:
    cookie_cutter = [
        "ご質問ありがとうございます。プロジェクト管理においては、迅速な情報共有が不可欠です。また、課題の特定も重要です。参考になれば幸いです。",
        "ご質問ありがとうございます。チーム運営においては、迅速な情報共有が不可欠です。また、役割の明確化も重要です。参考になれば幸いです。",
        "ご質問ありがとうございます。システム運用においては、迅速な情報共有が不可欠です。また、原因の分析も重要です。参考になれば幸いです。",
    ]
    diverse = [
        "遅れが出そうだと思ったら、まずSlackで1行だけ現状を投げてください。理由は後からで構いません。",
        "昨日の障害はキャッシュの有効期限切れが原因でした。設定値を300秒から60秒へ変更して再発を防ぎます。",
        "来週の定例ミーティングですが、祝日のため木曜15時に変更できないでしょうか？ご都合をお知らせください。",
    ]

    rep_same = evaluate_batch(cookie_cutter)
    rep_div = evaluate_batch(diverse)

    assert rep_same.homogenization is not None
    assert rep_div.homogenization is not None
    assert rep_same.homogenization.score < 1.1
    assert rep_div.homogenization.score >= 1.6


def test_llm_judge_hybrid_and_position_bias_mitigation() -> None:
    cfg = JudgeConfig(provider="ollama", model="dummy")
    doc = evaluate_text("簡単なテスト文です。内容を説明します。")

    def fake_single_caller(sys_p: str, usr_p: str, c: JudgeConfig):
        return {
            "quality_gate_passed": False,
            "quality_gate_issues": ["必須条件である送付日の記載がありません"],
            "scores": {"U1": 1.8, "U2": 1.6, "U3": 0.4, "J1": 1.9, "J2": 1.7, "J3": 0.6},
            "summaries": {"U3": "中身が抽象的で具体情報が不足しています。"},
            "findings": [
                {
                    "criterion_id": "U3",
                    "label": "具体情報の欠落",
                    "excerpt": "内容を説明します。",
                    "message": "具体的な日付がありません。",
                    "suggestion": "明日15時までに送付と明記します。",
                }
            ],
        }

    enriched = apply_llm_judge_to_document("簡単なテスト文です。内容を説明します。", doc, cfg, llm_caller=fake_single_caller)
    assert not enriched.quality_gate.passed
    assert enriched.criteria["U3"].source == "hybrid"
    assert enriched.criteria["U3"].score < 1.2

    # Case 1: Judge always chooses Sample_1 -> position bias detected!
    def biased_caller(sys_p: str, usr_p: str, c: JudgeConfig):
        return {"winner": "Sample_1", "reason": "最初の候補を好むバイアス"}

    pw_biased = judge_pairwise_position_swapped("文A", "文B", cfg, llm_caller=biased_caller)
    assert pw_biased["position_bias_detected"] is True
    assert pw_biased["winner"] == "tie"

    # Case 2: Judge consistently prefers Text B regardless of position
    call_idx = {"n": 0}

    def consistent_caller(sys_p: str, usr_p: str, c: JudgeConfig):
        call_idx["n"] += 1
        # Pass 1 is (A, B) -> B is Sample_2; Pass 2 is (B, A) -> B is Sample_1
        return {
            "winner": "Sample_2" if call_idx["n"] == 1 else "Sample_1",
            "reason": "Bの方が自然で簡潔",
        }

    pw_ok = judge_pairwise_position_swapped("文A", "文B", cfg, llm_caller=consistent_caller)
    assert pw_ok["position_bias_detected"] is False
    assert pw_ok["winner"] == "B"


def test_cli_check_compare_and_sheet_end_to_end(tmp_path: Path) -> None:
    f_slop = tmp_path / "slop.md"
    f_nat = tmp_path / "natural.md"
    f_jsonl = tmp_path / "batch.jsonl"
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    sheet_md = tmp_path / "sheet.md"
    key_json = tmp_path / "key.json"

    f_slop.write_text(
        "素晴らしい質問ですね！この仕組みは、単なる道具ではなく、開発者に効率的な作業を可能にする架け橋です。",
        encoding="utf-8",
    )
    f_nat.write_text(
        "このスクリプトを実行すると、古いログファイルが自動で圧縮されてディスク空き容量が2GBほど増えます。",
        encoding="utf-8",
    )
    f_jsonl.write_text(
        json.dumps({"id": "m1", "text": f_slop.read_text(encoding="utf-8")}, ensure_ascii=False)
        + "\n"
        + json.dumps({"id": "m2", "text": f_nat.read_text(encoding="utf-8")}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    # 1. check JSONL -> JSON output
    rc = run_cli(["check", str(f_jsonl), "--format", "json", "-o", str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["document_count"] == 2
    assert payload["homogenization"] is not None

    # 2. check --fail-under triggers non-zero exit on slop
    rc_fail = run_cli(["check", str(f_slop), "--fail-under", "1.5", "--format", "json"])
    assert rc_fail == 1

    # 3. compare A vs B -> Markdown output
    rc_cmp = run_cli(["compare", str(f_slop), str(f_nat), "--format", "markdown", "-o", str(out_md)])
    assert rc_cmp == 0
    md_text = out_md.read_text(encoding="utf-8")
    assert "ペア比較" in md_text

    # 4. sheet -> Blind evaluation sheet + key mapping
    rc_sheet = run_cli(["sheet", str(f_slop), str(f_nat), "-o", str(sheet_md), "--key-file", str(key_json)])
    assert rc_sheet == 0
    assert "Sample_01" in sheet_md.read_text(encoding="utf-8")
    key_map = json.loads(key_json.read_text(encoding="utf-8"))
    assert set(key_map.values()) == {"slop.md", "natural.md"}

    # 5. Python compare_texts API
    cmp_rep = compare_texts(f_slop.read_text(encoding="utf-8"), f_nat.read_text(encoding="utf-8"))
    assert len(cmp_rep.documents) == 2
