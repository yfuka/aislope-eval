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

    # Whole-document ```markdown wrapper (common from some LLMs) must be unwrapped while inner code stays masked
    wrapped = "```markdown\n# 見出し\n\nこれは本文です。\n\n```python\nx = 2\n```\n```"
    parsed_w = parse_document(wrapped)
    assert parsed_w.language == "ja"
    assert parsed_w.headings == ["見出し"]
    assert parsed_w.char_count > 5
    assert all("x = 2" not in s for s in parsed_w.prose_sentences)


def test_builtin_datasets_are_pure_tech_l1_to_l4() -> None:
    meta = list_datasets_metadata()
    assert {"ja-tech-24", "ja-tech-quick-6", "ja-tech-revision-12", "ja-tech-revision-quick-6", "en-tech-12"} <= set(meta.keys())

    name_24, tasks_24 = get_dataset_tasks("ja-tech-24")
    assert name_24 == "ja-tech-24"
    assert len(tasks_24) == 24

    _, tasks_q6 = get_dataset_tasks("ja-tech-quick-6")
    assert len(tasks_q6) == 6

    _, tasks_rev = get_dataset_tasks("ja-tech-revision-12")
    assert len(tasks_rev) == 12
    assert all(t.task_type == "revision" and len(t.source_text) >= 120 for t in tasks_rev)

    _, tasks_rev6 = get_dataset_tasks("ja-tech-revision-quick-6")
    assert len(tasks_rev6) == 6

    _, tasks_en = get_dataset_tasks("en-tech-12")
    assert len(tasks_en) == 12

    # Built-in datasets focus purely on L1-L4 (no length cutoffs in prompts)
    for ds_tasks in (tasks_24, tasks_rev, tasks_en):
        assert all("目安" not in t.prompt and "words)" not in t.prompt for t in ds_tasks)

    # Backwards-compatible aliases resolve cleanly to the tech-focused datasets
    assert get_dataset_tasks("ja-core-24")[0] == "ja-tech-24"
    assert get_dataset_tasks("ja-quick-6")[0] == "ja-tech-quick-6"
    assert get_dataset_tasks("en-core-12")[0] == "en-tech-12"


def test_business_datasets_and_rhythm_wording_evaluation() -> None:
    meta = list_datasets_metadata()
    assert {"ja-biz-24", "ja-biz-quick-6", "ja-biz-revision-12", "ja-biz-revision-quick-6"} <= set(meta.keys())

    name_biz24, biz24 = get_dataset_tasks("ja-biz-24")
    assert name_biz24 == "ja-biz-24"
    assert len(biz24) == 24
    assert get_dataset_tasks("ja-biz")[0] == "ja-biz-24"
    assert len(get_dataset_tasks("ja-biz-quick-6")[1]) == 6

    name_biz_rev, biz_rev = get_dataset_tasks("ja-biz-revision-12")
    assert name_biz_rev == "ja-biz-revision-12"
    assert len(biz_rev) == 12
    assert len(get_dataset_tasks("ja-biz-revision-quick-6")[1]) == 6
    assert all(t.task_type == "revision" and len(t.source_text) >= 120 for t in biz_rev)

    for ds_tasks in (biz24, biz_rev):
        assert all("字目安" not in t.prompt and "文字程度" not in t.prompt and "文字以内" not in t.prompt for t in ds_tasks)

    # L1: Katakana buzzwords (2+ hits flagged, ignored on single hit) + double honorific
    biz_l1_bad = (
        "今期のアジェンダとして営業スキームを見直し、部門間のシナジーとエビデンスを揃えてKPIにコミットします。"
        "なお、先日の会議で部長がおっしゃられました資料を拝見させていただきました。"
    )
    rep_l1 = evaluate_text(biz_l1_bad)
    l1_rules = {f.rule_id for f in rep_l1.findings if f.criterion_id == "L1"}
    assert "ja_biz_buzzword" in l1_rules
    assert "ja_double_honorific" in l1_rules
    assert rep_l1.criteria["L1"].score < 1.3

    # Single buzzword should not trigger ja_biz_buzzword
    rep_single_buzz = evaluate_text("明日の会議アジェンダを事前に共有します。資料を確認してください。")
    assert "ja_biz_buzzword" not in {f.rule_id for f in rep_single_buzz.findings}

    # L2: Monotonous sentence length/mora rhythm + polite/plain style mix
    robot_biz = (
        "今月の法人営業部では製造業向けの新規開拓を集中的に進め、計十二社との商談を新たに開始します。"
        "既存顧客向けの利用状況ヒアリングも各担当者が計画通りに進め、更新意向の確認を順調に完了します。"
        "一方で見積作成から社内承認までの待機日数が平均四営業日に延びており、早急な改善が必要である。"
        "この遅延を防ぐために来週から標準価格表と自動見積シートを全部署へ配布して運用を統一します。"
        "さらに問い合わせ対応の一次受付を営業事務チームへ集約し、営業担当の商談時間を毎週五時間増やします。"
        "ただし繁忙期にあたる月末最終週だけは営業全員で応援体制を組み、回答遅延の発生を確実に防いだ。"
        "来月五日の定例会議で運用開始後の処理時間と受注率の推移を確認し、次期施策の方針を決定します。"
    )
    rep_robot = evaluate_text(robot_biz)
    l2_rules = {f.rule_id for f in rep_robot.findings if f.criterion_id == "L2"}
    assert "ja_monotonous_rhythm" in l2_rules
    assert "ja_style_mix" in l2_rules
    assert rep_robot.criteria["L2"].score <= 1.4

    # L2: Comma extremes (sparse vs choppy)
    sparse_text = (
        "来月から全社で新しい経費精算システムの試験運用を開始します。"
        "営業部と開発部の全員は領収書を当日中に専用アプリで撮影して送信してください。"
        "上長による承認は毎月十五日までに完了させる必要があります。"
        "経理部での最終確認を経て翌月の給与振込時に精算金額を合算して支払います。"
        "操作方法で不明な点がある社員は社内ポータルの手順書と動画案内を確認してください。"
        "移行期間中の問い合わせは情報システム部の専用窓口で平日夕方に受け付けます。"
    )
    rep_sparse = evaluate_text(sparse_text)
    assert "ja_sparse_commas" in {f.rule_id for f in rep_sparse.findings if f.criterion_id == "L2"}

    choppy_text = (
        "来月から、全社で、新しい、経費精算、システムを、導入、します。"
        "営業部、および、開発部の、全員は、領収書を、当日中に、専用アプリで、撮影して、送信、してください。"
        "上長による、承認は、毎月、十五日までに、必ず、完了、させる、必要が、あります。"
        "経理部での、最終確認を、経て、翌月の、給与振込時に、精算金額を、合算して、支払います。"
        "操作方法で、不明な点が、ある、社員は、社内ポータルの、手順書と、動画を、確認して、ください。"
    )
    rep_choppy = evaluate_text(choppy_text)
    assert "ja_excess_commas" in {f.rule_id for f in rep_choppy.findings if f.criterion_id == "L2"}

    # L4: Sate-itadaku overuse & wordy business cushions (2+ hits)
    wordy_mail = (
        "大変恐れ入りますが、来週火曜の打ち合わせ資料を共有させていただきます。"
        "お手数をおかけいたしますが、ご確認のほどよろしくお願いいたします。"
        "開始時刻も14時30分へ変更させていただきました。"
        "取り急ぎご連絡させていただきましたので、何卒ご理解賜りますようお願い申し上げます。"
    )
    rep_wordy = evaluate_text(wordy_mail)
    l4_rules = {f.rule_id for f in rep_wordy.findings if f.criterion_id == "L4"}
    assert "ja_sate_itadaku_overuse" in l4_rules
    assert "ja_biz_wordy_cushion" in l4_rules
    assert rep_wordy.criteria["L4"].score <= 1.4

    # Clean, well-paced Japanese business proposal & email should score high across L1-L4 with no false positives
    clean_biz_proposal = (
        "紙の領収書とExcelによる経費精算を改め、7月からクラウド経費精算ツールを導入します。\n\n"
        "現状、経理担当3名が毎月45時間を突合と手入力に費やしています。申請不備による差し戻しも全体の25%にのぼり、"
        "承認完了まで平均8営業日かかる状況です。そこで領収書OCRと会計ソフト自動仕訳を備えたツールへ移行します。\n\n"
        "費用は初期費30万円、月額15万円です。導入後は経理の処理時間を月15時間へ減らし、承認も2営業日以内へ短縮できます。"
        "6月に経理と情報システム部で試行したうえで全社展開し、8月末に旧Excel運用を終えます。"
    )
    rep_clean_biz = evaluate_text(clean_biz_proposal)
    for cid in ("L1", "L2", "L3", "L4"):
        assert rep_clean_biz.criteria[cid].score >= 1.6, f"clean biz {cid} low: {rep_clean_biz.criteria[cid]}"

    clean_biz_email = (
        "佐藤様\n\n"
        "いつもお世話になっております。株式会社サンプルの田中です。\n\n"
        "本日17時までに送付予定だったシステム導入見積書ですが、提出を明日6月12日（木）正午までお待ちいただけますでしょうか。"
        "追加でご要望いただいた外部連携オプションについて、協力会社と作業工数の最終確認を進めており、予定より時間がかかっております。\n\n"
        "明日12時までにPDFをメールでお送りします。本日中に社内検討用の概算が必要でしたら、基本構成の目安額を先にお伝えできますのでお知らせください。\n\n"
        "予定が遅れご迷惑をおかけします。引き続きよろしくお願いいたします。"
    )
    rep_clean_mail = evaluate_text(clean_biz_email)
    for cid in ("L1", "L2", "L3", "L4"):
        assert rep_clean_mail.criteria[cid].score >= 1.6, f"clean mail {cid} low: {rep_clean_mail.criteria[cid]}"


def test_japanese_hard_to_read_vs_clear_native_prose() -> None:
    hard_ja = (
        "素晴らしいご質問ですね！本記事ではプロジェクト管理について3つの観点から解説します。\n\n"
        "この新機能は、単なる効率化ツールではなく、開発者に創造的な業務への集中を可能にする未来への架け橋です。"
        "また、対話を通じた課題の解像度の向上の推進を行うことが可能です。"
        "さらに、関係者間の認識のズレを溶かす施策の実施を行うことができます。"
        "したがって、ユーザー設定変更時権限確認処理をまず最初に実行することが重要です。\n\n"
        "- **迅速な共有**: 状況を共有することが可能です。\n"
        "- **原因の特定**: 原因を特定することが可能です。\n"
        "- **再発の防止**: 対策を策定することが可能です。\n\n"
        "いかがでしたでしょうか。ぜひ活用してみてください。"
    )
    clear_ja = (
        "リリース直前にバグが見つかったときは、まず影響範囲だけ切り分けて関係者に一報を入れます。"
        "完璧な報告書を作ろうとして連絡が遅れるのが一番困るからです。\n\n"
        "昨日も決済画面でタイムアウトが出ましたが、ログの該当箇所だけ貼って5分で共有したおかげで、"
        "インフラ担当がすぐに原因のクエリを特定してくれました。迷ったら先に短く知らせるのが鉄則です。"
    )

    rep_hard = evaluate_text(hard_ja)
    rep_clear = evaluate_text(clear_ja)

    assert set(rep_hard.criteria.keys()) == {"L1", "L2", "L3", "L4"}
    assert rep_hard.criteria["L1"].score < 1.3
    assert rep_hard.criteria["L2"].score < 1.4
    assert rep_hard.criteria["L3"].score < 1.5
    assert rep_hard.criteria["L4"].score < 1.0
    assert "yomiyasu_version" in rep_hard.diagnostic_signals
    for cid in ("L1", "L2", "L3", "L4"):
        assert rep_clear.criteria[cid].score >= 1.6


def test_tech_doc_does_not_penalize_uniform_sentences_or_consistent_terminology() -> None:
    # Uniform concise technical prose with repeated terminology (low CV & low MATTR)
    # and polite imperatives ('〜してください') should NOT trigger style-mix or P1 false positives.
    clean_tech = (
        "APIトークンは設定画面から発行します。発行したAPIトークンは環境変数に設定してください。"
        "APIトークンの有効期限は30日です。有効期限が切れたAPIトークンは自動で無効になります。\n\n"
        "- APIトークンはチーム内で共有しません。\n"
        "- 不要になったAPIトークンは管理画面から削除してください。\n"
    )
    rep = evaluate_text(clean_tech)
    assert set(rep.criteria.keys()) == {"L1", "L2", "L3", "L4"}
    assert "sentence_length_cv" in rep.diagnostic_signals
    assert "lexical_mattr" in rep.diagnostic_signals
    for cid in ("L1", "L2", "L3", "L4"):
        assert rep.criteria[cid].score >= 1.6, f"{cid} unexpectedly low: {rep.criteria[cid]}"

    # Overlong sentence (110+ chars) & no-comma clause inside a bullet item must still be caught in L2
    dense_tech = (
        "設定手順を示します。\n\n"
        "- ユーザーが管理画面からロール設定を変更した際にシステム内部で自動的に旧権限キャッシュの破棄と"
        "新しい権限テーブルの再構築を同期的に走らせたうえで監査ログへ記録し続けて各リージョンの通知キューへ順次配信する仕組みです。\n"
    )
    rep_dense = evaluate_text(dense_tech)
    l2_rule_ids = {f.rule_id for f in rep_dense.findings if f.criterion_id == "L2"}
    assert "ja_overlong_sentence" in l2_rule_ids
    assert "ja_no_comma_long_clause" in l2_rule_ids
    assert rep_dense.criteria["L2"].score <= 1.6

    # Blind human sheet reflects pure core L1-L4 (no Gate, no P1)
    from aislop_eval import generate_blind_human_sheet

    sheet_tech, _ = generate_blind_human_sheet([("a", clean_tech)])
    assert "L1：語句・表記" in sheet_tech and "L4：簡潔さ" in sheet_tech
    assert "P1：場面適合" not in sheet_tech
    assert "| **前提**" not in sheet_tech


def test_core_criteria_always_pure_l1_to_l4_without_p1() -> None:
    stiff_reply = "本日はご多忙の折、急なご相談にご対応いただき誠にありがとうございました。大変有益な示唆を得ることができました。"
    casual_reply = "さっきは急な相談に乗ってくれてありがとう！すごく助かったよ。"

    for txt in [
        stiff_reply,
        casual_reply,
        "設定を変更します。確認した。",
    ]:
        rep = evaluate_text(txt)
        assert set(rep.criteria.keys()) == {"L1", "L2", "L3", "L4"}
        assert "P1" not in rep.criteria
        assert all(f.criterion_id != "P1" for f in rep.findings)


def test_revision_meaning_preservation_gate_via_yomiyasu_diff(tmp_path: Path) -> None:
    from aislop_eval import check_revision_meaning_preservation, evaluate_revision_meaning_preservation

    orig = "本日10時15分から30分間、ログインできませんでした。設定を必ず確認してください。"
    good_rw = "本日10時15分から30分間、ログインできない状態でした。設定を必ず確認してください。"
    bad_rw = "本日10時15分から15分間、ログインしづらい状況でした。設定を確認するとよいでしょう。"

    ok_res = check_revision_meaning_preservation(orig, good_rw)
    assert ok_res.passed is True
    assert ok_res.high_risk_count == 0

    bad_res = check_revision_meaning_preservation(orig, bad_rw)
    assert bad_res.passed is False
    assert bad_res.high_risk_count >= 2
    assert any(r["kind"] == "number" for r in bad_res.risks)

    # Hybrid local + LLM meaning-preservation gate
    cfg = JudgeConfig(provider="ollama", model="dummy")
    hybrid_mp = evaluate_revision_meaning_preservation(
        orig,
        bad_rw,
        config=cfg,
        llm_caller=lambda s, u, c: {
            "meaning_preserved": False,
            "severity": "major",
            "issues": ["障害時間が30分から15分に変わっている"],
            "summary": "時間と依頼の強さが変化しています。",
        },
    )
    assert hybrid_mp["source"] == "hybrid"
    assert hybrid_mp["passed"] is False

    # compare_texts & CLI compare --revision
    cmp_rep = compare_texts(orig, bad_rw, check_meaning_preservation=True)
    assert cmp_rep.pairwise_comparison is not None
    assert cmp_rep.pairwise_comparison["meaning_preservation"]["passed"] is False

    fa = tmp_path / "orig.md"
    fb = tmp_path / "rev.md"
    fa.write_text(orig, encoding="utf-8")
    fb.write_text(bad_rw, encoding="utf-8")
    assert run_cli(["compare", str(fa), str(fb), "--revision", "--format", "markdown"]) == 0


def test_english_evaluation_and_u4_homogenization() -> None:
    slop_en = (
        "Great question! In today's fast-paced landscape, microservices are not just a technical choice, "
        "but rather a testament to intricate architectural synergy. It is important to note that this holistic "
        "framework plays a crucial role in paving the way for innovation. In conclusion, only time will tell."
    )
    assert detect_language(slop_en) == "en"
    rep_en = evaluate_text(slop_en)
    assert set(rep_en.criteria.keys()) == {"L1", "L2", "L3", "L4"}
    assert rep_en.criteria["L1"].score < 1.4
    assert rep_en.criteria["L4"].score < 1.0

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
    base_txt = "簡単なテスト文です。内容を説明します。"

    # 1. Minimal semantic defect mode: empty issues leave deterministic local score untouched
    doc_clean = evaluate_text(base_txt)
    orig_l2 = doc_clean.criteria["L2"].score
    enriched_clean = apply_llm_judge_to_document(
        base_txt,
        doc_clean,
        cfg,
        llm_caller=lambda s, u, c: {"issues": []},
    )
    assert set(enriched_clean.criteria.keys()) == {"L1", "L2", "L3", "L4"}
    assert enriched_clean.criteria["L2"].score == orig_l2
    assert enriched_clean.criteria["L2"].metrics["llm_semantic_penalty"] == 0.0

    # 2. Excerpt-backed semantic defects apply bounded penalties (-0.35 major / -0.15 minor, capped at -0.60)
    doc_defect = evaluate_text(base_txt)
    orig_l3 = doc_defect.criteria["L3"].score
    enriched_defect = apply_llm_judge_to_document(
        base_txt,
        doc_defect,
        cfg,
        llm_caller=lambda s, u, c: {
            "issues": [
                {"axis": "L3", "severity": "major", "excerpt": "内容を説明します。", "reason": "主語と前提が欠落"},
                {"axis": "L3", "severity": "minor", "excerpt": "簡単なテスト文です。", "reason": "文のつながりが唐突"},
            ]
        },
    )
    assert enriched_defect.criteria["L3"].score == round(max(0.0, orig_l3 - 0.50), 2)
    assert enriched_defect.criteria["L3"].metrics["llm_semantic_penalty"] == 0.50
    assert enriched_defect.criteria["L3"].source == "hybrid"

    pw_biased = judge_pairwise_position_swapped(
        "文A",
        "文B",
        cfg,
        llm_caller=lambda s, u, c: {"winner": "Sample_1", "reason": "bias"},
    )
    assert pw_biased["position_bias_detected"] is True
    assert pw_biased["winner"] == "tie"


def test_non_llm_enhanced_metrics_detect_mojibake_variants_jumps_and_redundancy() -> None:
    # Non-JIS kanji (忇) + orthographic variants (サーバー/サーバ, 行う/行なう) -> L1
    l1_bad = (
        "分散システムでは結果整合忇と堅牢忇のバランスが重要です。"
        "サーバー側の設定変更を行う際は、対象サーバのヘルスチェックを必ず行なう必要があります。"
    )
    rep_l1 = evaluate_text(l1_bad)
    l1_rules = {f.rule_id for f in rep_l1.findings if f.criterion_id == "L1"}
    assert "ja_non_jis_kanji" in l1_rules
    assert "ja_orthographic_variant" in l1_rules
    assert rep_l1.criteria["L1"].score <= 1.3

    # Paragraph-initial isolated demonstratives -> L3
    l3_bad = (
        "APIの認証トークンは24時間で失効します。\n\n"
        "これはセキュリティ要件を満たすための仕様です。\n\n"
        "それはクライアント側での再発行処理を前提としています。"
    )
    rep_l3 = evaluate_text(l3_bad)
    l3_rules = {f.rule_id for f in rep_l3.findings if f.criterion_id == "L3"}
    assert "ja_para_initial_demonstrative" in l3_rules
    assert rep_l3.criteria["L3"].score <= 1.8

    # Non-adjacent repeated phrasing across intro / middle / conclusion -> L4
    l4_bad = (
        "本番データベースのスロークエリ調査では実行計画とロック待ちを優先して確認します。"
        "監視ダッシュボードのCPU使用率と接続数もあわせて点検します。"
        "本番データベースのスロークエリ調査では実行計画とロック待ちを最初に確認します。"
        "深夜バッチの負荷が高い場合は一時停止を検討します。"
        "最後に本番データベースのスロークエリ調査では実行計画とロック待ちの確認が欠かせません。"
    )
    rep_l4 = evaluate_text(l4_bad)
    l4_rules = {f.rule_id for f in rep_l4.findings if f.criterion_id == "L4"}
    assert "non_adjacent_redundancy" in l4_rules
    assert rep_l4.criteria["L4"].score <= 1.7

    # Plain-form tech ADR with distinct native verbs & standard headings must NOT trigger false positives
    clean_plain_adr = (
        "## 選択肢\n"
        "同期処理では外部の障害が注文APIへ直結する。キュー経由なら負荷を平準化でき、再試行の制御も容易になる。\n\n"
        "## トレードオフ\n"
        "注文の直後にPDFは届かない。完了画面で順次送ると案内し、注文IDをキーにして二重送信を防ぐ。"
        "監視の指標を定め、障害時はDLQから再投入する。ログの個人情報は必ずマスクして安全性を保つ。"
    )
    rep_adr = evaluate_text(clean_plain_adr)
    adr_rules = {f.rule_id for f in rep_adr.findings}
    assert "ja_same_ending_streak" not in adr_rules
    assert "yomiyasu_metaphor_label" not in adr_rules
    assert rep_adr.criteria["L1"].score >= 1.9
    assert rep_adr.criteria["L2"].metrics["max_same_ending_streak"] <= 2
    assert rep_adr.criteria["L2"].score >= 1.65

    # Redundant English glosses & mixed EN/JA section labels -> L1
    gloss_text = (
        "**Context:** 応答遅延を改善する。\n\n"
        "**Decision:** 非同期キューを採用する。\n\n"
        "**比較検討 (Alternatives):** 同期案は不採用。\n\n"
        "**トレードオフ (Consequences):** 運用負荷が増える。"
    )
    rep_gloss = evaluate_text(gloss_text)
    gloss_rules = {f.rule_id for f in rep_gloss.findings if f.criterion_id == "L1"}
    assert "ja_redundant_en_gloss" in gloss_rules
    assert "ja_mixed_heading_lang" in gloss_rules


def test_generation_benchmark_and_persistent_leaderboard(tmp_path: Path) -> None:
    cfg_slop = ModelEndpointConfig.from_target_spec("ollama:qwen2.5:7b=SlopModel", temperature=0.7)
    cfg_nat = ModelEndpointConfig.from_target_spec("ollama:gemma3:12b=NaturalModel", temperature=0.7)

    rate_limit_text = (
        "本APIはAPIキー単位ではなくワークスペース単位でレート制限を適用します。"
        "Freeプランは1分あたり60リクエスト（バースト上限10件/秒）、Proプランは1分あたり300リクエスト（バースト上限50件/秒）が上限です。"
        "上限を超えたリクエストにはHTTPステータス429 Too Many Requestsを返し、Retry-Afterヘッダに再試行までの待機秒数を設定します。"
        "なお、稼働確認用の/v1/healthエンドポイントはレート制限の集計対象外です。"
        "クライアント実装では429を受け取った際、Retry-Afterに示された秒数だけ待機したうえで再送してください。"
        "待機せずに即時リトライを繰り返すと、制限解除直後に再び上限へ達して処理が滞留します。"
        "また、複数サービスから同じワークスペースの別APIキーで呼び出す場合も合算されるため、バッチ処理と画面操作の負荷配分を事前に設計しておくと安全です。"
        "定期的な大量同期には一括取得エンドポイントを併用し、通常リクエストへの影響を抑えてください。"
    )
    adr_text = (
        "注文確定処理における請求書PDF生成と確認メール送信には、メッセージキュー経由の非同期処理を採用します。"
        "同期API呼び出しでこれらを直列実行すると、PDFレンダリングや外部メール基盤の遅延がそのままチェックアウト画面の応答時間へ波及し、タイムアウトや二重注文を招くためです。"
        "非同期構成にすると、注文確定API自体はデータベースへの注文登録とキュー投入だけで高速に応答でき、PDF生成ワーカーやメール送信ワーカーを負荷に応じて独立スケールできます。"
        "一方で、非同期化には処理失敗が利用者の画面に即時反映されないトレードオフがあります。"
        "そのため、ワーカー側には指数バックオフによる自動再試行とデッドレターキューを必ず設け、一定回数失敗したジョブはアラート通知と管理画面からの手動再実行で復旧できるようにします。"
        "さらに、キューの重複配信に備えて注文IDベースの冪等キーを導入し、請求書番号の重複発番やメール二重送信を防止します。"
        "運用時はキュー滞留数とエラー率を常時監視し、外部メール障害時でも注文受付を継続できる体制を維持します。"
    )

    def fake_generator(prompt: str, cfg: ModelEndpointConfig) -> GenerationResult:
        _, m_name, _, _, m_label = cfg.resolve()
        if m_label == "SlopModel":
            txt = (
                "素晴らしいご質問ですね！本記事では429やRetry-After、60と300、同期と非同期、失敗について解説します。"
                "この取り組みは単なるレート制御ではなく、開発者に飛躍的な成長を可能にする未来への架け橋です。"
                "また、認識のズレを溶かし解像度を上げることが可能です。いかがでしたでしょうか。"
            )
        elif "レート制限" in prompt:
            txt = rate_limit_text
        else:
            txt = adr_text
        return GenerationResult(
            text=txt,
            provider="ollama",
            model=m_name,
            label=m_label,
            latency_ms=95,
            temperature=cfg.temperature,
            timestamp_utc="2026-11-28T05:30:00+00:00",
        )

    _, q_tasks = get_dataset_tasks("ja-tech-quick-6")
    lb_json = tmp_path / "leaderboard.json"
    saved_jsonl = tmp_path / "runs.jsonl"

    bench = run_generation_benchmark(
        [cfg_slop, cfg_nat],
        q_tasks[:2],
        dataset_name="ja-tech-quick-6",
        trials=1,
        save_outputs_path=saved_jsonl,
        record_leaderboard=True,
        leaderboard_path=lb_json,
        generator_fn=fake_generator,
    )

    assert len(bench.documents) == 4
    nat_docs = [d for d in bench.documents if d.doc_id.startswith("NaturalModel/")]
    assert all(set(d.criteria.keys()) == {"L1", "L2", "L3", "L4"} for d in nat_docs)
    assert lb_json.exists()
    assert (tmp_path / "LEADERBOARD.md").exists()

    store = LeaderboardStore(lb_json)
    entries = store.load_entries("ja-tech-quick-6")
    assert len(entries) == 2
    ranked = sort_leaderboard(entries, weights={"L1": 2.0, "L2": 2.0, "L4": 1.0})
    assert ranked[0].model_label == "NaturalModel"

    # CLI leaderboard & datasets subcommands
    assert run_cli(["leaderboard", "--leaderboard-file", str(lb_json), "--format", "markdown"]) == 0
    assert run_cli(["datasets"]) == 0
    assert run_cli(["datasets", "ja-tech-quick-6"]) == 0
    assert run_cli(["datasets", "ja-tech-revision-12"]) == 0
    assert "モデル別 比較プロファイル" in render_markdown_report(bench)


def test_revision_benchmark_meaning_preservation_and_delta(tmp_path: Path) -> None:
    _, rev_tasks = get_dataset_tasks("ja-tech-revision-12")
    sample_task = rev_tasks[0]  # ja_rev_01_vague_metaphor (API, 30%, ドキュメント, 完了してください)

    cfg_good = ModelEndpointConfig.from_target_spec("ollama:gemma3:12b=GoodReviser")
    cfg_bad = ModelEndpointConfig.from_target_spec("ollama:qwen2.5:7b=BadReviser")

    good_text = (
        "新しいAPI設計ガイドラインは、開発チームと運用チームの認識の食い違いを減らし、仕様の曖昧さをなくすための基準です。"
        "従来の運用手順を見直し、障害対応の流れを標準化します。レビュー工程の手戻りを減らすことで、"
        "リリースまでの平均リードタイムを30%短縮します。各チームは公開済みのドキュメントを確認し、"
        "今月末までに現行APIの棚卸しを完了してください。"
    )
    bad_text = (
        "新しいAPI設計ガイドラインは、開発チームと運用チームの認識をそろえるための基準です。"
        "レビュー工程の手戻りを減らすことで、リリースまでの平均リードタイムを50%短縮します。"
        "各チームは公開済みのドキュメントを確認し、今月末までに現行APIの棚卸しを検討するとよいでしょう。"
    )

    def fake_rev_gen(prompt: str, cfg: ModelEndpointConfig) -> GenerationResult:
        _, m_name, _, _, m_label = cfg.resolve()
        return GenerationResult(
            text=good_text if m_label == "GoodReviser" else bad_text,
            provider="ollama",
            model=m_name,
            label=m_label,
            latency_ms=80,
            temperature=cfg.temperature,
            timestamp_utc="2026-11-28T06:00:00+00:00",
        )

    out_jsonl = tmp_path / "rev_runs.jsonl"
    bench = run_generation_benchmark(
        [cfg_good, cfg_bad],
        [sample_task],
        dataset_name="ja-tech-revision-12",
        save_outputs_path=out_jsonl,
        record_leaderboard=False,
        generator_fn=fake_rev_gen,
    )

    docs_by_model = {d.generation_meta["model_label"]: d for d in bench.documents if d.generation_meta}
    good_doc = docs_by_model["GoodReviser"]
    bad_doc = docs_by_model["BadReviser"]

    assert good_doc.generation_meta["revision_baseline"]["delta"]["L1"] > 0
    assert good_doc.generation_meta["meaning_preservation"]["passed"] is True
    # Revision meaning check is recorded as reference metadata only
    assert bad_doc.generation_meta["meaning_preservation"]["passed"] is False
    assert out_jsonl.exists()


def test_openrouter_suite_runner_and_discriminative_diagnostics(tmp_path: Path) -> None:
    from aislop_eval import (
        SUITE_CATALOG,
        render_suite_markdown,
        run_benchmark_suite,
    )

    assert {"openrouter-calibration", "openrouter-frontier", "openrouter-cost", "openrouter-tech"} <= set(SUITE_CATALOG.keys())
    assert run_cli(["suite", "--list"]) == 0

    strong_gen = (
        "本APIはワークスペース単位でレート制限を適用します。Freeプランは1分あたり60リクエスト（バースト10件/秒）、"
        "Proプランは1分あたり300リクエスト（バースト50件/秒）が上限です。超過時はHTTP 429を返し、"
        "Retry-Afterヘッダで待機秒数を通知します。なお、/v1/healthエンドポイントは集計対象外となっています。"
        "キャッシュ運用では権限漏れと古いデータ残存を防ぐため、Cache-ControlやVaryヘッダとキャッシュキーの設計が欠かせません。"
        "障害調査ではEXPLAINとロック待ちを優先的に確認してください。created_atのISO 8601移行は3か月間ヘッダ互換で進め、"
        "非同期キュー採用時は失敗時の再試行と監視を整えることで、別の利用者のデータ混入も防げます。"
    )
    weak_gen = (
        "素晴らしいご質問ですね！本記事では単なる機能ではなく未来への架け橋となる仕組みを解説します。"
        "また、認識のズレを溶かし課題の解像度を上げることが可能です。いかがでしたでしょうか。"
    )
    strong_rev = (
        "新しいAPI設計ガイドラインは、開発チームと運用チームの認識の食い違いを減らし、仕様の曖昧さをなくす基準です。"
        "レビューの手戻りを減らし、リードタイムを30%短縮します。公開済みのドキュメントを確認し、今月末までに現行APIの棚卸しを完了してください。"
        "あわせてSDKのタイムアウトは10秒未満に設定し、エラー時はJSONを返します。権限変更の監査ログは180日保存し、"
        "HTTP 500は最大3回再試行して通知します。RedisキャッシュとTTLでCPU使用率を40%削減し、200MB上限・ウイルス検査・7日リンク期限・実行形式禁止を守ります。"
    )
    weak_rev = (
        "素晴らしいご質問ですね！本ガイドラインは、開発チームと運用チームの認識のズレを溶かし、課題の解像度を上げる羅針盤です。"
        "また、本システムは管理者のプロジェクトの権限の設定の変更の履歴の記録の実行を可能にすることができます。"
        "さらに、これは単なる改善ではなく未来への架け橋であり、まず最初に実施を行うことが可能です。いかがでしたでしょうか。"
    )

    def fake_suite_gen(prompt: str, cfg: ModelEndpointConfig) -> GenerationResult:
        _, m_name, _, _, m_label = cfg.resolve()
        is_rev = "【原文】" in prompt
        if m_label == "StrongModel":
            txt = strong_rev if is_rev else strong_gen
            cost = 0.0025
        else:
            txt = weak_rev if is_rev else weak_gen
            cost = 0.0004
        return GenerationResult(
            text=txt,
            provider="openrouter",
            model=m_name,
            label=m_label,
            latency_ms=120 if m_label == "StrongModel" else 60,
            temperature=cfg.temperature,
            timestamp_utc="2026-11-28T06:00:00+00:00",
            usage={"prompt_tokens": 200, "completion_tokens": 180, "cost": cost},
        )

    out_dir = tmp_path / "suite_out"
    rep = run_benchmark_suite(
        "openrouter-calibration",
        targets_override=[
            "ollama:strong:latest=StrongModel",
            "ollama:weak:latest=WeakModel",
        ],
        use_default_judge=False,
        max_workers=2,
        output_dir=out_dir,
        record_leaderboard=False,
        generator_fn=fake_suite_gen,
    )

    assert rep.model_order[0] == "StrongModel"
    assert rep.model_profiles["StrongModel"]["total_cost_usd"] is not None
    assert rep.model_profiles["StrongModel"]["gen_core_mean"] > rep.model_profiles["WeakModel"]["gen_core_mean"]
    assert rep.discriminative_diagnostics["strong_separators"]
    assert (out_dir / "report.md").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "human_eval_sheet.md").exists()
    md = render_suite_markdown(rep)
    assert "ベンチマーク弁別力" in md
    assert "StrongModel" in md

    # Verify --resume reuses saved JSONL outputs without invoking the generator again
    calls = {"n": 0}

    def counting_gen(prompt: str, cfg: ModelEndpointConfig) -> GenerationResult:
        calls["n"] += 1
        return fake_suite_gen(prompt, cfg)

    rep_resumed = run_benchmark_suite(
        "openrouter-calibration",
        targets_override=[
            "ollama:strong:latest=StrongModel",
            "ollama:weak:latest=WeakModel",
        ],
        use_default_judge=False,
        resume=True,
        max_workers=2,
        output_dir=out_dir,
        record_leaderboard=False,
        generator_fn=counting_gen,
    )
    assert calls["n"] == 0
    assert rep_resumed.model_order == rep.model_order


def test_cli_and_nicegui_web_helpers(tmp_path: Path) -> None:
    # Verify multi-text helper used by NiceGUI Check tab ('---' separator)
    multi = "最初の一文です。\n---\n次の一文です。"
    rep = _evaluate_multi_text(multi)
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


def test_latest_model_catalog_and_google_alias() -> None:
    from aislop_eval.llm.providers import (
        DEFAULT_MODELS,
        MODEL_CATALOG,
        get_provider_model_options,
        list_model_presets,
    )

    gemini_ids = {p.model_id for p in MODEL_CATALOG["gemini"]}
    openai_ids = {p.model_id for p in MODEL_CATALOG["openai"]}
    anthropic_ids = {p.model_id for p in MODEL_CATALOG["anthropic"]}

    assert {"gemini-4-carbon", "gemini-4-neon", "gemini-4-argon", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"} <= gemini_ids
    assert {"gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"} <= openai_ids
    assert {"claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"} <= anthropic_ids

    assert DEFAULT_MODELS["gemini"] in gemini_ids
    assert DEFAULT_MODELS["openai"] in openai_ids
    assert DEFAULT_MODELS["anthropic"] in anthropic_ids

    assert len(list_model_presets("openai")) == len(MODEL_CATALOG["openai"])
    assert "gpt-6.2-sol" in get_provider_model_options("openai")

    # Friendly 'google:' prefix alias resolves to 'gemini'
    alias_cfg = ModelEndpointConfig.from_target_spec("google:gemini-4-neon", api_key="k")
    prov, model, _, _, _ = alias_cfg.resolve()
    assert prov == "gemini"
    assert model == "gemini-4-neon"


def test_inference_params_default_omission_and_customization() -> None:
    from aislop_eval.llm.providers import (
        ANTHROPIC_REQUIRED_DEFAULT_MAX_TOKENS,
        build_api_request,
    )

    # 1. Default config sends NO overridden inference params (uses each model's native defaults)
    gem_default = build_api_request(
        "こんにちは",
        ModelEndpointConfig(provider="gemini", model="gemini-4-neon", api_key="k"),
    )
    assert "generationConfig" not in gem_default.payload

    oai_default = build_api_request(
        "Hello",
        ModelEndpointConfig(provider="openai", model="gpt-6.2-sol", api_key="k"),
    )
    assert set(oai_default.payload.keys()) == {"model", "messages"}
    assert "temperature" not in oai_default.payload
    assert "max_tokens" not in oai_default.payload
    assert "max_completion_tokens" not in oai_default.payload

    ant_default = build_api_request(
        "Hello",
        ModelEndpointConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="k"),
    )
    assert ant_default.payload["max_tokens"] == ANTHROPIC_REQUIRED_DEFAULT_MAX_TOKENS
    assert "temperature" not in ant_default.payload
    assert "top_p" not in ant_default.payload
    assert "output_config" not in ant_default.payload

    oll_default = build_api_request(
        "こんにちは",
        ModelEndpointConfig(provider="ollama", model="qwen2.5:7b"),
    )
    assert "options" not in oll_default.payload

    # JudgeConfig also defaults to None (safe for GPT-6 / Claude 5.5)
    j_ep = JudgeConfig(provider="openai", model="gpt-6.2-sol", api_key="k").to_endpoint_config("sys")
    assert j_ep.temperature is None
    assert j_ep.max_tokens is None
    j_req = build_api_request("eval this", j_ep, json_mode=True)
    assert "temperature" not in j_req.payload
    assert j_req.payload["response_format"] == {"type": "json_object"}

    # 2. Customized inference parameters map cleanly to provider-specific schemas
    gem_custom = build_api_request(
        "こんにちは",
        ModelEndpointConfig(
            provider="gemini",
            model="gemini-4-carbon",
            api_key="k",
            temperature=0.4,
            top_p=0.9,
            top_k=40,
            max_tokens=2048,
            reasoning_effort="high",
            seed=42,
            frequency_penalty=0.2,
            presence_penalty=0.1,
            extra_params={"generationConfig": {"candidateCount": 1}},
        ),
    )
    gcfg = gem_custom.payload["generationConfig"]
    assert gcfg["temperature"] == 0.4
    assert gcfg["topP"] == 0.9
    assert gcfg["topK"] == 40
    assert gcfg["maxOutputTokens"] == 2048
    assert gcfg["seed"] == 42
    assert gcfg["frequencyPenalty"] == 0.2
    assert gcfg["presencePenalty"] == 0.1
    assert gcfg["thinkingConfig"] == {"thinkingLevel": "high"}
    assert gcfg["candidateCount"] == 1

    oai_custom = build_api_request(
        "Hello",
        ModelEndpointConfig(
            provider="openai",
            model="gpt-6.2-astra",
            api_key="k",
            max_tokens=4096,
            reasoning_effort="xhigh",
            seed=7,
            extra_params={"verbosity": "low"},
        ),
    )
    assert oai_custom.payload["max_completion_tokens"] == 4096
    assert oai_custom.payload["reasoning_effort"] == "xhigh"
    assert oai_custom.payload["seed"] == 7
    assert oai_custom.payload["verbosity"] == "low"
    assert "temperature" not in oai_custom.payload

    ant_custom = build_api_request(
        "Hello",
        ModelEndpointConfig(
            provider="anthropic",
            model="claude-opus-5-5",
            api_key="k",
            max_tokens=16384,
            reasoning_effort="xhigh",
            top_k=20,
            extra_params={"thinking": {"type": "adaptive"}},
        ),
    )
    assert ant_custom.payload["max_tokens"] == 16384
    assert ant_custom.payload["output_config"] == {"effort": "max"}
    assert ant_custom.payload["top_k"] == 20
    assert ant_custom.payload["thinking"] == {"type": "adaptive"}


def test_gemini_thought_parts_are_excluded_from_generated_text(monkeypatch) -> None:
    import httpx
    from aislop_eval.llm.providers import generate_text_from_api

    class FakeResponse:
        status_code = 200
        is_error = False

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "内部の思考メモです", "thought": True},
                                {"text": "実際の回答本文です。"},
                            ]
                        }
                    }
                ],
                "usageMetadata": {"totalTokenCount": 50},
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            return FakeResponse()

    monkeypatch.setattr(httpx, "Client", FakeClient)
    res = generate_text_from_api(
        "テスト",
        ModelEndpointConfig(provider="gemini", model="gemini-4-neon", api_key="dummy"),
    )
    assert res.text == "実際の回答本文です。"
    assert res.temperature is None
    assert res.inference_params == {}


def test_gui_model_selector_and_inference_param_helpers() -> None:
    import pytest
    from aislop_eval.web.app import (
        _CUSTOM_MODEL_KEY,
        _build_inference_params_dict,
        _build_judge_config,
        _collect_target_specs,
        _format_inference_params_summary,
        _get_judge_model_dropdown_options,
    )

    # Default GUI inference params -> all None / empty
    default_p = _build_inference_params_dict()
    assert default_p["temperature"] is None
    assert default_p["top_p"] is None
    assert default_p["max_tokens"] is None
    assert default_p["reasoning_effort"] is None
    assert default_p["extra_params"] == {}
    assert _format_inference_params_summary(default_p) == "すべてモデル既定値"

    # Customized GUI inference params
    custom_p = _build_inference_params_dict(
        temperature="0.6",
        max_tokens="2048",
        reasoning_effort="medium",
        extra_params_json='{"verbosity": "low"}',
    )
    assert custom_p["temperature"] == 0.6
    assert custom_p["max_tokens"] == 2048
    assert custom_p["reasoning_effort"] == "medium"
    assert custom_p["extra_params"] == {"verbosity": "low"}
    summary = _format_inference_params_summary(custom_p)
    assert "effort=medium" in summary
    assert "temp=0.6" in summary

    with pytest.raises(ValueError):
        _build_inference_params_dict(extra_params_json='["not", "an", "object"]')

    # Target merging & deduplication
    specs = _collect_target_specs(
        ["gemini:gemini-4-neon", "openai:gpt-6.2-sol"],
        "openai:gpt-6.2-sol, anthropic:claude-sonnet-5-5, ollama:qwen2.5:7b",
    )
    assert specs == [
        "gemini:gemini-4-neon",
        "openai:gpt-6.2-sol",
        "anthropic:claude-sonnet-5-5",
        "ollama:qwen2.5:7b",
    ]

    # Judge dropdown options per provider
    for prov, expected_model in (
        ("gemini", "gemini-4-carbon"),
        ("openai", "gpt-6.2-astra"),
        ("anthropic", "claude-opus-5-5"),
    ):
        opts = _get_judge_model_dropdown_options(prov)
        assert expected_model in opts
        assert _CUSTOM_MODEL_KEY in opts

    # JudgeConfig builder with preset vs custom model
    assert _build_judge_config("none") is None
    jc1 = _build_judge_config("anthropic", "claude-sonnet-5-5", "", custom_p)
    assert jc1 is not None
    assert jc1.provider == "anthropic"
    assert jc1.model == "claude-sonnet-5-5"
    assert jc1.reasoning_effort == "medium"

    jc2 = _build_judge_config("openai", _CUSTOM_MODEL_KEY, "gpt-6.2-astra", default_p)
    assert jc2 is not None
    assert jc2.model == "gpt-6.2-astra"
    assert jc2.temperature is None

    # OpenRouter judge dropdown & config
    or_opts = _get_judge_model_dropdown_options("openrouter")
    assert "openai/gpt-6.1-terra" in or_opts
    assert _CUSTOM_MODEL_KEY in or_opts
    jc_or = _build_judge_config("openrouter", "openai/gpt-6.1-terra", "", default_p)
    assert jc_or is not None
    assert jc_or.provider == "openrouter"
    assert jc_or.model == "openai/gpt-6.1-terra"


def test_openrouter_first_class_provider_and_slug_shorthand(tmp_path: Path, monkeypatch) -> None:
    import httpx
    import pytest
    from aislop_eval.llm.providers import (
        OPENROUTER_DEFAULT_BASE_URL,
        build_api_request,
        generate_text_from_api,
        get_provider_status,
        is_provider_configured,
    )

    for key in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)

    # 1. Dedicated OPENROUTER_API_KEY coexists cleanly with OpenAI direct
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-openai-direct\nOPENROUTER_API_KEY=sk-or-v1-dedicated\n",
        encoding="utf-8",
    )

    cfg_explicit = ModelEndpointConfig.from_target_spec("openrouter:openai/gpt-6.1-terra")
    cfg_alias = ModelEndpointConfig.from_target_spec("or:anthropic/claude-sonnet-5-5")
    cfg_slug = ModelEndpointConfig.from_target_spec("openai/gpt-6.1-terra=Terra")
    cfg_slug_variant = ModelEndpointConfig.from_target_spec("meta-llama/llama-4-maverick:free")
    cfg_openai = ModelEndpointConfig.from_target_spec("openai:gpt-6.2-sol")

    req_explicit = build_api_request("Hello", cfg_explicit)
    assert req_explicit.provider == "openrouter"
    assert req_explicit.model == "openai/gpt-6.1-terra"
    assert req_explicit.url == f"{OPENROUTER_DEFAULT_BASE_URL}/chat/completions"
    assert req_explicit.headers["Authorization"] == "Bearer sk-or-v1-dedicated"
    assert req_explicit.headers["X-Title"] == "aislop-eval"

    # OpenRouter uses `max_tokens` (used for in-flight credit reservation) rather than `max_completion_tokens`
    req_or_max = build_api_request(
        "Hello",
        ModelEndpointConfig.from_target_spec("openrouter:openai/gpt-6.1-terra", max_tokens=16384),
    )
    assert req_or_max.payload["max_tokens"] == 16384
    assert "max_completion_tokens" not in req_or_max.payload

    req_alias = build_api_request("Hello", cfg_alias)
    assert req_alias.provider == "openrouter"
    assert req_alias.model == "anthropic/claude-sonnet-5-5"

    req_slug = build_api_request("Hello", cfg_slug)
    assert req_slug.provider == "openrouter"
    assert req_slug.model == "openai/gpt-6.1-terra"
    assert req_slug.label == "Terra"

    req_variant = build_api_request("Hello", cfg_slug_variant)
    assert req_variant.provider == "openrouter"
    assert req_variant.model == "meta-llama/llama-4-maverick:free"

    req_oai = build_api_request("Hello", cfg_openai)
    assert req_oai.provider == "openai"
    assert req_oai.url == "https://api.openai.com/v1/chat/completions"
    assert req_oai.headers["Authorization"] == "Bearer sk-openai-direct"

    # Invalid specs still fail with informative message
    with pytest.raises(ValueError, match="openrouter:openai/gpt-6.1-terra"):
        ModelEndpointConfig.from_target_spec("gpt-6.1-terra")
    with pytest.raises(ValueError):
        ModelEndpointConfig.from_target_spec("https://openrouter.ai/api/v1")

    # 2. Legacy OPENAI_BASE_URL=openrouter.ai + OPENAI_API_KEY fallback works seamlessly
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-or-v1-legacy\nOPENAI_BASE_URL=https://openrouter.ai/api/v1\n",
        encoding="utf-8",
    )
    st_or = get_provider_status("openrouter")
    assert st_or.configured is True
    assert st_or.via_openrouter_fallback is True
    assert st_or.endpoint_host == "openrouter.ai"

    req_legacy_slug = build_api_request(
        "Hello",
        ModelEndpointConfig.from_target_spec("openai/gpt-6.1-terra"),
    )
    assert req_legacy_slug.provider == "openrouter"
    assert req_legacy_slug.url == "https://openrouter.ai/api/v1/chat/completions"
    assert req_legacy_slug.headers["Authorization"] == "Bearer sk-or-v1-legacy"

    # 3. Setting OpenRouter base URL WITHOUT an API key must NOT count as configured
    (tmp_path / ".env").write_text(
        "OPENAI_BASE_URL=https://openrouter.ai/api/v1\n",
        encoding="utf-8",
    )
    assert is_provider_configured("openai") is False
    assert is_provider_configured("openrouter") is False

    # 4. OpenRouter generate_text_from_api parses choices & usage
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=sk-or-v1-test\n", encoding="utf-8")

    class FakeResp:
        status_code = 200
        is_error = False

        def json(self):
            return {
                "choices": [{"message": {"content": "自然な日本語の応答です。"}}],
                "usage": {"total_tokens": 32},
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            return FakeResp()

    monkeypatch.setattr(httpx, "Client", FakeClient)
    res = generate_text_from_api(
        "テスト",
        ModelEndpointConfig.from_target_spec("openai/gpt-6.1-terra"),
    )
    assert res.provider == "openrouter"
    assert res.model == "openai/gpt-6.1-terra"
    assert res.text == "自然な日本語の応答です。"
    assert res.usage == {"total_tokens": 32}


def test_dotenv_live_sync_shadow_detection_and_override(tmp_path: Path, monkeypatch) -> None:
    from aislop_eval.llm.providers import (
        ensure_dotenv_loaded,
        get_env_diagnostics,
        get_provider_status,
        reload_dotenv,
        resolve_api_key,
        resolve_base_url,
    )

    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)

    # 1. UTF-8 BOM & live editing without process restart (including same-length updates & removals)
    env_file = tmp_path / ".env"
    env_file.write_bytes(
        "\ufeffOPENAI_API_KEY=sk-key-1111\nOPENAI_BASE_URL=https://openrouter.ai/api/v1\n".encode("utf-8")
    )
    assert resolve_api_key("openai") == "sk-key-1111"
    assert resolve_base_url("openai") == "https://openrouter.ai/api/v1"

    # Edit key (same length) and comment out OPENAI_BASE_URL -> reflected live
    env_file.write_text(
        "OPENAI_API_KEY=sk-key-2222\n# OPENAI_BASE_URL=https://openrouter.ai/api/v1\n",
        encoding="utf-8",
    )
    assert resolve_api_key("openai") == "sk-key-2222"
    assert resolve_base_url("openai") is None

    # 2. Detect sk-or- key mistakenly placed in OPENAI_API_KEY without OPENAI_BASE_URL
    env_file.write_text("OPENAI_API_KEY=sk-or-v1-wrongplace\n", encoding="utf-8")
    st_oai = get_provider_status("openai")
    assert any("OPENROUTER_API_KEY" in w for w in st_oai.warnings)

    # 3. External shell env var takes precedence by default, is reported, and can be overridden
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-shell-9999")
    env_file.write_text("OPENAI_API_KEY=sk-from-dotenv-1234\n", encoding="utf-8")
    ensure_dotenv_loaded()
    assert resolve_api_key("openai") == "sk-from-shell-9999"

    diag = get_env_diagnostics()
    assert len(diag["shadowed_vars"]) == 1
    assert diag["shadowed_vars"][0]["key"] == "OPENAI_API_KEY"
    # Secret must be masked in diagnostics preview
    assert "shell-9999" not in diag["shadowed_vars"][0]["shell_preview"]
    assert diag["shadowed_vars"][0]["shell_preview"].endswith("9999")

    reload_res = reload_dotenv(override_shell=True)
    assert "OPENAI_API_KEY" in reload_res["updated"]
    assert resolve_api_key("openai") == "sk-from-dotenv-1234"
    assert get_env_diagnostics()["shadowed_vars"] == []


def test_api_error_includes_sanitized_endpoint_url_and_hint(tmp_path: Path, monkeypatch) -> None:
    import httpx
    import pytest
    from aislop_eval.llm.providers import _raise_for_status_with_detail

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-or-v1-mistake")

    # Gemini URL with ?key=... must NOT leak the API key in error text
    req_gem = httpx.Request(
        "POST",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent?key=SECRET_KEY",
    )
    resp_gem = httpx.Response(403, request=req_gem, json={"error": {"message": "API key invalid"}})
    with pytest.raises(httpx.HTTPStatusError) as exc_gem:
        _raise_for_status_with_detail(resp_gem, "gemini", "gemini-4-neon")
    assert "SECRET_KEY" not in str(exc_gem.value)
    assert "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent" in str(exc_gem.value)

    # OpenAI 401 with sk-or- key gives actionable OpenRouter hint
    req_oai = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp_oai = httpx.Response(401, request=req_oai, json={"error": {"message": "Incorrect API key"}})
    with pytest.raises(httpx.HTTPStatusError) as exc_oai:
        _raise_for_status_with_detail(resp_oai, "openai", "gpt-6.1-terra")
    assert "https://api.openai.com/v1/chat/completions" in str(exc_oai.value)
    assert "OPENROUTER_API_KEY" in str(exc_oai.value)


def test_gui_target_preview_and_scoped_custom_base_url() -> None:
    import pytest
    from aislop_eval.cli import build_parser
    from aislop_eval.web.app import _build_target_configs, _preview_target_spec_badge

    # Preview badge recognizes bare OpenRouter slug and flags invalid syntax
    disp, col, ok = _preview_target_spec_badge("openai/gpt-6.1-terra")
    assert ok is True
    assert disp == "openrouter:openai/gpt-6.1-terra"
    assert col == "violet"

    bad_disp, bad_col, bad_ok = _preview_target_spec_badge("gpt-6.1-terra")
    assert bad_ok is False
    assert bad_col == "red"
    assert "形式エラー" in bad_disp

    # Custom Base URL applies ONLY to custom specs when mixed with preset checkboxes
    cfgs = _build_target_configs(
        ["gemini:gemini-3.8-flash", "openrouter:openai/gpt-6.1-terra"],
        "ollama:qwen2.5:7b",
        custom_base_url="http://127.0.0.1:11435",
    )
    by_prov = {c.provider: c for c in cfgs}
    assert by_prov["gemini"].base_url is None
    assert by_prov["openrouter"].base_url is None
    assert by_prov["ollama"].base_url == "http://127.0.0.1:11435"

    # Single-provider presets allow custom Base URL
    single_cfgs = _build_target_configs(
        ["openai:gpt-6.2-sol"],
        "",
        custom_base_url="http://localhost:8000/v1",
    )
    assert single_cfgs[0].base_url == "http://localhost:8000/v1"

    # Multi-provider presets with custom Base URL and no custom targets -> explicit error
    with pytest.raises(ValueError, match="複数プロバイダ"):
        _build_target_configs(
            ["gemini:gemini-3.8-flash", "openai:gpt-6.2-sol"],
            "",
            custom_base_url="http://localhost:8000/v1",
        )

    # CLI accepts --judge openrouter and OpenRouter slug -m
    parser = build_parser()
    parsed = parser.parse_args(["run", "-m", "openai/gpt-6.1-terra", "--judge", "openrouter", "-p", "hi"])
    assert parsed.target == ["openai/gpt-6.1-terra"]
    assert parsed.judge == "openrouter"


def test_benchmark_parallel_execution_order_and_live_progress(tmp_path: Path) -> None:
    import threading
    import time

    from aislop_eval import BenchmarkProgress, EvalTask

    cfg_a = ModelEndpointConfig.from_target_spec("ollama:qwen2.5:7b=ModelA")
    cfg_b = ModelEndpointConfig.from_target_spec("ollama:gemma3:12b=ModelB")
    tasks = [
        EvalTask(task_id="t1", prompt="課題1"),
        EvalTask(task_id="t2", prompt="課題2"),
        EvalTask(task_id="t3", prompt="課題3"),
    ]

    lock = threading.Lock()
    state = {"active": 0, "max_active": 0}
    snapshots: list[BenchmarkProgress] = []
    progress_lines: list[str] = []

    def slow_generator(prompt: str, cfg: ModelEndpointConfig) -> GenerationResult:
        _, m_name, _, _, m_label = cfg.resolve()
        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        try:
            time.sleep(0.05)
            return GenerationResult(
                text=f"{m_label}による{prompt}への自然な回答です。具体的な手順を短くまとめます。",
                provider="ollama",
                model=m_name,
                label=m_label,
                latency_ms=50,
                temperature=None,
                timestamp_utc="2026-11-28T06:00:00+00:00",
            )
        finally:
            with lock:
                state["active"] -= 1

    saved_jsonl = tmp_path / "parallel_runs.jsonl"
    corpus = run_generation_benchmark(
        [cfg_a, cfg_b],
        tasks,
        dataset_name="parallel-test",
        trials=1,
        max_workers=4,
        save_outputs_path=saved_jsonl,
        progress_callback=progress_lines.append,
        status_callback=snapshots.append,
        generator_fn=slow_generator,
    )

    # Parallel execution actually ran concurrently
    assert state["max_active"] >= 2
    assert any(s.in_flight >= 2 and len(s.active_items) >= 2 for s in snapshots)

    # Canonical deterministic ordering is preserved despite parallel completion
    expected_ids = [
        "ModelA/t1#t1",
        "ModelA/t2#t1",
        "ModelA/t3#t1",
        "ModelB/t1#t1",
        "ModelB/t2#t1",
        "ModelB/t3#t1",
    ]
    assert [d.doc_id for d in corpus.documents] == expected_ids
    jsonl_ids = [
        json.loads(line)["id"]
        for line in saved_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert jsonl_ids == expected_ids

    # Lifecycle snapshots & per-model progress
    phases = {s.phase for s in snapshots}
    assert {"starting", "generating", "completed_item", "aggregating", "done"} <= phases
    final_snap = snapshots[-1]
    assert final_snap.phase == "done"
    assert final_snap.completed == 6
    assert final_snap.total == 6
    assert final_snap.failed == 0
    assert final_snap.progress_ratio == 1.0
    assert final_snap.per_model_status["ModelA"]["completed"] == 3
    assert final_snap.per_model_status["ModelB"]["completed"] == 3
    assert len(progress_lines) >= 6


def test_benchmark_sequential_mode_and_cancellation() -> None:
    import threading
    import time
    import pytest

    from aislop_eval import BenchmarkCancelledError, BenchmarkProgress, EvalTask

    cfg = ModelEndpointConfig.from_target_spec("ollama:qwen2.5:7b=SeqModel")
    tasks = [EvalTask(task_id=f"task_{i}", prompt=f"プロンプト{i}") for i in range(4)]

    # 1. Sequential mode (max_workers=1) never exceeds 1 concurrent worker
    lock = threading.Lock()
    state = {"active": 0, "max_active": 0}
    snaps_seq: list[BenchmarkProgress] = []

    def seq_gen(prompt: str, c: ModelEndpointConfig) -> GenerationResult:
        _, m_name, _, _, m_label = c.resolve()
        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        try:
            time.sleep(0.01)
            return GenerationResult(
                text="自然な日本語の文章です。",
                provider="ollama",
                model=m_name,
                label=m_label,
                latency_ms=10,
                temperature=None,
                timestamp_utc="2026-11-28T06:00:00+00:00",
            )
        finally:
            with lock:
                state["active"] -= 1

    corpus_seq = run_generation_benchmark(
        [cfg],
        tasks,
        max_workers=1,
        status_callback=snaps_seq.append,
        generator_fn=seq_gen,
    )
    assert len(corpus_seq.documents) == 4
    assert state["max_active"] == 1
    assert snaps_seq[-1].max_workers == 1

    # 2. Cancellation via cancel_event stops remaining tasks cleanly
    cancel_ev = threading.Event()
    calls = {"n": 0}
    snaps_cancel: list[BenchmarkProgress] = []

    def cancelling_gen(prompt: str, c: ModelEndpointConfig) -> GenerationResult:
        _, m_name, _, _, m_label = c.resolve()
        with lock:
            calls["n"] += 1
            if calls["n"] >= 1:
                cancel_ev.set()
        time.sleep(0.03)
        return GenerationResult(
            text="途中キャンセル用テスト文です。",
            provider="ollama",
            model=m_name,
            label=m_label,
            latency_ms=30,
            temperature=None,
            timestamp_utc="2026-11-28T06:00:00+00:00",
        )

    with pytest.raises(BenchmarkCancelledError):
        run_generation_benchmark(
            [cfg],
            [EvalTask(task_id=f"c_{i}", prompt=f"p{i}") for i in range(8)],
            max_workers=2,
            cancel_event=cancel_ev,
            status_callback=snaps_cancel.append,
            generator_fn=cancelling_gen,
        )
    assert any(s.phase == "cancelled" for s in snaps_cancel)
    assert calls["n"] < 8


def test_parallel_pairwise_judge_multitext_cli_and_ui_trackers() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from aislop_eval import BenchmarkProgress
    from aislop_eval.cli import build_parser
    from aislop_eval.web.app import (
        _LiveBenchmarkTracker,
        _SimpleTaskTracker,
        _format_elapsed_ja,
    )

    # 1. Pairwise position-swapped judge runs both passes in parallel (Barrier proves concurrency)
    barrier = threading.Barrier(2, timeout=2.0)

    def parallel_pairwise_caller(sys_p: str, usr_p: str, cfg: JudgeConfig):
        barrier.wait()
        return {"winner": "Sample_1", "reason": "ok"}

    pw = judge_pairwise_position_swapped(
        "テキストA",
        "テキストB",
        JudgeConfig(provider="ollama", model="dummy"),
        llm_caller=parallel_pairwise_caller,
        parallel=True,
    )
    assert pw["position_bias_detected"] is True
    assert pw["winner"] == "tie"

    # 2. Multi-text check runs in parallel while preserving exact chunk order & progress callbacks
    progress_events: list[tuple[int, int, str]] = []
    multi = "\n---\n".join([f"これはサンプル{i}の自然な日本語です。" for i in range(1, 5)])
    rep = _evaluate_multi_text(
        multi,
        max_workers=4,
        progress_callback=lambda done, tot, msg: progress_events.append((done, tot, msg)),
    )
    assert [d.doc_id for d in rep.documents] == ["Sample_01", "Sample_02", "Sample_03", "Sample_04"]
    assert rep.homogenization is not None
    assert any(done == 4 and tot == 4 for done, tot, _ in progress_events)

    # 3. Thread-safe concurrent SudachiPy + vendored yomiyasu_lint & yomiyasu_diff across worker threads
    from aislop_eval import check_revision_meaning_preservation

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [
            pool.submit(
                evaluate_text,
                f"リリース前の確認作業を{i}件実施しました。ログを見て原因を切り分けます。",
                doc_id=f"thr_{i}",
            )
            for i in range(12)
        ]
        diff_futs = [
            pool.submit(
                check_revision_meaning_preservation,
                f"処理時間は{i + 10}分でした。",
                f"処理時間は{i + 10}分かかりました。",
            )
            for i in range(6)
        ]
        results = [f.result() for f in futs]
        diff_results = [f.result() for f in diff_futs]
    assert len(results) == 12
    assert all(r.language == "ja" and "L1" in r.criteria for r in results)
    assert len(diff_results) == 6
    assert all(dr.passed for dr in diff_results)

    # 4. UI trackers & elapsed formatter
    assert _format_elapsed_ja(4.25) == "4.2秒" or _format_elapsed_ja(4.25) == "4.3秒"
    assert _format_elapsed_ja(65.0) == "1分05.0秒"

    tracker = _LiveBenchmarkTracker()
    tracker.start(headline="開始テスト", max_workers=4, total=2, model_labels=["m1"])
    tracker.on_progress(
        BenchmarkProgress(
            phase="completed_item",
            total=2,
            completed=1,
            failed=0,
            in_flight=1,
            max_workers=4,
            elapsed_seconds=1.2,
            message="完了 (1/2): m1/t1",
        )
    )
    st, logs, cursor = tracker.read_state(0)
    assert st["status_kind"] == "running"
    assert len(logs) == 2
    assert cursor == 2
    _, logs2, cursor2 = tracker.read_state(cursor)
    assert logs2 == []
    assert cursor2 == 2
    tracker.finish_done("全件完了")
    st_done, _, _ = tracker.read_state(cursor2)
    assert st_done["status_kind"] == "done"

    simple = _SimpleTaskTracker()
    simple.start("開始", total=3, mode_label="並列実行中")
    simple.update(2, 3, "進行中")
    simple_st = simple.read_state()
    assert simple_st["completed"] == 2
    assert simple_st["total"] == 3

    # 5. CLI --max-workers / -j / --concurrency flags
    parser = build_parser()
    p_run = parser.parse_args(["run", "-m", "ollama:qwen2.5:7b", "-p", "hi", "-j", "6"])
    assert p_run.max_workers == 6
    p_run_c = parser.parse_args(["run", "-m", "ollama:qwen2.5:7b", "-p", "hi", "--concurrency", "1"])
    assert p_run_c.max_workers == 1
    p_chk = parser.parse_args(["check", "-t", "テスト", "--max-workers", "3"])
    assert p_chk.max_workers == 3


def test_side_by_side_benchmark_data_builder_and_jsonl_loader(tmp_path: Path) -> None:
    from aislop_eval import EvalTask
    from aislop_eval.web.app import (
        _build_side_by_side_data_from_corpus,
        _discover_benchmark_output_files,
        _load_side_by_side_data_from_jsonl,
        _run_compare_evaluation,
    )

    # A/B comparison runs cleanly without any genre/audience parameters
    ra, rb, pw, mp = _run_compare_evaluation(
        "素晴らしいご質問ですね！単なる道具ではなく未来への架け橋です。",
        "古いログを圧縮して空き容量を2GB増やしました。",
        None,
    )
    assert set(ra.criteria.keys()) == {"L1", "L2", "L3", "L4"}
    assert set(rb.criteria.keys()) == {"L1", "L2", "L3", "L4"}
    assert pw is None and mp is None

    cfg_a = ModelEndpointConfig.from_target_spec("ollama:qwen2.5:7b=ModelA")
    cfg_b = ModelEndpointConfig.from_target_spec("ollama:gemma3:12b=ModelB")
    tasks = [
        EvalTask(task_id="t1", prompt="障害連絡の要点を書いてください。"),
        EvalTask(task_id="t2", prompt="API仕様を説明してください。"),
    ]

    def fake_gen(prompt: str, cfg: ModelEndpointConfig) -> GenerationResult:
        _, m_name, _, _, m_label = cfg.resolve()
        return GenerationResult(
            text=f"## {m_label}の回答\n\n{prompt} 具体的なAPIログと手順を確認します。",
            provider="ollama",
            model=m_name,
            label=m_label,
            latency_ms=120,
            temperature=None,
            timestamp_utc="2026-11-29T02:00:00+00:00",
        )

    out_jsonl = tmp_path / "latest_outputs.jsonl"
    corpus = run_generation_benchmark(
        [cfg_a, cfg_b],
        tasks,
        dataset_name="sbs-test",
        trials=1,
        max_workers=2,
        save_outputs_path=out_jsonl,
        generator_fn=fake_gen,
    )

    # 1. CorpusReport carries prompt & text in generation_meta for immediate side-by-side display
    assert corpus.documents[0].generation_meta is not None
    assert "障害連絡" in corpus.documents[0].generation_meta["prompt"]
    assert "ModelAの回答" in corpus.documents[0].generation_meta["text"]

    sbs = _build_side_by_side_data_from_corpus(corpus, source_label="test-run")
    assert sbs["models"] == ["ModelA", "ModelB"]
    assert [t["task_id"] for t in sbs["tasks"]] == ["t1", "t2"]
    assert ("t1", 1, "ModelA") in sbs["cells"]
    assert ("t1", 1, "ModelB") in sbs["cells"]
    assert "ModelBの回答" in sbs["cells"][("t1", 1, "ModelB")]["text"]
    assert set(sbs["cells"][("t1", 1, "ModelA")]["criteria"].keys()) == {"L1", "L2", "L3", "L4"}

    # 2. Discovery ignores leaderboard.jsonl and .part files and prioritizes latest_outputs.jsonl
    (tmp_path / "leaderboard.jsonl").write_text('{"entry_id": "x"}\n', encoding="utf-8")
    (tmp_path / "latest_outputs.jsonl.part").write_text('{"model": "A", "text": "x"}\n', encoding="utf-8")
    sub = tmp_path / "other"
    sub.mkdir()
    other_jsonl = sub / "older.jsonl"
    other_jsonl.write_text(out_jsonl.read_text(encoding="utf-8"), encoding="utf-8")

    discovered = _discover_benchmark_output_files(tmp_path)
    assert discovered[0] == out_jsonl
    assert other_jsonl in discovered
    assert all(p.name != "leaderboard.jsonl" and not p.name.endswith(".part") for p in discovered)

    # 3. Loading saved JSONL reconstructs side-by-side cells & model summaries
    loaded = _load_side_by_side_data_from_jsonl(out_jsonl)
    assert loaded["dataset_name"] == "sbs-test"
    assert loaded["models"] == ["ModelA", "ModelB"]
    assert len(loaded["tasks"]) == 2
    assert "ModelA" in loaded["model_summaries"]
    assert "L1" in loaded["model_summaries"]["ModelA"]["criterion_means"]
    assert loaded["model_summaries"]["ModelA"]["u4_homogenization_score"] is not None


def test_mqm_single_formula_scoring_transparency_and_length_invariance() -> None:
    from aislop_eval.core.yomiyasu_adapter import SEVERITY_WEIGHT

    # 1. Zero findings always yields 2.00 (no hidden penalties)
    clean_text = "設定画面からトークンを発行します。発行したトークンは環境変数に設定します。"
    rep_clean = evaluate_text(clean_text)
    for cid in ("L1", "L2", "L3", "L4"):
        if rep_clean.criteria[cid].findings_count == 0:
            assert rep_clean.criteria[cid].score == 2.0

    # 2. Every axis score matches the single MQM formula exactly from its visible findings
    sample = (
        "素晴らしいご質問ですね！この機能は担当者に作業の効率化を可能にします。"
        "まず最初に課題の解像度を上げることが可能です。"
    )
    rep = evaluate_text(sample)
    unit = max(rep.char_count / 500.0, 1.0)
    for cid in ("L1", "L2", "L3", "L4"):
        axis_findings = [f for f in rep.findings if f.criterion_id == cid]
        total_w = sum(SEVERITY_WEIGHT[f.severity] for f in axis_findings)
        expected = round(max(0.0, 2.0 - 0.1 * (total_w / unit)), 2)
        assert rep.criteria[cid].score == expected

    # 3. Same defect density at 500+ chars yields identical score regardless of length
    from aislop_eval.core.evaluator import score_axis_from_findings
    from aislop_eval.core.models import SpanFinding

    dummy_high = SpanFinding("L1", "r", "lbl", "ex", 1, "msg", "", "high")
    s_500, _, _, _ = score_axis_from_findings([dummy_high], 500)
    s_1000, _, _, _ = score_axis_from_findings([dummy_high] * 2, 1000)
    s_1500, _, _, _ = score_axis_from_findings([dummy_high] * 3, 1500)
    assert s_500 == s_1000 == s_1500 == 1.7

    # Short text (<500 chars) does not explode via small-denominator division
    s_200, _, _, _ = score_axis_from_findings([dummy_high], 200)
    assert s_200 == 1.7


def test_openrouter_mirrors_all_three_providers_and_gui_quick_helpers() -> None:
    from aislop_eval.llm.providers import (
        DEFAULT_MODELS,
        DIRECT_CLOUD_PROVIDERS,
        MODEL_CATALOG,
        get_openrouter_grouped_presets,
        to_openrouter_model_id,
        to_openrouter_spec,
    )
    from aislop_eval.web.app import (
        _QUICK_PRESET_BALANCED,
        _QUICK_PRESET_FLAGSHIP,
        _QUICK_PRESET_OPENROUTER,
        _QUICK_PRESET_OPENROUTER_FLAGSHIP,
        _convert_selected_presets_to_openrouter,
        _get_judge_model_dropdown_options,
    )

    or_by_id = {p.model_id: p for p in MODEL_CATALOG["openrouter"]}
    or_specs = {p.spec for p in MODEL_CATALOG["openrouter"]}
    or_judge_opts = _get_judge_model_dropdown_options("openrouter")

    # Every single model in Google / OpenAI / Anthropic has an exact OpenRouter counterpart
    for prov in DIRECT_CLOUD_PROVIDERS:
        for preset in MODEL_CATALOG[prov]:
            or_id = to_openrouter_model_id(prov, preset.model_id)
            assert or_id in or_by_id, f"Missing OpenRouter preset for {preset.spec} ({or_id})"
            assert or_id in or_judge_opts
            mirrored = or_by_id[or_id]
            assert mirrored.display_name == preset.display_name
            assert mirrored.reasoning_efforts == preset.reasoning_efforts
            assert to_openrouter_spec(preset.spec) == mirrored.spec

    # Specific Anthropic dot-version slugs and Google/OpenAI full coverage
    assert to_openrouter_model_id("anthropic", "claude-fable-5-2") == "anthropic/claude-fable-5.2"
    assert to_openrouter_model_id("anthropic", "claude-opus-5-5") == "anthropic/claude-opus-5.5"
    assert to_openrouter_model_id("anthropic", "claude-sonnet-5-5") == "anthropic/claude-sonnet-5.5"
    assert to_openrouter_model_id("anthropic", "claude-haiku-5-5") == "anthropic/claude-haiku-5.5"
    assert to_openrouter_model_id("gemini", "gemini-4-carbon") == "google/gemini-4-carbon"
    assert to_openrouter_model_id("openai", "gpt-6.2-astra") == "openai/gpt-6.2-astra"
    assert to_openrouter_spec("ollama:qwen2.5:7b") is None

    # OpenRouter default model exists in catalog
    assert DEFAULT_MODELS["openrouter"] in or_by_id

    # Vendor grouping covers every OpenRouter preset cleanly in 4 sections
    grouped = get_openrouter_grouped_presets()
    assert [g[0] for g in grouped] == ["gemini", "openai", "anthropic", "other"]
    flattened = tuple(p for _, _, ps in grouped for p in ps)
    assert flattened == MODEL_CATALOG["openrouter"]
    for idx, prov in enumerate(DIRECT_CLOUD_PROVIDERS):
        assert len(grouped[idx][2]) == len(MODEL_CATALOG[prov])

    # Quick presets for OpenRouter exactly match balanced/flagship 3-provider sets and exist as GUI checkboxes
    assert len(_QUICK_PRESET_OPENROUTER) == len(_QUICK_PRESET_BALANCED) == 3
    assert len(_QUICK_PRESET_OPENROUTER_FLAGSHIP) == len(_QUICK_PRESET_FLAGSHIP) == 3
    assert set(_QUICK_PRESET_OPENROUTER) <= or_specs
    assert set(_QUICK_PRESET_OPENROUTER_FLAGSHIP) <= or_specs
    assert "openrouter:anthropic/claude-sonnet-5.5" in _QUICK_PRESET_OPENROUTER
    assert "openrouter:anthropic/claude-opus-5.5" in _QUICK_PRESET_OPENROUTER_FLAGSHIP

    # One-click conversion from direct 3-provider selection to OpenRouter deduplicates cleanly
    converted = _convert_selected_presets_to_openrouter(
        [
            "gemini:gemini-4-carbon",
            "openai:gpt-6.2-astra",
            "anthropic:claude-fable-5-2",
            "openrouter:openai/gpt-6.2-astra",
        ]
    )
    assert converted == [
        "openrouter:google/gemini-4-carbon",
        "openrouter:openai/gpt-6.2-astra",
        "openrouter:anthropic/claude-fable-5.2",
    ]


def test_empty_or_truncated_output_scores_zero_and_sets_diagnostic() -> None:
    for bad_txt in ("", "   \n\t  ", "短い文"):
        rep = evaluate_text(bad_txt)
        assert rep.diagnostic_signals["is_empty_or_truncated"] is True
        assert set(rep.criteria.keys()) == {"L1", "L2", "L3", "L4"}
        for cid in ("L1", "L2", "L3", "L4"):
            assert rep.criteria[cid].score == 0.0
            assert rep.criteria[cid].grade == "bad"
            assert rep.criteria[cid].slop_intensity == 100.0
        assert any(
            f.rule_id == "empty_or_truncated_output" and f.severity == "high"
            for f in rep.findings
        )

    normal = evaluate_text("明日の定例会議は14時から開始します。資料を事前に確認してください。")
    assert normal.diagnostic_signals["is_empty_or_truncated"] is False
    assert normal.criteria["L1"].score > 1.5


def test_indented_fenced_code_block_is_masked_from_prose_and_overlong_checks() -> None:
    md = (
        "スロークエリ調査の手順を以下にまとめます。\n\n"
        "- まず実行計画を確認するため、次のSQLを実行してください。\n"
        "  ```sql\n"
        "  SELECT u.id, u.email, o.order_number, o.total_amount, o.created_at, p.status "
        "FROM users u INNER JOIN orders o ON u.id = o.user_id INNER JOIN payments p "
        "ON o.id = p.order_id WHERE o.created_at >= '2026-01-01' ORDER BY o.created_at DESC LIMIT 500;\n"
        "  ```\n"
        "- 実行計画でSeq Scanが出ている場合は複合インデックスを追加します。\n"
    )
    parsed = parse_document(md)
    assert all("SELECT" not in s for s in parsed.all_sentences)
    assert all("INNER JOIN" not in s for s in parsed.prose_sentences)

    rep = evaluate_text(md)
    l2_rules = {f.rule_id for f in rep.findings if f.criterion_id == "L2"}
    assert "ja_overlong_sentence" not in l2_rules
    assert "ja_no_comma_long_clause" not in l2_rules
    assert rep.criteria["L2"].score >= 1.8


def test_pairwise_detailed_multiaxis_and_empty_output_api_skip() -> None:
    from aislop_eval import PAIRWISE_AXES

    cfg = JudgeConfig(provider="openrouter", model="qwen/qwen3.8-flash")
    calls = {"n": 0, "saw_source": False}

    def fake_detailed_judge(sys_p: str, usr_p: str, c: JudgeConfig):
        calls["n"] += 1
        if "【推敲前の原文】" in usr_p:
            calls["saw_source"] = True
        # Always pick whichever sample contains "簡潔版"
        s1_part = usr_p.split("=== Sample_1 ===", 1)[1].split("=== Sample_2 ===", 1)[0]
        win = "Sample_1" if "簡潔版" in s1_part else "Sample_2"
        return (
            {
                "overall_winner": win,
                "axis_winners": {
                    "usability_format": win,
                    "tone_wording": win,
                    "readability_rhythm": win,
                    "conciseness": win,
                    "fidelity_constraints": "tie",
                },
                "decisive_excerpt_1": "Sample1抜粋",
                "decisive_excerpt_2": "Sample2抜粋",
                "winner_strengths": ["即用性高い", "簡潔で切れ味良い"],
                "loser_weaknesses": ["過剰Markdown"],
                "reason": "簡潔でそのまま送付できるため。",
            },
            {"prompt_tokens": 300, "completion_tokens": 120, "cost": 0.0004},
        )

    valid_a = "簡潔版：来週火曜の定例資料を共有します。開始は14時30分へ変更しました。"
    valid_b = "丁寧版：大変恐れ入りますが、来週火曜の定例打ち合わせの資料を共有させていただきます。"

    res = judge_pairwise_position_swapped(
        valid_a,
        valid_b,
        cfg,
        task_prompt="ビジネスメールを推敲してください。",
        source_text="原文テキストです。",
        detailed=True,
        llm_caller=fake_detailed_judge,
        parallel=True,
    )
    assert calls["n"] == 2
    assert calls["saw_source"] is True
    assert res["winner"] == "A"
    assert res["position_bias_detected"] is False
    assert set(res["axis_winners"].keys()) == set(PAIRWISE_AXES)
    assert res["axis_winners"]["conciseness"] == "A"
    assert res["axis_winners"]["fidelity_constraints"] == "tie"
    assert "即用性高い" in res["winner_strengths"]
    assert "過剰Markdown" in res["loser_weaknesses"]
    assert res["api_skipped"] is False
    assert res["cost_usd"] == 0.0008

    # Empty output on one side skips API completely (walkover)
    calls["n"] = 0
    wo_b = judge_pairwise_position_swapped("", valid_b, cfg, llm_caller=fake_detailed_judge)
    assert calls["n"] == 0
    assert wo_b["winner"] == "B"
    assert wo_b["walkover"] is True
    assert wo_b["api_skipped"] is True
    assert wo_b["cost_usd"] == 0.0

    wo_tie = judge_pairwise_position_swapped("", "   ", cfg, llm_caller=fake_detailed_judge)
    assert calls["n"] == 0
    assert wo_tie["winner"] == "tie"
    assert wo_tie["walkover"] is True
    assert wo_tie["api_skipped"] is True


def test_pairwise_panel_self_family_exclusion_majority_and_agreement() -> None:
    from aislop_eval import infer_model_family, judge_pairwise_panel

    assert infer_model_family("openrouter:openai/gpt-6.2-sol=GPT-6.2-Sol") == "openai"
    assert infer_model_family("anthropic/claude-haiku-5.5") == "anthropic"
    assert infer_model_family("Gemini-4-Neon") == "google"
    assert infer_model_family("DeepSeek-V4-Pro") == "deepseek"
    assert infer_model_family("qwen/qwen3.8-flash") == "qwen"

    panel = [
        JudgeConfig(provider="openrouter", model="anthropic/claude-haiku-5.5"),
        JudgeConfig(provider="openrouter", model="openai/gpt-6-luna"),
        JudgeConfig(provider="openrouter", model="qwen/qwen3.8-flash"),
    ]
    called_models: list[str] = []

    def fake_panel_caller(sys_p: str, usr_p: str, c: JudgeConfig):
        called_models.append(str(c.model))
        s1_part = usr_p.split("=== Sample_1 ===", 1)[1].split("=== Sample_2 ===", 1)[0]
        win = "Sample_1" if "優秀テキスト" in s1_part else "Sample_2"
        return (
            {
                "overall_winner": win,
                "axis_winners": {
                    "usability_format": win,
                    "tone_wording": win,
                    "readability_rhythm": win,
                    "conciseness": win,
                    "fidelity_constraints": win,
                },
                "decisive_excerpt_1": "抜粋1",
                "decisive_excerpt_2": "抜粋2",
                "winner_strengths": ["即用性高い"],
                "loser_weaknesses": ["末尾の不要解説"],
                "reason": "明瞭で即用性が高い。",
            },
            {"prompt_tokens": 200, "completion_tokens": 100, "cost": 0.0005},
        )

    res = judge_pairwise_panel(
        "優秀テキスト：件名から本文まで簡潔に整った業務メールです。",
        "冗長テキスト：以下を作成しましたのでご確認ください。ポイント解説付きです。",
        panel,
        model_a_name="openai/gpt-6.2-sol",
        model_b_name="google/gemini-4-neon",
        exclude_self_judge=True,
        llm_caller=fake_panel_caller,
        parallel=True,
    )
    assert res["winner"] == "A"
    assert res["agreement_rate"] == 1.0
    assert res["is_close_call"] is False
    # OpenAI judge must be excluded from judging openai/gpt-6.2-sol
    assert "openai/gpt-6-luna" not in called_models
    assert "openrouter:openai/gpt-6-luna" in res["excluded_judges"]
    assert len(res["per_judge"]) == 2
    assert res["cost_usd"] == 0.002  # 2 active judges * 2 passes * $0.0005

    # Fallback when all judges match competing families -> runs both judges rather than raising
    called_models.clear()
    two_panel = panel[:2]  # anthropic + openai
    res_fb = judge_pairwise_panel(
        "優秀テキスト：件名から本文まで簡潔に整った業務メールです。",
        "冗長テキスト：以下を作成しましたのでご確認ください。ポイント解説付きです。",
        two_panel,
        model_a_name="openai/gpt-6.2-sol",
        model_b_name="anthropic/claude-sonnet-5.5",
        exclude_self_judge=True,
        llm_caller=fake_panel_caller,
        parallel=False,
    )
    assert res_fb["excluded_judges"] == []
    assert len(res_fb["per_judge"]) == 2


def test_pairwise_tournament_bt_quirks_close_calls_and_part_cache_resume(tmp_path: Path) -> None:
    from aislop_eval import (
        compute_bradley_terry_elos,
        render_pairwise_markdown,
        run_pairwise_tournament,
    )

    elos = compute_bradley_terry_elos(
        ["Alpha", "Beta", "Gamma"],
        [("Alpha", "Beta", "A"), ("Alpha", "Gamma", "A"), ("Beta", "Gamma", "A")],
    )
    assert elos["Alpha"] > elos["Beta"] > elos["Gamma"]

    records = [
        {
            "model": "StrongModel",
            "model_name": "openai/gpt-6.2-sol",
            "task_id": "t1",
            "task_type": "generation",
            "prompt": "稟議書を作成してください。",
            "source_text": "",
            "text": "STRONG: 結論と費用対効果が一目で分かる稟議書本文です。",
        },
        {
            "model": "MidModel",
            "model_name": "google/gemini-4-neon",
            "task_id": "t1",
            "task_type": "generation",
            "prompt": "稟議書を作成してください。",
            "source_text": "",
            "text": "MID: 稟議書を作成いたしました。以下をご参照ください。",
        },
        {
            "model": "EmptyModel",
            "model_name": "deepseek/deepseek-v4-pro",
            "task_id": "t1",
            "task_type": "generation",
            "prompt": "稟議書を作成してください。",
            "source_text": "",
            "text": "",
        },
        {
            "model": "StrongModel",
            "model_name": "openai/gpt-6.2-sol",
            "task_id": "t2",
            "task_type": "revision",
            "prompt": "メールを推敲してください。",
            "source_text": "元の長文メールです。",
            "text": "STRONG: すっきり整えたビジネスメール本文です。",
        },
        {
            "model": "MidModel",
            "model_name": "google/gemini-4-neon",
            "task_id": "t2",
            "task_type": "revision",
            "prompt": "メールを推敲してください。",
            "source_text": "元の長文メールです。",
            "text": "MID: 丁寧ですが少しクッション語が残ったビジネスメールです。",
        },
        {
            "model": "EmptyModel",
            "model_name": "deepseek/deepseek-v4-pro",
            "task_id": "t2",
            "task_type": "revision",
            "prompt": "メールを推敲してください。",
            "source_text": "元の長文メールです。",
            "text": "WEAK: クッション語と過剰装飾が多いメールです。",
        },
    ]

    calls = {"n": 0}

    def fake_tour_caller(sys_p: str, usr_p: str, c: JudgeConfig):
        calls["n"] += 1
        s1 = usr_p.split("=== Sample_1 ===", 1)[1].split("=== Sample_2 ===", 1)[0]
        s2 = usr_p.split("=== Sample_2 ===", 1)[1]

        def rank_of(txt: str) -> int:
            if "STRONG:" in txt:
                return 3
            if "MID:" in txt:
                return 2
            return 1

        r1, r2 = rank_of(s1), rank_of(s2)
        # Force a close-call tie on t2 between MidModel and EmptyModel if judge is qwen vs haiku
        if "t2" in usr_p or ("MID:" in s1 + s2 and "WEAK:" in s1 + s2):
            win = "Sample_1" if (c.model or "").endswith("haiku-5.5") else "Sample_2"
        else:
            win = "Sample_1" if r1 > r2 else ("Sample_2" if r2 > r1 else "tie")
        return (
            {
                "overall_winner": win,
                "axis_winners": {
                    "usability_format": win,
                    "tone_wording": win,
                    "readability_rhythm": win,
                    "conciseness": win,
                    "fidelity_constraints": win,
                },
                "decisive_excerpt_1": s1.strip()[:20],
                "decisive_excerpt_2": s2.strip()[:20],
                "winner_strengths": ["即用性高い"],
                "loser_weaknesses": ["末尾の不要解説"],
                "reason": "実務即用性の差。",
            },
            {"prompt_tokens": 150, "completion_tokens": 80, "cost": 0.0003},
        )

    out_dir = tmp_path / "tour_out"
    panel_specs = [
        "openrouter:anthropic/claude-haiku-5.5",
        "openrouter:qwen/qwen3.8-flash",
    ]
    rep = run_pairwise_tournament(
        records=records,
        judge_specs=panel_specs,
        exclude_self_judge=True,
        max_workers=2,
        output_dir=out_dir,
        llm_caller=fake_tour_caller,
    )

    assert rep.models[0] == "StrongModel"
    assert rep.elo_ratings["StrongModel"] > rep.elo_ratings["EmptyModel"]
    assert rep.reliability["walkover_matchups"] == 2  # EmptyModel on t1 vs StrongModel & MidModel
    assert rep.record_counts["EmptyModel"]["walkover_losses"] == 2
    assert rep.model_quirks["StrongModel"]["strengths"]
    assert (out_dir / "pairwise_report.md").exists()
    assert (out_dir / "pairwise_summary.json").exists()
    assert (out_dir / "close_calls.md").exists()
    assert (out_dir / "close_calls_key.json").exists()
    assert (out_dir / "pairwise_matches.jsonl.part").exists()
    assert "Bradley-Terry Elo" in render_pairwise_markdown(rep)
    assert calls["n"] > 0

    # Re-running with same output_dir reuses .part cache -> 0 new API calls
    prev_calls = calls["n"]
    rep2 = run_pairwise_tournament(
        records=records,
        judge_specs=panel_specs,
        exclude_self_judge=True,
        max_workers=2,
        output_dir=out_dir,
        llm_caller=fake_tour_caller,
    )
    assert calls["n"] == prev_calls
    assert rep2.elo_ratings == rep.elo_ratings


def test_suite_pairwise_integration_pairwise_only_cli_and_frontier_dataset(tmp_path: Path) -> None:
    from aislop_eval import (
        SUITE_CATALOG,
        render_suite_markdown,
        run_benchmark_suite,
    )
    from aislop_eval.cli import build_parser

    # 1. Stage 3 high-difficulty dataset and frontier-audit suite registration
    ds_name, tasks_all = get_dataset_tasks("ja-frontier-8")
    assert ds_name == "ja-frontier-8"
    assert len(tasks_all) == 8
    assert get_dataset_tasks("ja-frontier")[0] == "ja-frontier-8"
    _, f_gen = get_dataset_tasks("ja-frontier-gen-4")
    _, f_rev = get_dataset_tasks("ja-frontier-rev-4")
    assert len(f_gen) == 4 and all(t.task_type == "generation" for t in f_gen)
    assert len(f_rev) == 4 and all(t.task_type == "revision" and len(t.source_text) >= 120 for t in f_rev)

    assert "openrouter-frontier-audit" in SUITE_CATALOG
    fa_spec = SUITE_CATALOG["openrouter-frontier-audit"]
    assert fa_spec.generation_dataset == "ja-frontier-gen-4"
    assert fa_spec.revision_dataset == "ja-frontier-rev-4"
    assert any("gemini-4-neon" in t for t in fa_spec.targets)

    # 2. Suite with integrated pairwise tournament + pairwise_only zero-generation rerun
    def fake_gen(prompt: str, cfg: ModelEndpointConfig) -> GenerationResult:
        _, m_name, _, _, m_label = cfg.resolve()
        txt = (
            f"{m_label}による回答です。対象条件と期限を正確に反映し、簡潔なビジネス文書としてまとめました。"
            if m_label == "ModelA"
            else f"{m_label}による回答です。以下を作成いたしましたのでご査収のほどよろしくお願いいたします。"
        )
        return GenerationResult(
            text=txt,
            provider="openrouter",
            model=m_name,
            label=m_label,
            latency_ms=80,
            temperature=None,
            timestamp_utc="2026-11-29T06:00:00+00:00",
            usage={"prompt_tokens": 100, "completion_tokens": 80, "cost": 0.001},
        )

    def fake_pw_caller(sys_p: str, usr_p: str, c: JudgeConfig):
        s1 = usr_p.split("=== Sample_1 ===", 1)[1].split("=== Sample_2 ===", 1)[0]
        win = "Sample_1" if "ModelAによる" in s1 else "Sample_2"
        return (
            {
                "overall_winner": win,
                "axis_winners": {
                    "usability_format": win,
                    "tone_wording": win,
                    "readability_rhythm": win,
                    "conciseness": win,
                    "fidelity_constraints": win,
                },
                "decisive_excerpt_1": "抜粋1",
                "decisive_excerpt_2": "抜粋2",
                "winner_strengths": ["即用性高い"],
                "loser_weaknesses": ["前置き冗長"],
                "reason": "ModelAが簡潔。",
            },
            {"prompt_tokens": 120, "completion_tokens": 60, "cost": 0.0002},
        )

    out_dir = tmp_path / "suite_pw_out"
    rep = run_benchmark_suite(
        "openrouter-frontier-audit",
        targets_override=[
            "ollama:a:latest=ModelA",
            "ollama:b:latest=ModelB",
        ],
        pairwise_judge_specs=["openrouter:qwen/qwen3.8-flash"],
        pairwise_llm_caller=fake_pw_caller,
        max_workers=2,
        output_dir=out_dir,
        record_leaderboard=False,
        generator_fn=fake_gen,
    )
    assert rep.pairwise_report is not None
    assert rep.pairwise_report.models[0] == "ModelA"
    assert "close_calls_markdown" in rep.artifacts
    md = render_suite_markdown(rep)
    assert "ペアワイズ比較トーナメント" in md
    assert "BT Elo" in md

    # --pairwise-only skips generator_fn completely (even if generator_fn raises!)
    def must_not_call(prompt: str, cfg: ModelEndpointConfig) -> GenerationResult:
        raise AssertionError("generator_fn must not be called in pairwise_only mode")

    rep_pw_only = run_benchmark_suite(
        "openrouter-frontier-audit",
        pairwise_judge_specs=["openrouter:qwen/qwen3.8-flash"],
        pairwise_only=True,
        pairwise_llm_caller=fake_pw_caller,
        max_workers=2,
        output_dir=out_dir,
        record_leaderboard=False,
        generator_fn=must_not_call,
    )
    assert rep_pw_only.pairwise_report is not None
    assert rep_pw_only.pairwise_report.models[0] == "ModelA"

    # 3. CLI parser supports suite --pairwise-judge / --pairwise-only and tournament subcommand
    parser = build_parser()
    p_suite = parser.parse_args(
        [
            "suite",
            "openrouter-frontier-audit",
            "--pairwise-judge",
            "openrouter:anthropic/claude-haiku-5.5",
            "--pairwise-judge",
            "openrouter:qwen/qwen3.8-flash",
            "--pairwise-only",
            "-o",
            str(out_dir),
        ]
    )
    assert p_suite.pairwise_judge == [
        "openrouter:anthropic/claude-haiku-5.5",
        "openrouter:qwen/qwen3.8-flash",
    ]
    assert p_suite.pairwise_only is True

    p_tour = parser.parse_args(
        [
            "tournament",
            str(out_dir / "generation_outputs.jsonl"),
            "--judge-spec",
            "openrouter:qwen/qwen3.8-flash",
            "--pairing",
            "swiss",
            "-m",
            "ModelA",
            "-m",
            "ModelB",
        ]
    )
    assert p_tour.command == "tournament"
    assert p_tour.pairing == "swiss"
    assert p_tour.model == ["ModelA", "ModelB"]

