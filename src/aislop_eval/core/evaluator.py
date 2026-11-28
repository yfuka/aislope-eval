"""Single-document native readability evaluator covering Gate, L1-L4, conditional P1, and diagnostics."""

from __future__ import annotations

import re
import statistics
from typing import Any

from aislop_eval.core.ja_nlp import JapaneseAnalysisResult, analyze_japanese_prose
from aislop_eval.core.lexicon import (
    EN_L1_RULES,
    EN_L4_RULES,
    JA_L1_RULES,
    JA_L2_RULES,
    JA_L4_RULES,
    JA_P1_BARE_REQUEST_RE,
    JA_P1_CASUAL_ENDING_RE,
    JA_P1_CUSHION_RE,
    JA_P1_SATE_ITADAKU_RE,
    JA_P1_STIFF_HONORIFIC_RE,
    PatternRule,
)
from aislop_eval.core.models import (
    CriterionScore,
    DocumentReport,
    Genre,
    Language,
    QualityGateResult,
    SpanFinding,
    score_to_grade,
)
from aislop_eval.core.preprocess import ParsedDocument, parse_document
from aislop_eval.core.yomiyasu_adapter import YomiyasuLintOutcome, run_yomiyasu_lint

_EN_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
        "by", "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "will", "would", "can", "could", "should", "may", "might",
        "this", "that", "these", "those", "it", "its", "they", "them", "their", "we", "our",
        "you", "your", "not", "no", "so", "if", "than", "then", "into", "about", "more", "most",
    }
)
_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_EN_INIT_CONN_RE = re.compile(
    r"^\s*(?:furthermore|moreover|additionally|however|consequently|therefore|nevertheless|"
    r"in addition|on the other hand|overall|ultimately),",
    re.IGNORECASE,
)


def compute_mattr(tokens: list[str], window: int = 50) -> float:
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return round(len(set(tokens)) / len(tokens), 3)
    ratios = [
        len(set(tokens[i : i + window])) / window
        for i in range(len(tokens) - window + 1)
    ]
    return round(statistics.mean(ratios), 3)


def _clamp_score(intensity: float) -> tuple[float, float]:
    clamped = round(min(100.0, max(0.0, intensity)), 1)
    rubric = round(max(0.0, 2.0 * (1.0 - clamped / 100.0)), 2)
    return rubric, clamped


def _apply_rules(
    rules: list[PatternRule],
    doc: ParsedDocument,
    *,
    skip_predicate=None,
    max_per_rule: int = 4,
) -> tuple[dict[str, int], list[SpanFinding]]:
    counts: dict[str, int] = {}
    findings: list[SpanFinding] = []
    for rule in rules:
        kept_matches: list[tuple[re.Match[str], int]] = []
        for m in rule.pattern.finditer(doc.stripped_code_text):
            line_no = doc.line_number_at(m.start())
            if skip_predicate is not None and skip_predicate(rule.rule_id, line_no, m.group(0).strip()):
                continue
            kept_matches.append((m, line_no))
        counts[rule.rule_id] = len(kept_matches)
        for m, line_no in kept_matches[:max_per_rule]:
            findings.append(
                SpanFinding(
                    criterion_id=rule.criterion_id,
                    rule_id=rule.rule_id,
                    label=rule.label,
                    excerpt=m.group(0).strip(),
                    line=line_no,
                    message=rule.message,
                    suggestion=rule.suggestion,
                    severity=rule.severity,
                )
            )
    return counts, findings


def _infer_effective_genre(genre: Genre, audience: str) -> Genre:
    if genre != "general" or not audience:
        return genre
    aud = audience.lower()
    if any(k in aud for k in ("友人", "友達", "同僚", "チャット", "カジュアル", "sns", "friend", "casual", "slack")):
        return "casual"
    if any(k in aud for k in ("取引先", "顧客", "上司", "社外", "メール", "client", "customer", "boss")):
        return "business_email"
    if any(k in aud for k in ("技術", "エンジニア", "開発者", "仕様", "tech", "developer")):
        return "tech"
    if any(k in aud for k in ("エッセイ", "小説", "コラム", "ブログ", "essay", "story")):
        return "essay"
    return "general"


def evaluate_document(
    text: str,
    *,
    doc_id: str = "doc_1",
    language: Language | None = None,
    genre: Genre = "general",
    audience: str = "",
    must_include: list[str] | None = None,
    min_chars: int | None = None,
    max_chars: int | None = None,
) -> DocumentReport:
    effective_genre = _infer_effective_genre(genre, audience)
    doc = parse_document(text, language)
    lang = doc.language

    # ------------------------------------------------------------------
    # Prerequisite Quality Gate
    # ------------------------------------------------------------------
    gate_issues: list[str] = []
    if doc.char_count == 0:
        gate_issues.append("テキストが空です。")
    if min_chars is not None and doc.char_count < min_chars:
        gate_issues.append(f"文字数（{doc.char_count}字）が下限（{min_chars}字）を下回っています。")
    if max_chars is not None and doc.char_count > max_chars:
        gate_issues.append(f"文字数（{doc.char_count}字）が上限（{max_chars}字）を超えています。")
    if must_include:
        lower_raw = doc.raw_text.lower()
        for req in must_include:
            alts = [a.strip().lower() for a in req.split("|") if a.strip()]
            if alts and not any(a in lower_raw for a in alts):
                gate_issues.append(f"必須情報（{req}）が含まれていません。")

    quality_gate = QualityGateResult(passed=len(gate_issues) == 0, issues=gate_issues, source="local")

    norm_1k = max(doc.char_count, 100) / 1000.0
    all_findings: list[SpanFinding] = []

    ja_res: JapaneseAnalysisResult | None = None
    yomi: YomiyasuLintOutcome | None = None
    if lang == "ja":
        ja_res = analyze_japanese_prose(
            doc.prose_sentences,
            doc.stripped_code_text,
            doc.char_count,
            doc.line_number_at,
            all_sentences=doc.all_sentences,
        )
        yomi = run_yomiyasu_lint(doc.raw_text, genre=effective_genre)

    # ------------------------------------------------------------------
    # Non-penalizing diagnostic signals (AI style / rhythm / diversity inputs)
    # ------------------------------------------------------------------
    if lang == "ja":
        sent_lengths = [len(re.sub(r"\s+", "", s)) for s in doc.prose_sentences]
        all_words = [
            m
            for s_set in (ja_res.content_lemmas_per_sent if ja_res else [])
            for m in s_set
        ]
    else:
        sent_lengths = [len(_EN_WORD_RE.findall(s)) for s in doc.prose_sentences]
        all_words = [w.lower() for w in _EN_WORD_RE.findall(doc.stripped_code_text)]

    sent_len_mean = round(statistics.mean(sent_lengths), 2) if sent_lengths else 0.0
    sent_len_cv = (
        round(statistics.stdev(sent_lengths) / sent_len_mean, 3)
        if len(sent_lengths) >= 3 and sent_len_mean > 0
        else 0.0
    )
    para_sent_cv = (
        round(
            statistics.stdev(doc.prose_paragraph_sent_counts)
            / statistics.mean(doc.prose_paragraph_sent_counts),
            3,
        )
        if len(doc.prose_paragraph_sent_counts) >= 3
        and statistics.mean(doc.prose_paragraph_sent_counts) > 0
        else 0.0
    )
    mattr = compute_mattr(all_words, window=35 if lang == "ja" else 50)

    # Adjacent sentence paraphrase overlap (used in L4 Conciseness).
    # Require >= 5 content lemmas and a higher Jaccard bar in tech docs so consistent
    # terminology across short procedural sentences is never mistaken for paraphrase padding.
    adj_overlaps: list[float] = []
    min_lemmas = 6 if effective_genre == "tech" else 5
    jacc_thresh = 0.68 if effective_genre == "tech" else 0.58
    if lang == "ja" and ja_res:
        lemma_sets = [s for s in ja_res.content_lemmas_per_sent if len(s) >= min_lemmas]
    else:
        lemma_sets = [
            {w.lower() for w in _EN_WORD_RE.findall(s) if w.lower() not in _EN_STOPWORDS and len(w) > 2}
            for s in doc.all_sentences
        ]
        lemma_sets = [s for s in lemma_sets if len(s) >= min_lemmas]

    high_overlap_pairs = 0
    for i in range(1, len(lemma_sets)):
        union = lemma_sets[i] | lemma_sets[i - 1]
        if union:
            jacc = len(lemma_sets[i] & lemma_sets[i - 1]) / len(union)
            adj_overlaps.append(jacc)
            if jacc >= jacc_thresh:
                high_overlap_pairs += 1
    mean_adj_overlap = round(statistics.mean(adj_overlaps), 3) if adj_overlaps else 0.0

    if high_overlap_pairs >= 2:
        all_findings.append(
            SpanFinding(
                criterion_id="L4",
                rule_id="adjacent_paraphrase_padding",
                label="同じ内容の言い換え・反復",
                excerpt=f"隣接文の語彙重複ペア {high_overlap_pairs}箇所",
                line=1,
                message="前後の文で同じキーワードを言い換えて繰り返しており、回りくどく水増しされています。",
                suggestion="重複する抽象説明を1文にまとめ、具体例や数字に絞ります。",
                severity="warning",
            )
        )

    list_total = len(doc.bullet_items) + len(doc.numbered_items)
    headings_per_1k = round(len(doc.headings) / norm_1k, 2)
    lists_per_1k = round(list_total / norm_1k, 2)
    bold_colon_per_1k = round(doc.bold_colon_items / norm_1k, 2)

    criteria: dict[str, CriterionScore] = {}
    p1_active = False

    if lang == "ja" and ja_res is not None and yomi is not None:
        # Fine-grained deduplication between yomiyasu_lint and local lexicon/ja_nlp:
        # only skip a local match if yomiyasu already reported the same expression on that line.
        yomi_has_ending_rep = yomi.rule_counts.get("sentence_end_repetition", 0) > 0
        yomi_has_bold_label = yomi.rule_counts.get("bold_label_list", 0) > 0

        def _yomi_covered_l1(rule_id: str, line_no: int, matched: str) -> bool:
            msgs = (
                yomi.rule_messages_by_line.get(("slop_vocabulary", line_no), [])
                + yomi.rule_messages_by_line.get(("metaphor_verb", line_no), [])
            )
            if not msgs:
                return False
            joined = " ".join(msgs)
            # Check if the specific matched phrase or its core keyword already appeared in yomiyasu's message
            if matched in joined:
                return True
            for kw in ("解像度", "溶か", "紡", "架け橋", "羅針盤", "シナジー", "昇華", "エコシステム"):
                if kw in matched and kw in joined:
                    return True
            return False

        def _yomi_covered_l4(rule_id: str, line_no: int, matched: str) -> bool:
            if rule_id == "ja_contrast_template":
                return line_no in yomi.rule_lines.get("negative_parallelism", set())
            if rule_id == "ja_meta_signpost":
                return bool(
                    line_no in yomi.rule_lines.get("meta_intro", set())
                    or line_no in yomi.rule_lines.get("count_declaration", set())
                )
            if rule_id in ("ja_sycophancy", "ja_stock_closing"):
                msgs = " ".join(yomi.rule_messages_by_line.get(("meta_filler", line_no), []))
                if not msgs:
                    return False
                for kw in ("いかがでした", "ぜひ", "参考になれば", "ご質問", "最後までお読み"):
                    if kw in matched and kw in msgs:
                        return True
            return False

        l1_counts, l1_findings = _apply_rules(JA_L1_RULES, doc, skip_predicate=_yomi_covered_l1)
        l2_counts, l2_findings = _apply_rules(JA_L2_RULES, doc)
        l4_counts, l4_findings = _apply_rules(JA_L4_RULES, doc, skip_predicate=_yomi_covered_l4)

        all_findings.extend(yomi.findings)
        for jf in ja_res.findings:
            if jf.rule_id == "ja_same_ending_streak" and yomi_has_ending_rep:
                continue
            all_findings.append(jf)
        all_findings.extend(l1_findings)
        all_findings.extend(l2_findings)
        all_findings.extend(l4_findings)

        # ---- L1: 語句・表記の明瞭さ (Lexical Clarity) ----
        kanji_thresh = 0.52 if effective_genre == "tech" else 0.45
        kanji_excess = max(0.0, ja_res.kanji_ratio - kanji_thresh)
        if kanji_excess > 0.04 and doc.char_count >= 120:
            all_findings.append(
                SpanFinding(
                    criterion_id="L1",
                    rule_id="ja_high_kanji_ratio",
                    label="漢字比率が高すぎる（視覚的圧迫）",
                    excerpt=f"漢字比率 {ja_res.kanji_ratio * 100:.1f}%",
                    line=1,
                    message="漢字の割合が高く、紙面・画面上で詰まった印象になり一目で読みにくくなっています。",
                    suggestion="副詞や補助動詞をひらがなに開き、漢語を和語や動詞にほぐします。",
                    severity="info",
                )
            )
        long_kanji_weight = 4.0 if effective_genre == "tech" else 7.0
        l1_intensity = (
            yomi.axis_penalties["L1"]
            + l1_counts.get("ja_vague_metaphor", 0) * 20.0
            + l1_counts.get("ja_excess_vocab", 0) * 10.0
            + l1_counts.get("ja_pronoun_you_they", 0) * 14.0
            + (ja_res.long_kanji_compound_count / norm_1k) * long_kanji_weight
            + kanji_excess * 140.0
        )
        l1_score, l1_intensity = _clamp_score(l1_intensity)

        # ---- L2: 文構造の読みやすさ (Syntactic Clarity) ----
        inanim_weight = 14.0 if effective_genre == "tech" else 22.0
        sahen_thresh = 35.0 if effective_genre == "tech" else 22.0
        ending_streak_penalty = (
            0.0
            if yomi_has_ending_rep
            else (
                (16.0 if ja_res.max_same_ending_streak >= 4 else 0.0)
                + max(0.0, ja_res.same_ending_pair_ratio - 0.55) * 40.0
            )
        )
        l2_intensity = (
            yomi.axis_penalties["L2"]
            + l2_counts.get("ja_inanimate_enable", 0) * inanim_weight
            + l2_counts.get("ja_double_negative", 0) * 8.0
            + ja_res.overlong_sentence_count * 14.0
            + ja_res.severe_overlong_sentence_count * 12.0
            + ja_res.no_comma_long_clause_count * 12.0
            + (ja_res.noun_no_chain_count / norm_1k) * 14.0
            + ja_res.compound_noun_chain_count * 14.0
            + max(0.0, ja_res.sahen_noun_per_1k - sahen_thresh) * 0.7
            + ja_res.doubled_particle_count * 11.0
            + ja_res.adversative_chain_count * 14.0
            + ending_streak_penalty
        )
        l2_score, l2_intensity = _clamp_score(l2_intensity)

        # ---- L3: つながり・流れ (Cohesion & Flow) ----
        l3_flow_penalty = 0.0
        if ja_res.initial_connective_ratio > 0.33 and len(doc.all_sentences) >= 4:
            l3_flow_penalty += (ja_res.initial_connective_ratio - 0.28) * 95.0
            all_findings.append(
                SpanFinding(
                    criterion_id="L3",
                    rule_id="ja_excess_connectives",
                    label="文頭接続詞（また・さらに等）の過剰使用",
                    excerpt=f"文頭接続詞率 {ja_res.initial_connective_ratio * 100:.0f}%",
                    line=1,
                    message="3文に1文以上の割合で『また、』『さらに、』等の接続詞が文頭に置かれ、機械的なつながりになっています。",
                    suggestion="文脈で自然につながる箇所の接続詞を省き、因果や順序が本当に必要な箇所だけ残します。",
                    severity="warning",
                )
            )
        if ja_res.initial_demonstrative_ratio > 0.30 and len(doc.all_sentences) >= 4:
            l3_flow_penalty += (ja_res.initial_demonstrative_ratio - 0.25) * 65.0
            all_findings.append(
                SpanFinding(
                    criterion_id="L3",
                    rule_id="ja_excess_initial_demonstratives",
                    label="文頭指示語（これ・それ等）の多用",
                    excerpt=f"文頭指示語率 {ja_res.initial_demonstrative_ratio * 100:.0f}%",
                    line=1,
                    message="『これ』『それ』『この』で始まる文が多く、何を受けているのか読み手が追いづらくなっています。",
                    suggestion="指示先が曖昧な箇所は具体的な名詞に言い換えます。",
                    severity="info",
                )
            )

        if doc.bold_colon_items >= 2 and not yomi_has_bold_label:
            bc_scale = 0.4 if effective_genre == "tech" else 1.0
            l3_flow_penalty += min(30.0, bold_colon_per_1k * 5.5) * bc_scale
            all_findings.append(
                SpanFinding(
                    criterion_id="L3",
                    rule_id="bold_colon_list",
                    label="『太字見出し＋コロン』型箇条書きの多用",
                    excerpt=f"太字ラベル付き箇条書き {doc.bold_colon_items}箇所",
                    line=1,
                    message="流れのある説明を『- **項目名**: 説明』の形に機械的に分断しています。",
                    suggestion="文脈をつないで読ませたい箇所は散文にし、不要な太字ラベルを外します。",
                    severity="warning" if effective_genre != "tech" else "info",
                )
            )

        if effective_genre in ("casual", "business_email") and len(doc.headings) >= 1:
            l3_flow_penalty += min(25.0, len(doc.headings) * 12.0)
            all_findings.append(
                SpanFinding(
                    criterion_id="L3",
                    rule_id="genre_inappropriate_heading",
                    label="場面に合わない見出し装飾",
                    excerpt=doc.headings[0],
                    line=1,
                    message="メールやチャットで見出し（#）を使うと文章の流れが不自然に切れます。",
                    suggestion="見出しを削り、自然な段落分けだけにします。",
                    severity="warning",
                )
            )

        l3_intensity = yomi.axis_penalties["L3"] + l3_flow_penalty
        l3_score, l3_intensity = _clamp_score(l3_intensity)

        # ---- L4: 簡潔さ (Conciseness) ----
        l4_intensity = (
            yomi.axis_penalties["L4"]
            + (l4_counts.get("ja_redundant_able", 0) / norm_1k) * 11.0
            + (l4_counts.get("ja_redundant_suru", 0) / norm_1k) * 6.0
            + l4_counts.get("ja_tautology", 0) * 14.0
            + (l4_counts.get("ja_wordy_phrases", 0) / norm_1k) * 7.0
            + l4_counts.get("ja_contrast_template", 0) * 16.0
            + l4_counts.get("ja_sycophancy", 0) * 30.0
            + l4_counts.get("ja_meta_signpost", 0) * 20.0
            + (l4_counts.get("ja_abstract_padding", 0) / norm_1k) * 9.0
            + l4_counts.get("ja_stock_closing", 0) * 14.0
            + high_overlap_pairs * 14.0
        )
        l4_score, l4_intensity = _clamp_score(l4_intensity)

        criteria["L1"] = CriterionScore(
            criterion_id="L1",
            name="語句・表記の明瞭さ",
            scope="core",
            score=l1_score,
            grade=score_to_grade(l1_score),
            slop_intensity=l1_intensity,
            source="local",
            summary=_summarize_score(
                l1_score,
                "語句の意味が直感的に取れ、表記・漢字バランスも読みやすいです。",
                "曖昧な比喩・翻訳調の語句・過度な漢字密集など、語レベルでの引っかかりがあります。",
            ),
            metrics={
                "kanji_ratio": ja_res.kanji_ratio,
                "long_kanji_runs": ja_res.long_kanji_compound_count,
                "yomiyasu_L1_hits": sum(
                    cnt for r, cnt in yomi.rule_counts.items()
                    if r in ("metaphor_verb", "metaphor_label", "calque", "translated_term", "slop_vocabulary", "ai_phrase", "thin_evaluation", "katakana_term", "renyo_noun", "bold_not_rendered")
                ),
                "vague_metaphor_hits": l1_counts.get("ja_vague_metaphor", 0) + yomi.rule_counts.get("metaphor_verb", 0),
            },
            findings_count=sum(1 for f in all_findings if f.criterion_id == "L1"),
        )
        criteria["L2"] = CriterionScore(
            criterion_id="L2",
            name="文構造の読みやすさ",
            scope="core",
            score=l2_score,
            grade=score_to_grade(l2_score),
            slop_intensity=l2_intensity,
            source="local",
            summary=_summarize_score(
                l2_score,
                "文の長さ・修飾関係・文末の運びが整理されており、読み返さずに理解できます。",
                "過長文・名詞の詰め込み・モノ主語構文・単調な文末など、文構造の負荷があります。",
            ),
            metrics={
                "max_sentence_chars": ja_res.max_sentence_chars,
                "overlong_sentences": ja_res.overlong_sentence_count,
                "noun_no_chains": ja_res.noun_no_chain_count,
                "compound_noun_chains": ja_res.compound_noun_chain_count,
                "inanimate_enable_hits": l2_counts.get("ja_inanimate_enable", 0),
                "max_same_ending_streak": ja_res.max_same_ending_streak,
            },
            findings_count=sum(1 for f in all_findings if f.criterion_id == "L2"),
        )
        criteria["L3"] = CriterionScore(
            criterion_id="L3",
            name="つながり・流れ",
            scope="core",
            score=l3_score,
            grade=score_to_grade(l3_score),
            slop_intensity=l3_intensity,
            source="local",
            summary=_summarize_score(
                l3_score,
                "接続・指示・構成の運びが自然で、話の筋をスムーズに追えます。",
                "文頭接続詞や指示語の偏り、あるいは流れを分断する過度な装飾・箇条書きがあります。",
            ),
            metrics={
                "initial_connective_ratio": ja_res.initial_connective_ratio,
                "initial_demonstrative_ratio": ja_res.initial_demonstrative_ratio,
                "bold_colon_items": doc.bold_colon_items,
                "lists_per_1k": lists_per_1k,
            },
            findings_count=sum(1 for f in all_findings if f.criterion_id == "L3"),
        )
        criteria["L4"] = CriterionScore(
            criterion_id="L4",
            name="簡潔さ",
            scope="core",
            score=l4_score,
            grade=score_to_grade(l4_score),
            slop_intensity=l4_intensity,
            source="local",
            summary=_summarize_score(
                l4_score,
                "不要な前置きや回りくどい表現が少なく、要点が簡潔に伝わります。",
                "回りくどい文末・重複表現・過剰な否定対比・前置きや言い換え水増しが見られます。",
            ),
            metrics={
                "redundant_able_hits": l4_counts.get("ja_redundant_able", 0),
                "redundant_suru_hits": l4_counts.get("ja_redundant_suru", 0),
                "tautology_hits": l4_counts.get("ja_tautology", 0),
                "high_overlap_pairs": high_overlap_pairs,
                "adjacent_overlap_mean": mean_adj_overlap,
            },
            findings_count=sum(1 for f in all_findings if f.criterion_id == "L4"),
        )

        # ---- Conditional P1: 場面・読者への適合 (Audience & Register Fit) ----
        p1_active = (
            bool(audience.strip())
            or effective_genre in ("business_email", "casual")
            or ja_res.style_mix_detected
        )
        if p1_active:
            sate_hits = len(JA_P1_SATE_ITADAKU_RE.findall(doc.stripped_code_text))
            stiff_hits = len(JA_P1_STIFF_HONORIFIC_RE.findall(doc.stripped_code_text))
            casual_hits = len(JA_P1_CASUAL_ENDING_RE.findall(doc.stripped_code_text))
            cushion_hits = len(JA_P1_CUSHION_RE.findall(doc.stripped_code_text))
            bare_req_hits = len(JA_P1_BARE_REQUEST_RE.findall(doc.stripped_code_text))

            p1_intensity = 0.0
            if ja_res.style_mix_detected:
                p1_intensity += 35.0
            if sate_hits >= 2:
                p1_intensity += min(30.0, (sate_hits - 1) * 14.0)
                all_findings.append(
                    SpanFinding(
                        criterion_id="P1",
                        rule_id="ja_sate_itadaku_overuse",
                        label="『〜させていただく』の過剰使用",
                        excerpt=f"『させていただく』系 {sate_hits}回",
                        line=1,
                        message="過剰なへりくだり表現が重なり、くどく読みにくくなっています。",
                        suggestion="『〜いたします』『〜します』へ簡潔に直します。",
                        severity="warning",
                    )
                )

            if effective_genre == "casual":
                if stiff_hits >= 1 or (ja_res.polite_ratio >= 0.9 and len(doc.all_sentences) >= 2 and casual_hits == 0):
                    p1_intensity += 45.0 if stiff_hits >= 1 else 28.0
                    all_findings.append(
                        SpanFinding(
                            criterion_id="P1",
                            rule_id="ja_too_stiff_for_casual",
                            label="親しい相手に対する他人行儀すぎる敬語",
                            excerpt="ビジネス儀礼表現または硬い敬体一辺倒",
                            line=1,
                            message="カジュアルな場面設定に対し、ビジネス文書のような硬い距離感になっています。",
                            suggestion="相手との親しさに合わせて、くだけた口語や柔らかい語尾に調整します。",
                            severity="high",
                        )
                    )
            elif effective_genre == "business_email":
                if casual_hits >= 1:
                    p1_intensity += 45.0
                    all_findings.append(
                        SpanFinding(
                            criterion_id="P1",
                            rule_id="ja_too_casual_for_business",
                            label="ビジネス場面でのくだけすぎ表現",
                            excerpt=f"口語文末 {casual_hits}箇所",
                            line=1,
                            message="業務メール設定に対して口語的すぎる語尾が混ざっています。",
                            suggestion="丁寧な敬体表現に統一します。",
                            severity="high",
                        )
                    )
                if bare_req_hits >= 2 and cushion_hits == 0:
                    p1_intensity += 24.0
                    all_findings.append(
                        SpanFinding(
                            criterion_id="P1",
                            rule_id="ja_direct_request_no_cushion",
                            label="クッション言葉のない直接的な依頼連発",
                            excerpt=f"『〜してください。』 {bare_req_hits}回（クッション表現なし）",
                            line=1,
                            message="表面上は丁寧語でも、相手の手間を気遣うクッション言葉がなく事務的・高圧的に響きます。",
                            suggestion="『お手数ですが〜いただけますでしょうか』など依頼の負担を和らげる表現を添えます。",
                            severity="warning",
                        )
                    )

            p1_score, p1_intensity = _clamp_score(p1_intensity)
            criteria["P1"] = CriterionScore(
                criterion_id="P1",
                name="場面・読者への適合（条件付き）",
                scope="conditional",
                score=p1_score,
                grade=score_to_grade(p1_score),
                slop_intensity=p1_intensity,
                source="local",
                summary=_summarize_score(
                    p1_score,
                    "指定された場面・相手に対して文体や敬語バランスに大きな破綻はありません。",
                    "敬体・常体の混在や、場面・相手との距離感に合わない表現が見られます。",
                ),
                metrics={
                    "polite_ratio": ja_res.polite_ratio,
                    "style_mix_detected": ja_res.style_mix_detected,
                    "sate_itadaku_hits": sate_hits,
                    "effective_genre": effective_genre,
                },
                findings_count=sum(1 for f in all_findings if f.criterion_id == "P1"),
            )
    else:
        # ------------------------------------------------------------------
        # English Readability (minimal common L1-L4 layer)
        # ------------------------------------------------------------------
        en_l1_counts, en_l1_findings = _apply_rules(EN_L1_RULES, doc)
        en_l4_counts, en_l4_findings = _apply_rules(EN_L4_RULES, doc)
        all_findings.extend(en_l1_findings)
        all_findings.extend(en_l4_findings)

        en_vocab_hits = en_l1_counts.get("en_excess_vocab", 0)
        l1_score, l1_intensity = _clamp_score((en_vocab_hits / norm_1k) * 16.0)

        en_all_lens = [len(_EN_WORD_RE.findall(s)) for s in doc.all_sentences]
        en_overlong = sum(1 for n in en_all_lens if n >= 35)
        en_max_words = max(en_all_lens) if en_all_lens else 0
        if en_overlong:
            all_findings.append(
                SpanFinding(
                    criterion_id="L2",
                    rule_id="en_overlong_sentence",
                    label="Overlong sentence (35+ words)",
                    excerpt=f"{en_overlong} sentence(s), max {en_max_words} words",
                    line=1,
                    message="Long sentences increase cognitive load and force re-reading.",
                    suggestion="Split into shorter single-idea sentences.",
                    severity="warning",
                )
            )
        l2_score, l2_intensity = _clamp_score(en_overlong * 18.0)

        en_conn = sum(1 for s in doc.all_sentences if _EN_INIT_CONN_RE.match(s))
        en_conn_ratio = round(en_conn / max(len(doc.all_sentences), 1), 3)
        l3_pen = max(0.0, en_conn_ratio - 0.25) * 90.0
        if doc.bold_colon_items >= 2:
            l3_pen += min(28.0, bold_colon_per_1k * 5.0) * (0.4 if effective_genre == "tech" else 1.0)
        if effective_genre in ("casual", "business_email") and len(doc.headings) >= 1:
            l3_pen += min(25.0, len(doc.headings) * 12.0)
        l3_score, l3_intensity = _clamp_score(l3_pen)

        l4_pen = (
            en_l4_counts.get("en_contrast_template", 0) * 18.0
            + en_l4_counts.get("en_stock_framing", 0) * 14.0
            + en_l4_counts.get("en_sycophancy", 0) * 32.0
            + en_l4_counts.get("en_meta_padding", 0) * 18.0
            + high_overlap_pairs * 14.0
        )
        l4_score, l4_intensity = _clamp_score(l4_pen)

        criteria["L1"] = CriterionScore(
            criterion_id="L1",
            name="語句・表記の明瞭さ (Lexical Clarity)",
            scope="core",
            score=l1_score,
            grade=score_to_grade(l1_score),
            slop_intensity=l1_intensity,
            source="local",
            summary=_summarize_score(l1_score, "Word choice is direct and concrete.", "Abstract or ornate wording reduces clarity."),
            metrics={"bloated_vocab_hits": en_vocab_hits},
            findings_count=sum(1 for f in all_findings if f.criterion_id == "L1"),
        )
        criteria["L2"] = CriterionScore(
            criterion_id="L2",
            name="文構造の読みやすさ (Syntactic Clarity)",
            scope="core",
            score=l2_score,
            grade=score_to_grade(l2_score),
            slop_intensity=l2_intensity,
            source="local",
            summary=_summarize_score(l2_score, "Sentence structures are concise and easy to parse.", "Overlong sentences increase parsing load."),
            metrics={"max_sentence_words": en_max_words, "overlong_sentences": en_overlong},
            findings_count=sum(1 for f in all_findings if f.criterion_id == "L2"),
        )
        criteria["L3"] = CriterionScore(
            criterion_id="L3",
            name="つながり・流れ (Cohesion & Flow)",
            scope="core",
            score=l3_score,
            grade=score_to_grade(l3_score),
            slop_intensity=l3_intensity,
            source="local",
            summary=_summarize_score(l3_score, "Transitions and layout support smooth reading.", "Heavy discourse markers or fragmented formatting interrupt flow."),
            metrics={"initial_connective_ratio": en_conn_ratio, "bold_colon_items": doc.bold_colon_items},
            findings_count=sum(1 for f in all_findings if f.criterion_id == "L3"),
        )
        criteria["L4"] = CriterionScore(
            criterion_id="L4",
            name="簡潔さ (Conciseness)",
            scope="core",
            score=l4_score,
            grade=score_to_grade(l4_score),
            slop_intensity=l4_intensity,
            source="local",
            summary=_summarize_score(l4_score, "Wording is concise with minimal filler.", "Wordy framing, sycophancy, or repetitive phrasing detected."),
            metrics={
                "contrast_templates": en_l4_counts.get("en_contrast_template", 0),
                "sycophancy_hits": en_l4_counts.get("en_sycophancy", 0),
                "meta_padding_hits": en_l4_counts.get("en_meta_padding", 0),
                "high_overlap_pairs": high_overlap_pairs,
            },
            findings_count=sum(1 for f in all_findings if f.criterion_id == "L4"),
        )

    diagnostic_signals: dict[str, Any] = {
        "sentence_length_mean": sent_len_mean,
        "sentence_length_cv": sent_len_cv,
        "paragraph_sent_cv": para_sent_cv,
        "lexical_mattr": mattr,
        "em_dash_count": doc.em_dash_count,
        "emoji_count": doc.emoji_count,
        "headings_per_1k": headings_per_1k,
        "lists_per_1k": lists_per_1k,
        "p1_active": p1_active,
    }
    if ja_res is not None:
        diagnostic_signals["sentence_mora_cv"] = ja_res.sentence_mora_cv
        diagnostic_signals["polite_ratio"] = ja_res.polite_ratio
        diagnostic_signals["noun_ratio"] = ja_res.noun_ratio
        diagnostic_signals["sahen_noun_per_1k"] = ja_res.sahen_noun_per_1k
    if yomi is not None:
        diagnostic_signals["yomiyasu_version"] = yomi.tool_version
        diagnostic_signals["yomiyasu_total_candidates"] = yomi.total_raw_candidates
        diagnostic_signals["yomiyasu_diagnostic_hits"] = dict(yomi.diagnostic_hits)

    raw_metrics: dict[str, Any] = {
        "headings_count": len(doc.headings),
        "bullet_items_count": len(doc.bullet_items),
        "numbered_items_count": len(doc.numbered_items),
        "bold_spans_count": len(doc.bold_spans),
        "bold_colon_items_count": doc.bold_colon_items,
        "em_dash_count": doc.em_dash_count,
        "emoji_count": doc.emoji_count,
        "pos_templates": ja_res.pos_templates if ja_res else _extract_en_pos_templates(doc.all_sentences),
        "first_sentence": doc.prose_sentences[0] if doc.prose_sentences else (doc.headings[0] if doc.headings else ""),
        "last_sentence": doc.prose_sentences[-1] if doc.prose_sentences else "",
    }

    return DocumentReport(
        doc_id=doc_id,
        language=lang,
        genre=effective_genre,
        audience=audience,
        char_count=doc.char_count,
        prose_char_count=doc.prose_char_count,
        word_count=doc.word_count,
        sentence_count=len(doc.all_sentences),
        paragraph_count=len(doc.prose_paragraphs),
        quality_gate=quality_gate,
        criteria=criteria,
        diagnostic_signals=diagnostic_signals,
        raw_metrics=raw_metrics,
        findings=all_findings,
    )


def _extract_en_pos_templates(sentences: list[str]) -> list[str]:
    templates: list[str] = []
    for sent in sentences:
        words = [w.lower() for w in _EN_WORD_RE.findall(sent)[:12]]
        sig: list[str] = []
        for w in words:
            if w in _EN_STOPWORDS:
                sig.append(f"FW:{w}")
            elif w.endswith(("tion", "sion", "ment", "ness", "ity")):
                sig.append("NOM")
            elif w.endswith("ly"):
                sig.append("ADV")
            elif w.endswith(("ing", "ed")):
                sig.append("VRB")
            else:
                sig.append("CNT")
        if sig:
            templates.append("-".join(sig))
    return templates


def _summarize_score(score: float, good_msg: str, warn_msg: str) -> str:
    return good_msg if score >= 1.5 else warn_msg
