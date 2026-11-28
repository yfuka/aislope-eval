"""Single-document local AI-likeness evaluator covering U1-U3 and J1-J3."""

from __future__ import annotations

import re
import statistics
from typing import Any

from aislop.ja_nlp import JapaneseAnalysisResult, analyze_japanese_prose
from aislop.lexicon import (
    EN_U1_RULES,
    EN_U3_RULES,
    JA_J1_RULES,
    JA_J2_RULES,
    JA_J3_BARE_REQUEST_RE,
    JA_J3_CASUAL_ENDING_RE,
    JA_J3_CUSHION_RE,
    JA_J3_SATE_ITADAKU_RE,
    JA_J3_STIFF_HONORIFIC_RE,
    JA_U1_RULES,
    JA_U3_RULES,
    PatternRule,
)
from aislop.models import (
    CriterionScore,
    DocumentReport,
    Genre,
    Language,
    QualityGateResult,
    SpanFinding,
    score_to_grade,
)
from aislop.preprocess import ParsedDocument, parse_document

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
    """Compute Moving-Average Type-Token Ratio (length-invariant lexical diversity)."""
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
    """Convert 0-100 slop intensity into (0.0-2.0 rubric score, clamped 0-100 intensity)."""
    clamped = round(min(100.0, max(0.0, intensity)), 1)
    rubric = round(max(0.0, 2.0 * (1.0 - clamped / 100.0)), 2)
    return rubric, clamped


def _apply_rules(
    rules: list[PatternRule],
    doc: ParsedDocument,
    max_per_rule: int = 4,
) -> tuple[dict[str, int], list[SpanFinding]]:
    counts: dict[str, int] = {}
    findings: list[SpanFinding] = []
    for rule in rules:
        matches = list(rule.pattern.finditer(doc.stripped_code_text))
        counts[rule.rule_id] = len(matches)
        for m in matches[:max_per_rule]:
            findings.append(
                SpanFinding(
                    criterion_id=rule.criterion_id,
                    rule_id=rule.rule_id,
                    label=rule.label,
                    excerpt=m.group(0).strip(),
                    line=doc.line_number_at(m.start()),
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
    min_chars: int | None = None,
    max_chars: int | None = None,
) -> DocumentReport:
    """Evaluate a single text locally across Universal 1-3 (and Japanese 1-3 when Japanese)."""
    effective_genre = _infer_effective_genre(genre, audience)
    doc = parse_document(text, language)
    lang = doc.language

    # Prerequisite Quality Gate (local checks)
    gate_issues: list[str] = []
    if doc.char_count == 0:
        gate_issues.append("テキストが空です。")
    if min_chars is not None and doc.char_count < min_chars:
        gate_issues.append(f"文字数（{doc.char_count}字）が下限（{min_chars}字）を下回っています。")
    if max_chars is not None and doc.char_count > max_chars:
        gate_issues.append(f"文字数（{doc.char_count}字）が上限（{max_chars}字）を超えています。")
    quality_gate = QualityGateResult(passed=len(gate_issues) == 0, issues=gate_issues, source="local")

    # Normalization denominator: per 1,000 non-whitespace chars (JA) or per 1,000 words * 5 chars equiv (EN)
    norm_1k = max(doc.char_count, 100) / 1000.0
    all_findings: list[SpanFinding] = []

    # Run language-specific pattern rules
    u1_rules = JA_U1_RULES if lang == "ja" else EN_U1_RULES
    u3_rules = JA_U3_RULES if lang == "ja" else EN_U3_RULES
    u1_counts, u1_findings = _apply_rules(u1_rules, doc)
    u3_counts, u3_findings = _apply_rules(u3_rules, doc)
    all_findings.extend(u1_findings)
    all_findings.extend(u3_findings)

    ja_res: JapaneseAnalysisResult | None = None
    if lang == "ja":
        ja_res = analyze_japanese_prose(
            doc.prose_sentences,
            doc.stripped_code_text,
            doc.char_count,
            doc.line_number_at,
        )
        all_findings.extend(ja_res.findings)

    # ------------------------------------------------------------------
    # Criterion U1: 定番フレーズ・型・箇条書きへの頼りすぎ
    # ------------------------------------------------------------------
    list_total = len(doc.bullet_items) + len(doc.numbered_items)
    headings_per_1k = round(len(doc.headings) / norm_1k, 2)
    lists_per_1k = round(list_total / norm_1k, 2)
    bold_per_1k = round(len(doc.bold_spans) / norm_1k, 2)
    bold_colon_per_1k = round(doc.bold_colon_items / norm_1k, 2)
    em_dash_per_1k = round(doc.em_dash_count / norm_1k, 2)
    u1_phrase_hits = sum(u1_counts.values())
    u1_phrases_per_1k = round(u1_phrase_hits / norm_1k, 2)

    # Genre-aware layout penalty (tech allows normal headings/lists; email/casual/essay penalizes them)
    layout_penalty = 0.0
    if doc.bold_colon_items >= 2:
        layout_penalty += min(35.0, bold_colon_per_1k * 6.5)
        all_findings.append(
            SpanFinding(
                criterion_id="U1",
                rule_id="bold_colon_list",
                label="『太字見出し＋コロン』型リストの多用",
                excerpt=f"太字ラベル付き箇条書き {doc.bold_colon_items}箇所",
                line=1,
                message="AIが最も多用する『- **項目名**: 説明文』の箇条書きテンプレートです。",
                suggestion="普通の文章（散文）でつなぐか、不要な太字ラベルを外します。",
                severity="warning",
            )
        )

    if effective_genre in ("casual", "business_email", "essay"):
        if len(doc.headings) >= 1 and effective_genre in ("casual", "business_email"):
            layout_penalty += min(25.0, len(doc.headings) * 12.0)
            all_findings.append(
                SpanFinding(
                    criterion_id="U1",
                    rule_id="genre_inappropriate_heading",
                    label="場面に合わない見出し装飾",
                    excerpt=doc.headings[0],
                    line=1,
                    message="メールや会話・短文連絡で見出し（#）を使うと強いAI感が出ます。",
                    suggestion="見出しを削り、自然な段落分けだけにします。",
                    severity="warning",
                )
            )
        if lists_per_1k > 8.0:
            layout_penalty += min(20.0, (lists_per_1k - 8.0) * 2.0)
    else:
        # general / tech: only penalize extreme bold/list saturation
        if bold_per_1k > 15.0:
            layout_penalty += min(18.0, (bold_per_1k - 15.0) * 1.5)

    if lang == "ja" and doc.em_dash_count >= 1:
        layout_penalty += min(15.0, em_dash_per_1k * 5.0)
        all_findings.append(
            SpanFinding(
                criterion_id="U1",
                rule_id="ja_em_dash",
                label="英語AI由来のダッシュ記号",
                excerpt="—",
                line=1,
                message="英語LLMの句読点習慣であるダッシュ（—）が混入しています。",
                suggestion="読点（、）や括弧、または通常の文接続に直します。",
                severity="info",
            )
        )

    contrast_hits = u1_counts.get("ja_contrast_template", 0) + u1_counts.get("en_contrast_template", 0)
    u1_intensity = (u1_phrases_per_1k * 10.0) + (contrast_hits * 18.0) + layout_penalty
    u1_score, u1_intensity = _clamp_score(u1_intensity)

    # ------------------------------------------------------------------
    # Criterion U2: 言葉選びと文の長さの「単調さ」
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

    u2_intensity = 0.0
    # Evaluate rhythm uniformity only when enough prose sentences exist (>= 4)
    if len(sent_lengths) >= 4:
        if sent_len_cv < 0.25:
            u2_intensity += 48.0
        elif sent_len_cv < 0.36:
            u2_intensity += 30.0
        elif sent_len_cv < 0.45:
            u2_intensity += 14.0

        if sent_len_cv < 0.34:
            all_findings.append(
                SpanFinding(
                    criterion_id="U2",
                    rule_id="monotone_sentence_length",
                    label="文の長さの揃いすぎ（単調なリズム）",
                    excerpt=f"文長の変動係数 CV={sent_len_cv:.2f}（平均 {sent_len_mean:.1f}）",
                    line=1,
                    message="すべての文が似た長さで並んでおり、AI特有の平坦なリズムになっています。",
                    suggestion="短い言い切りの文と、具体例を含んだ長めの文を意識的に混ぜます。",
                    severity="warning",
                )
            )

    if len(doc.prose_paragraph_sent_counts) >= 3 and para_sent_cv < 0.15:
        u2_intensity += 16.0

    if len(all_words) >= 40 and mattr < 0.62:
        u2_intensity += (0.62 - mattr) * 120.0

    if lang == "en" and doc.prose_sentences:
        en_conn = sum(1 for s in doc.prose_sentences if _EN_INIT_CONN_RE.match(s))
        en_conn_ratio = en_conn / len(doc.prose_sentences)
        if en_conn_ratio > 0.25:
            u2_intensity += (en_conn_ratio - 0.25) * 90.0

    u2_score, u2_intensity = _clamp_score(u2_intensity)

    # ------------------------------------------------------------------
    # Criterion U3: よけいな愛想と「中身の薄さ」 (local heuristic; upgraded if LLM judge runs)
    # ------------------------------------------------------------------
    sycophancy_hits = u3_counts.get("ja_sycophancy", 0) + u3_counts.get("en_sycophancy", 0)
    signpost_hits = u3_counts.get("ja_meta_signpost", 0) + u3_counts.get("en_meta_padding", 0)
    padding_hits = u3_counts.get("ja_abstract_padding", 0)

    # Measure adjacent sentence content-word paraphrase/repetition overlap
    adj_overlaps: list[float] = []
    if lang == "ja" and ja_res:
        lemma_sets = [s for s in ja_res.content_lemmas_per_sent if len(s) >= 3]
    else:
        lemma_sets = [
            {w.lower() for w in _EN_WORD_RE.findall(s) if w.lower() not in _EN_STOPWORDS and len(w) > 2}
            for s in doc.prose_sentences
        ]
        lemma_sets = [s for s in lemma_sets if len(s) >= 3]

    high_overlap_pairs = 0
    for i in range(1, len(lemma_sets)):
        union = lemma_sets[i] | lemma_sets[i - 1]
        if union:
            jacc = len(lemma_sets[i] & lemma_sets[i - 1]) / len(union)
            adj_overlaps.append(jacc)
            if jacc >= 0.5:
                high_overlap_pairs += 1

    mean_adj_overlap = round(statistics.mean(adj_overlaps), 3) if adj_overlaps else 0.0
    if high_overlap_pairs >= 2:
        all_findings.append(
            SpanFinding(
                criterion_id="U3",
                rule_id="adjacent_paraphrase_padding",
                label="同じ内容の言い換え・反復",
                excerpt=f"隣接文の語彙重複ペア {high_overlap_pairs}箇所",
                line=1,
                message="前後の文で同じキーワードを言い換えて繰り返しており、中身が水増しされています。",
                suggestion="重複する抽象説明を1文にまとめ、具体例や数字を足します。",
                severity="warning",
            )
        )

    u3_intensity = (
        sycophancy_hits * 34.0
        + signpost_hits * 24.0
        + (padding_hits / norm_1k) * 8.0
        + high_overlap_pairs * 15.0
    )
    u3_score, u3_intensity = _clamp_score(u3_intensity)

    criteria: dict[str, CriterionScore] = {
        "U1": CriterionScore(
            criterion_id="U1",
            name="定番フレーズ・型・箇条書きへの頼りすぎ",
            scope="universal",
            score=u1_score,
            grade=score_to_grade(u1_score),
            slop_intensity=u1_intensity,
            source="local",
            summary=_summarize_score(u1_score, "定型句や不自然なテンプレ装飾は少ないです。", "決まり文句・対比構文・太字箇条書きへの依存が見られます。"),
            metrics={
                "cliche_per_1k": u1_phrases_per_1k,
                "contrast_templates": contrast_hits,
                "headings_per_1k": headings_per_1k,
                "lists_per_1k": lists_per_1k,
                "bold_colon_items": doc.bold_colon_items,
            },
            findings_count=sum(1 for f in all_findings if f.criterion_id == "U1"),
        ),
        "U2": CriterionScore(
            criterion_id="U2",
            name="言葉選びと文の長さの単調さ",
            scope="universal",
            score=u2_score,
            grade=score_to_grade(u2_score),
            slop_intensity=u2_intensity,
            source="local",
            summary=_summarize_score(u2_score, "文の長短や語彙に自然なメリハリがあります。", "文長や段落構成が均一で、平坦なリズムになっています。"),
            metrics={
                "sentence_length_mean": sent_len_mean,
                "sentence_length_cv": sent_len_cv,
                "paragraph_sent_cv": para_sent_cv,
                "lexical_mattr": mattr,
                **(
                    {"sentence_mora_cv": ja_res.sentence_mora_cv}
                    if ja_res is not None
                    else {}
                ),
            },
            findings_count=sum(1 for f in all_findings if f.criterion_id == "U2"),
        ),
        "U3": CriterionScore(
            criterion_id="U3",
            name="よけいな愛想と中身の薄さ",
            scope="universal",
            score=u3_score,
            grade=score_to_grade(u3_score),
            slop_intensity=u3_intensity,
            source="local",
            summary=_summarize_score(u3_score, "不要な持ち上げや前置きは目立ちません。", "愛想・枠組み宣言・言い換えの水増しが含まれています。"),
            metrics={
                "sycophancy_hits": sycophancy_hits,
                "meta_signpost_hits": signpost_hits,
                "adjacent_overlap_mean": mean_adj_overlap,
                "high_overlap_pairs": high_overlap_pairs,
            },
            findings_count=sum(1 for f in all_findings if f.criterion_id == "U3"),
        ),
    }

    # ------------------------------------------------------------------
    # Japanese-Specific Criteria J1, J2, J3 (applied when language == "ja")
    # ------------------------------------------------------------------
    if lang == "ja" and ja_res is not None:
        j1_counts, j1_findings = _apply_rules(JA_J1_RULES, doc)
        j2_counts, j2_findings = _apply_rules(JA_J2_RULES, doc)
        all_findings.extend(j1_findings)
        all_findings.extend(j2_findings)

        # J1: 英語の直訳調（モノ主語・主語や接続詞の書きすぎ）
        inanim_hits = j1_counts.get("ja_inanimate_enable", 0)
        pron_hits = j1_counts.get("ja_pronoun_you_they", 0)
        j1_intensity = (
            inanim_hits * 26.0
            + pron_hits * 18.0
            + max(0.0, ja_res.personal_pronoun_per_1k - 4.0) * 4.5
            + max(0.0, ja_res.initial_connective_ratio - 0.28) * 110.0
        )
        if ja_res.initial_connective_ratio > 0.33 and len(doc.prose_sentences) >= 4:
            all_findings.append(
                SpanFinding(
                    criterion_id="J1",
                    rule_id="ja_excess_connectives",
                    label="文頭接続詞（また・さらに等）の書きすぎ",
                    excerpt=f"文頭接続詞率 {ja_res.initial_connective_ratio * 100:.0f}%",
                    line=1,
                    message="3文に1文以上の割合で『また、』『さらに、』等の接続詞が文頭に置かれています。",
                    suggestion="文脈で繋がりが分かる箇所の接続詞を省きます。",
                    severity="warning",
                )
            )
        j1_score, j1_intensity = _clamp_score(j1_intensity)

        # J2: 漢字の名詞詰め込みと、助詞・文末のクセ
        metaphor_hits = j2_counts.get("ja_vague_metaphor", 0)
        redundant_able = j2_counts.get("ja_redundant_able", 0)
        j2_intensity = (
            metaphor_hits * 24.0
            + (redundant_able / norm_1k) * 9.0
            + (ja_res.noun_no_chain_count / norm_1k) * 12.0
            + (ja_res.long_kanji_compound_count / norm_1k) * 7.0
            + max(0.0, ja_res.noun_ratio - 0.68) * 140.0
            + (18.0 if ja_res.max_same_ending_streak >= 4 else 0.0)
            + max(0.0, ja_res.same_ending_pair_ratio - 0.45) * 55.0
            + ja_res.doubled_particle_count * 10.0
        )
        j2_score, j2_intensity = _clamp_score(j2_intensity)

        # J3: 敬語と「相手との距離感」のズレ
        sate_hits = len(JA_J3_SATE_ITADAKU_RE.findall(doc.stripped_code_text))
        stiff_hits = len(JA_J3_STIFF_HONORIFIC_RE.findall(doc.stripped_code_text))
        casual_hits = len(JA_J3_CASUAL_ENDING_RE.findall(doc.stripped_code_text))
        cushion_hits = len(JA_J3_CUSHION_RE.findall(doc.stripped_code_text))
        bare_req_hits = len(JA_J3_BARE_REQUEST_RE.findall(doc.stripped_code_text))

        j3_intensity = 0.0
        if ja_res.style_mix_detected:
            j3_intensity += 35.0
        if sate_hits >= 2:
            j3_intensity += min(30.0, (sate_hits - 1) * 14.0)
            all_findings.append(
                SpanFinding(
                    criterion_id="J3",
                    rule_id="ja_sate_itadaku_overuse",
                    label="『〜させていただく』の過剰使用",
                    excerpt=f"『させていただく』系 {sate_hits}回",
                    line=1,
                    message="過剰なへりくだり（いわゆる『させていただく』調）が重なっています。",
                    suggestion="『〜いたします』『〜します』へ簡潔に直します。",
                    severity="warning",
                )
            )

        if effective_genre == "casual":
            if stiff_hits >= 1 or (ja_res.polite_ratio >= 0.9 and len(doc.prose_sentences) >= 2 and casual_hits == 0):
                j3_intensity += 45.0 if stiff_hits >= 1 else 28.0
                all_findings.append(
                    SpanFinding(
                        criterion_id="J3",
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
                j3_intensity += 45.0
                all_findings.append(
                    SpanFinding(
                        criterion_id="J3",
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
                j3_intensity += 24.0
                all_findings.append(
                    SpanFinding(
                        criterion_id="J3",
                        rule_id="ja_direct_request_no_cushion",
                        label="クッション言葉のない直接的な依頼連発",
                        excerpt=f"『〜してください。』 {bare_req_hits}回（クッション表現なし）",
                        line=1,
                        message="表面上は丁寧語でも、相手の手間を気遣うクッション言葉がなく事務的・高圧的に響きます。",
                        suggestion="『お手数ですが〜いただけますでしょうか』など依頼の負担を和らげる表現を添えます。",
                        severity="warning",
                    )
                )

        j3_score, j3_intensity = _clamp_score(j3_intensity)

        criteria["J1"] = CriterionScore(
            criterion_id="J1",
            name="英語の直訳調（モノ主語・主語の書きすぎ）",
            scope="japanese",
            score=j1_score,
            grade=score_to_grade(j1_score),
            slop_intensity=j1_intensity,
            source="local",
            summary=_summarize_score(j1_score, "主語の省略や文の組み立てが日本語として自然です。", "モノ主語＋『可能にする』構文や代名詞・接続詞の過剰明示があります。"),
            metrics={
                "inanimate_enable_hits": inanim_hits,
                "personal_pronoun_per_1k": ja_res.personal_pronoun_per_1k,
                "initial_connective_ratio": ja_res.initial_connective_ratio,
            },
            findings_count=sum(1 for f in all_findings if f.criterion_id == "J1"),
        )
        criteria["J2"] = CriterionScore(
            criterion_id="J2",
            name="漢字の名詞詰め込みと助詞・文末のクセ",
            scope="japanese",
            score=j2_score,
            grade=score_to_grade(j2_score),
            slop_intensity=j2_intensity,
            source="local",
            summary=_summarize_score(j2_score, "動詞と名詞のバランスや文末の運びが自然です。", "漢字の名詞連打・曖昧な比喩動詞・同じ文末の連続が見られます。"),
            metrics={
                "noun_ratio": ja_res.noun_ratio,
                "sahen_noun_per_1k": ja_res.sahen_noun_per_1k,
                "noun_no_chains": ja_res.noun_no_chain_count,
                "long_kanji_runs": ja_res.long_kanji_compound_count,
                "vague_metaphor_hits": metaphor_hits,
                "redundant_able_hits": redundant_able,
                "max_same_ending_streak": ja_res.max_same_ending_streak,
                "same_ending_pair_ratio": ja_res.same_ending_pair_ratio,
            },
            findings_count=sum(1 for f in all_findings if f.criterion_id == "J2"),
        )
        criteria["J3"] = CriterionScore(
            criterion_id="J3",
            name="敬語と相手との距離感のズレ",
            scope="japanese",
            score=j3_score,
            grade=score_to_grade(j3_score),
            slop_intensity=j3_intensity,
            source="local",
            summary=_summarize_score(
                j3_score,
                "文体の一貫性や表層の敬語バランスに大きな破綻はありません（※微妙な空気感はAI採点・人手確認も推奨）。",
                "敬体・常体の混在や、場面・相手との距離感に合わない敬語表現が見られます。",
            ),
            metrics={
                "polite_ratio": ja_res.polite_ratio,
                "style_mix_detected": ja_res.style_mix_detected,
                "sate_itadaku_hits": sate_hits,
                "effective_genre": effective_genre,
            },
            findings_count=sum(1 for f in all_findings if f.criterion_id == "J3"),
        )

    raw_metrics: dict[str, Any] = {
        "headings_count": len(doc.headings),
        "bullet_items_count": len(doc.bullet_items),
        "numbered_items_count": len(doc.numbered_items),
        "bold_spans_count": len(doc.bold_spans),
        "bold_colon_items_count": doc.bold_colon_items,
        "em_dash_count": doc.em_dash_count,
        "emoji_count": doc.emoji_count,
        "pos_templates": ja_res.pos_templates if ja_res else _extract_en_pos_templates(doc.prose_sentences),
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
        sentence_count=len(doc.prose_sentences),
        paragraph_count=len(doc.prose_paragraphs),
        quality_gate=quality_gate,
        criteria=criteria,
        raw_metrics=raw_metrics,
        findings=all_findings,
    )


def _extract_en_pos_templates(sentences: list[str]) -> list[str]:
    """Lightweight coarse structural signature for English sentences (function words + affix classes)."""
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
