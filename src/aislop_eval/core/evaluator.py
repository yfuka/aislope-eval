"""Single-document native readability evaluator covering L1-L4 and diagnostics."""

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
    JA_L4_SATE_ITADAKU_RE,
    PatternRule,
)
from aislop_eval.core.models import (
    CriterionScore,
    DocumentReport,
    Language,
    SpanFinding,
    score_to_grade,
)
from aislop_eval.core.preprocess import ParsedDocument, parse_document
from aislop_eval.core.yomiyasu_adapter import (
    SEVERITY_WEIGHT,
    YomiyasuLintOutcome,
    run_yomiyasu_lint,
)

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


def score_axis_from_findings(
    findings: list[SpanFinding],
    char_count: int,
) -> tuple[float, float, dict[str, int], float]:
    """Compute (score, intensity, severity_counts, weighted_rate) solely from findings.

    Simple MQM-style error density (single formula for all axes & languages):
      - Severity weights: high=3, warning=2, info=1
      - Length unit: max(char_count / 500, 1.0)
      - weighted_rate = sum(weight) / unit
      - score = max(0.0, 2.0 - 0.1 * weighted_rate)
      - intensity = min(100.0, weighted_rate * 5.0)
    """
    counts: dict[str, int] = {"high": 0, "warning": 0, "info": 0}
    total_weight = 0
    for f in findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1
        total_weight += SEVERITY_WEIGHT[f.severity]
    unit = max(char_count / 500.0, 1.0)
    weighted_rate = round(total_weight / unit, 2)
    intensity = round(min(100.0, weighted_rate * 5.0), 1)
    score = round(max(0.0, 2.0 - 0.1 * weighted_rate), 2)
    return score, intensity, counts, weighted_rate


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


MIN_VALID_DOC_CHARS = 10


def _build_empty_or_truncated_report(
    doc: ParsedDocument,
    *,
    doc_id: str,
) -> DocumentReport:
    """Return a 0.0-scored report when output is empty or truncated (< MIN_VALID_DOC_CHARS)."""
    lang = doc.language
    raw_excerpt = doc.raw_text.strip()[:40] or "(空出力)"
    finding = SpanFinding(
        criterion_id="L1",
        rule_id="empty_or_truncated_output",
        label="空出力・極短文（評価不能）",
        excerpt=raw_excerpt,
        line=1,
        message=(
            f"出力本文が極端に短いか空です（非空白 {doc.char_count} 文字 < {MIN_VALID_DOC_CHARS} 文字）。"
            "思考トークン枯渇・API中断・応答失敗の可能性があります。"
        ),
        suggestion="max_tokens の引き上げや推論トークン制限の見直しを行ってください。",
        severity="high",
    )

    axis_names = (
        {
            "L1": "語句・言葉遣いの明瞭さ",
            "L2": "文構造・リズムの読みやすさ",
            "L3": "つながり・流れ",
            "L4": "簡潔さ",
        }
        if lang == "ja"
        else {
            "L1": "語句・表記の明瞭さ (Lexical Clarity)",
            "L2": "文構造の読みやすさ (Syntactic Clarity)",
            "L3": "つながり・流れ (Cohesion & Flow)",
            "L4": "簡潔さ (Conciseness)",
        }
    )
    criteria: dict[str, CriterionScore] = {}
    for cid in ("L1", "L2", "L3", "L4"):
        criteria[cid] = CriterionScore(
            criterion_id=cid,
            name=axis_names[cid],
            scope="core",
            score=0.0,
            grade="bad",
            slop_intensity=100.0,
            source="local",
            summary="空出力または極短文のため評価不能（0.0点扱い）です。",
            metrics={
                "is_empty_or_truncated": True,
                "char_count": doc.char_count,
                "weighted_rate": 20.0,
                "severity_counts": {"high": 1 if cid == "L1" else 0, "warning": 0, "info": 0},
            },
            findings_count=1 if cid == "L1" else 0,
        )

    diagnostic_signals: dict[str, Any] = {
        "is_empty_or_truncated": True,
        "sentence_length_mean": 0.0,
        "sentence_length_cv": 0.0,
        "paragraph_sent_cv": 0.0,
        "lexical_mattr": 0.0,
        "em_dash_count": doc.em_dash_count,
        "emoji_count": doc.emoji_count,
        "headings_per_1k": 0.0,
        "lists_per_1k": 0.0,
    }
    raw_metrics: dict[str, Any] = {
        "headings_count": len(doc.headings),
        "bullet_items_count": len(doc.bullet_items),
        "numbered_items_count": len(doc.numbered_items),
        "bold_spans_count": len(doc.bold_spans),
        "bold_colon_items_count": doc.bold_colon_items,
        "em_dash_count": doc.em_dash_count,
        "emoji_count": doc.emoji_count,
        "pos_templates": [],
        "first_sentence": doc.prose_sentences[0] if doc.prose_sentences else "",
        "last_sentence": doc.prose_sentences[-1] if doc.prose_sentences else "",
    }
    return DocumentReport(
        doc_id=doc_id,
        language=lang,
        char_count=doc.char_count,
        prose_char_count=doc.prose_char_count,
        word_count=doc.word_count,
        sentence_count=len(doc.all_sentences),
        paragraph_count=len(doc.prose_paragraphs),
        criteria=criteria,
        diagnostic_signals=diagnostic_signals,
        raw_metrics=raw_metrics,
        findings=[finding],
    )


def evaluate_document(
    text: str,
    *,
    doc_id: str = "doc_1",
    language: Language | None = None,
) -> DocumentReport:
    doc = parse_document(text, language)
    lang = doc.language

    if doc.char_count < MIN_VALID_DOC_CHARS:
        return _build_empty_or_truncated_report(doc, doc_id=doc_id)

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
            prose_paragraph_sent_counts=doc.prose_paragraph_sent_counts,
        )
        yomi = run_yomiyasu_lint(doc.raw_text)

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

    # Adjacent and non-adjacent paraphrase redundancy (used in L4 Conciseness).
    # Non-adjacent checks catch AI-style repetition across intro / body / summary sections.
    adj_overlaps: list[float] = []
    min_lemmas = 5
    adj_jacc_thresh = 0.60
    non_adj_jacc_thresh = 0.49
    if lang == "ja" and ja_res:
        lemma_sets = [s for s in ja_res.content_lemmas_per_sent if len(s) >= min_lemmas]
    else:
        lemma_sets = [
            {w.lower() for w in _EN_WORD_RE.findall(s) if w.lower() not in _EN_STOPWORDS and len(w) > 2}
            for s in doc.all_sentences
        ]
        lemma_sets = [s for s in lemma_sets if len(s) >= min_lemmas]

    high_overlap_pairs = 0
    non_adj_overlap_pairs = 0
    for i in range(len(lemma_sets)):
        for j in range(i + 1, len(lemma_sets)):
            union = lemma_sets[i] | lemma_sets[j]
            if not union:
                continue
            jacc = len(lemma_sets[i] & lemma_sets[j]) / len(union)
            if j == i + 1:
                adj_overlaps.append(jacc)
                if jacc >= adj_jacc_thresh:
                    high_overlap_pairs += 1
            elif jacc >= non_adj_jacc_thresh:
                non_adj_overlap_pairs += 1
    mean_adj_overlap = round(statistics.mean(adj_overlaps), 3) if adj_overlaps else 0.0

    if high_overlap_pairs >= 2:
        all_findings.append(
            SpanFinding(
                criterion_id="L4",
                rule_id="adjacent_paraphrase_padding",
                label="隣接文での言い換え反復",
                excerpt=f"隣接文の語彙重複ペア {high_overlap_pairs}箇所",
                line=1,
                message="前後の文で同じキーワードを言い換えて繰り返しており、回りくどく水増しされています。",
                suggestion="重複する抽象説明を1文にまとめ、具体例や数字に絞ります。",
                severity="high" if high_overlap_pairs >= 3 else "warning",
            )
        )
    if non_adj_overlap_pairs >= 2:
        all_findings.append(
            SpanFinding(
                criterion_id="L4",
                rule_id="non_adjacent_redundancy",
                label="文書内での同じ内容の繰り返し（水増し）",
                excerpt=f"離れた文間の高重複ペア {non_adj_overlap_pairs}箇所",
                line=1,
                message="離れた箇所やまとめで同じ内容・語彙を繰り返し述べており、文書全体が冗長になっています。",
                suggestion="重複する説明を1箇所に集約し、繰り返しの言い換えを削ります。",
                severity="high" if non_adj_overlap_pairs >= 3 else "warning",
            )
        )

    list_total = len(doc.bullet_items) + len(doc.numbered_items)
    headings_per_1k = round(len(doc.headings) / norm_1k, 2)
    lists_per_1k = round(list_total / norm_1k, 2)

    criteria: dict[str, CriterionScore] = {}

    if lang == "ja" and ja_res is not None and yomi is not None:
        # Fine-grained deduplication between yomiyasu_lint and local lexicon/ja_nlp:
        # only skip a local match if yomiyasu already reported the same expression on that line.
        yomi_has_ending_rep = yomi.rule_counts.get("sentence_end_repetition", 0) > 0
        yomi_has_bold_label = yomi.rule_counts.get("bold_label_list", 0) > 0

        def _yomi_covered_l1(_rule_id: str, line_no: int, matched: str) -> bool:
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
        # Filter single-hit business buzzwords and wordy cushions so isolated natural usage is not flagged
        buzz_cnt = l1_counts.get("ja_biz_buzzword", 0)
        cushion_cnt = l4_counts.get("ja_biz_wordy_cushion", 0)
        for f in l1_findings:
            if f.rule_id == "ja_biz_buzzword" and buzz_cnt < 2:
                continue
            all_findings.append(f)
        all_findings.extend(l2_findings)
        for f in l4_findings:
            if f.rule_id == "ja_biz_wordy_cushion" and cushion_cnt < 2:
                continue
            all_findings.append(f)

        # ---- L1: 語句・言葉遣いの明瞭さ (Lexical & Wording Clarity) ----
        kanji_thresh = 0.50
        if ja_res.kanji_ratio > kanji_thresh + 0.04 and doc.char_count >= 120:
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
        # Detect mixed English-only vs Japanese headings/bold labels (e.g. 'Context:' + '比較検討')
        en_only_labels = [
            lbl for lbl in (doc.headings + doc.bold_spans)
            if re.match(r"^[A-Za-z][A-Za-z0-9\s\-/:]{2,32}$", lbl.strip())
            and not re.match(r"^[A-Z0-9_\-/:.\s]{2,14}$", lbl.strip())
        ]
        ja_labels = [
            lbl for lbl in (doc.headings + doc.bold_spans)
            if re.search(r"[\u3040-\u30FF\u4E00-\u9FFF]", lbl)
        ]
        mixed_heading_lang = len(en_only_labels) >= 2 and len(ja_labels) >= 2
        if mixed_heading_lang:
            all_findings.append(
                SpanFinding(
                    criterion_id="L1",
                    rule_id="ja_mixed_heading_lang",
                    label="見出し・ラベルの日英混在",
                    excerpt=f"{en_only_labels[0]} / {ja_labels[0]}",
                    line=1,
                    message="同じ日本語文書内で英語見出し・ラベルと日本語見出しが混在しており、視線の移動が煩雑になっています。",
                    suggestion="見出しやセクションラベルの言語を日本語に揃えます。",
                    severity="info",
                )
            )

        # ---- L2: 文構造・リズムの読みやすさ (Syntactic Clarity & Rhythm) ----
        if (
            len(doc.prose_sentences) >= 6
            and sent_len_mean > 0
            and sent_len_cv < 0.24
            and (ja_res.sentence_mora_cv == 0.0 or ja_res.sentence_mora_cv < 0.26)
        ):
            all_findings.append(
                SpanFinding(
                    criterion_id="L2",
                    rule_id="ja_monotonous_rhythm",
                    label="文長・拍数リズムの単調さ",
                    excerpt=f"文長CV {sent_len_cv:.2f} / 拍数CV {ja_res.sentence_mora_cv:.2f}",
                    line=1,
                    message="すべての文がほぼ同じ長さ・拍数で揃いすぎており、単調で平坦な読み心地になっています。",
                    suggestion="結論や要点を短い文で言い切り、背景説明と長短のメリハリを付けます。",
                    severity="warning",
                )
            )

        if doc.prose_char_count >= 200:
            if ja_res.comma_per_100_chars < 1.2:
                all_findings.append(
                    SpanFinding(
                        criterion_id="L2",
                        rule_id="ja_sparse_commas",
                        label="読点不足による息継ぎのしにくさ",
                        excerpt=f"読点密度 {ja_res.comma_per_100_chars:.1f}個/100字",
                        line=1,
                        message="文章全体で読点が極端に少なく、意味の切れ目を取りづらくなっています。",
                        suggestion="条件節や長い修飾の切れ目に適度に読点を入れます。",
                        severity="info",
                    )
                )
            elif ja_res.comma_per_100_chars > 6.2:
                all_findings.append(
                    SpanFinding(
                        criterion_id="L2",
                        rule_id="ja_excess_commas",
                        label="読点過多によるぶつ切りリズム",
                        excerpt=f"読点密度 {ja_res.comma_per_100_chars:.1f}個/100字",
                        line=1,
                        message="読点が多すぎて視線が細かく止まり、かえってテンポが悪くなっています。",
                        suggestion="短い主語や修飾の直後にある不要な読点を整理します。",
                        severity="info",
                    )
                )

        # ---- L3: つながり・流れ (Cohesion & Flow) ----
        if ja_res.initial_connective_ratio > 0.33 and len(doc.all_sentences) >= 4:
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
        if ja_res.topic_jump_ratio > 0.55:
            all_findings.append(
                SpanFinding(
                    criterion_id="L3",
                    rule_id="ja_topic_jump",
                    label="隣接文間の語彙結束性の低さ（話題断絶）",
                    excerpt=f"話題断絶率 {ja_res.topic_jump_ratio * 100:.0f}% ({ja_res.topic_jump_pairs}箇所)",
                    line=1,
                    message="前後の文で共通するキーワードが途切れがちで、話のつながりがブツ切りに感じられます。",
                    suggestion="前文の対象や結果を主語・キーワードとして受けて次の文へつなぎます。",
                    severity="warning",
                )
            )
        if ja_res.para_initial_demonstrative_count >= 2:
            all_findings.append(
                SpanFinding(
                    criterion_id="L3",
                    rule_id="ja_para_initial_demonstrative",
                    label="段落冒頭の孤立指示語",
                    excerpt=f"段落頭の指示語開始 {ja_res.para_initial_demonstrative_count}箇所",
                    line=1,
                    message="新しい段落が『これ・それ・その』で始まっており、前段落の何を指すか一目で分かりにくくなっています。",
                    suggestion="段落の冒頭では具体的な主語や名詞を明示します。",
                    severity="high",
                )
            )
        if ja_res.nominal_ending_ratio > 0.42 and len(doc.all_sentences) >= 8:
            all_findings.append(
                SpanFinding(
                    criterion_id="L3",
                    rule_id="ja_excess_nominal_endings",
                    label="体言止め・箇条書き圧縮の過密",
                    excerpt=f"体言止め比率 {ja_res.nominal_ending_ratio * 100:.0f}%",
                    line=1,
                    message="述語を省いた体言止め・名詞止めが多すぎて、文同士の論理関係が硬く追いにくくなっています。",
                    suggestion="因果や条件を伝えたい箇所は述語まで書き切る自然な文にします。",
                    severity="info",
                )
            )

        if doc.bold_colon_items >= 2 and not yomi_has_bold_label:
            all_findings.append(
                SpanFinding(
                    criterion_id="L3",
                    rule_id="bold_colon_list",
                    label="『太字見出し＋コロン』型箇条書きの多用",
                    excerpt=f"太字ラベル付き箇条書き {doc.bold_colon_items}箇所",
                    line=1,
                    message="流れのある説明を『- **項目名**: 説明』の形に機械的に分断しています。",
                    suggestion="文脈をつないで読ませたい箇所は散文にし、不要な太字ラベルを外します。",
                    severity="warning",
                )
            )

        # ---- L4: 簡潔さ・くどさの排除 (Conciseness) ----
        sate_matches = list(JA_L4_SATE_ITADAKU_RE.finditer(doc.stripped_code_text))
        sate_hits = len(sate_matches)
        if sate_hits >= 2:
            for m in sate_matches[1:5]:
                all_findings.append(
                    SpanFinding(
                        criterion_id="L4",
                        rule_id="ja_sate_itadaku_overuse",
                        label="『〜させていただく』の過剰使用",
                        excerpt=m.group(0),
                        line=doc.line_number_at(m.start()),
                        message="過剰なへりくだり表現が重なり、くどく回りくどいビジネス文章になっています。",
                        suggestion="『〜いたします』『〜します』へ簡潔に直します。",
                        severity="warning",
                    )
                )
        if len(doc.all_sentences) >= 8 and ja_res.novel_lemma_ratio < 0.52:
            all_findings.append(
                SpanFinding(
                    criterion_id="L4",
                    rule_id="ja_low_information_novelty",
                    label="文あたりの新規情報密度の低下（冗長傾向）",
                    excerpt=f"新規語彙率 {ja_res.novel_lemma_ratio * 100:.0f}%",
                    line=1,
                    message="既出の語句・内容の言い換えが多く、文章全体の長さに対して新しい情報の密度が下がっています。",
                    suggestion="重複する説明を整理し、要点と具体情報に引き締めます。",
                    severity="info",
                )
            )

        l1_findings_all = [f for f in all_findings if f.criterion_id == "L1"]
        l2_findings_all = [f for f in all_findings if f.criterion_id == "L2"]
        l3_findings_all = [f for f in all_findings if f.criterion_id == "L3"]
        l4_findings_all = [f for f in all_findings if f.criterion_id == "L4"]

        l1_score, l1_intensity, l1_sevs, l1_rate = score_axis_from_findings(l1_findings_all, doc.char_count)
        l2_score, l2_intensity, l2_sevs, l2_rate = score_axis_from_findings(l2_findings_all, doc.char_count)
        l3_score, l3_intensity, l3_sevs, l3_rate = score_axis_from_findings(l3_findings_all, doc.char_count)
        l4_score, l4_intensity, l4_sevs, l4_rate = score_axis_from_findings(l4_findings_all, doc.char_count)

        criteria["L1"] = CriterionScore(
            criterion_id="L1",
            name="語句・言葉遣いの明瞭さ",
            scope="core",
            score=l1_score,
            grade=score_to_grade(l1_score),
            slop_intensity=l1_intensity,
            source="local",
            summary=_summarize_score(
                l1_score,
                "語句・言葉遣いが直感的に分かり、表記や漢字バランスも自然です。",
                "曖昧な比喩・カタカナ過多・二重敬語・直訳表現・表記揺れなど、語レベルの引っかかりがあります。",
            ),
            metrics={
                "kanji_ratio": ja_res.kanji_ratio,
                "long_kanji_runs": ja_res.long_kanji_compound_count,
                "non_jis_kanji": ja_res.non_jis_kanji_count,
                "orthographic_variants": ja_res.orthographic_variant_count,
                "biz_buzzword_hits": buzz_cnt,
                "double_honorific_hits": l1_counts.get("ja_double_honorific", 0),
                "redundant_en_glosses": ja_res.redundant_en_gloss_count,
                "mixed_heading_lang": mixed_heading_lang,
                "yomiyasu_L1_hits": sum(
                    cnt for r, cnt in yomi.rule_counts.items()
                    if r in ("metaphor_verb", "calque", "translated_term", "slop_vocabulary", "ai_phrase", "thin_evaluation", "katakana_term", "renyo_noun", "bold_not_rendered")
                ),
                "vague_metaphor_hits": l1_counts.get("ja_vague_metaphor", 0) + yomi.rule_counts.get("metaphor_verb", 0),
                "weighted_rate": l1_rate,
                "severity_counts": l1_sevs,
            },
            findings_count=len(l1_findings_all),
        )
        criteria["L2"] = CriterionScore(
            criterion_id="L2",
            name="文構造・リズムの読みやすさ",
            scope="core",
            score=l2_score,
            grade=score_to_grade(l2_score),
            slop_intensity=l2_intensity,
            source="local",
            summary=_summarize_score(
                l2_score,
                "文の長さ・修飾関係・長短のリズムや文体が整っており、読み返さずに理解できます。",
                "過長文・名詞詰め込み・単調なリズム/文末・読点偏り・文体混在など、文構造やリズムの負荷があります。",
            ),
            metrics={
                "max_sentence_chars": ja_res.max_sentence_chars,
                "mean_sentence_chars": ja_res.mean_sentence_chars,
                "overlong_sentences": ja_res.overlong_sentence_count,
                "noun_no_chains": ja_res.noun_no_chain_count,
                "compound_noun_chains": ja_res.compound_noun_chain_count,
                "inanimate_enable_hits": l2_counts.get("ja_inanimate_enable", 0),
                "max_same_ending_streak": ja_res.max_same_ending_streak,
                "sentence_length_cv": sent_len_cv,
                "sentence_mora_cv": ja_res.sentence_mora_cv,
                "comma_per_100_chars": ja_res.comma_per_100_chars,
                "style_mix_detected": ja_res.style_mix_detected,
                "weighted_rate": l2_rate,
                "severity_counts": l2_sevs,
            },
            findings_count=len(l2_findings_all),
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
                "topic_jump_ratio": ja_res.topic_jump_ratio,
                "para_initial_demonstratives": ja_res.para_initial_demonstrative_count,
                "nominal_ending_ratio": ja_res.nominal_ending_ratio,
                "bold_colon_items": doc.bold_colon_items,
                "lists_per_1k": lists_per_1k,
                "weighted_rate": l3_rate,
                "severity_counts": l3_sevs,
            },
            findings_count=len(l3_findings_all),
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
                "sate_itadaku_hits": sate_hits,
                "biz_wordy_cushion_hits": cushion_cnt,
                "high_overlap_pairs": high_overlap_pairs,
                "non_adjacent_redundant_pairs": non_adj_overlap_pairs,
                "novel_lemma_ratio": ja_res.novel_lemma_ratio,
                "adjacent_overlap_mean": mean_adj_overlap,
                "weighted_rate": l4_rate,
                "severity_counts": l4_sevs,
            },
            findings_count=len(l4_findings_all),
        )
    else:
        # ------------------------------------------------------------------
        # English Readability (minimal common L1-L4 layer, same unified rules)
        # ------------------------------------------------------------------
        en_l1_counts, en_l1_findings = _apply_rules(EN_L1_RULES, doc)
        en_l4_counts, en_l4_findings = _apply_rules(EN_L4_RULES, doc)
        all_findings.extend(en_l1_findings)
        all_findings.extend(en_l4_findings)

        en_vocab_hits = en_l1_counts.get("en_excess_vocab", 0)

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

        en_conn = sum(1 for s in doc.all_sentences if _EN_INIT_CONN_RE.match(s))
        en_conn_ratio = round(en_conn / max(len(doc.all_sentences), 1), 3)
        if en_conn_ratio > 0.25 and len(doc.all_sentences) >= 4:
            all_findings.append(
                SpanFinding(
                    criterion_id="L3",
                    rule_id="en_excess_connectives",
                    label="Heavy sentence-initial discourse markers",
                    excerpt=f"{en_conn_ratio * 100:.0f}% of sentences",
                    line=1,
                    message="Frequent formulaic transitions make prose feel mechanical.",
                    suggestion="Connect sentences directly without unnecessary discourse markers.",
                    severity="warning",
                )
            )
        if doc.bold_colon_items >= 2:
            all_findings.append(
                SpanFinding(
                    criterion_id="L3",
                    rule_id="bold_colon_list",
                    label="Repeated bold-label bullet list",
                    excerpt=f"{doc.bold_colon_items} items",
                    line=1,
                    message="Formulaic bold-colon bullets fragment flowing explanations.",
                    suggestion="Use regular prose paragraphs where ideas connect.",
                    severity="warning",
                )
            )

        en_l1_all = [f for f in all_findings if f.criterion_id == "L1"]
        en_l2_all = [f for f in all_findings if f.criterion_id == "L2"]
        en_l3_all = [f for f in all_findings if f.criterion_id == "L3"]
        en_l4_all = [f for f in all_findings if f.criterion_id == "L4"]

        l1_score, l1_intensity, en_l1_sevs, en_l1_rate = score_axis_from_findings(en_l1_all, doc.char_count)
        l2_score, l2_intensity, en_l2_sevs, en_l2_rate = score_axis_from_findings(en_l2_all, doc.char_count)
        l3_score, l3_intensity, en_l3_sevs, en_l3_rate = score_axis_from_findings(en_l3_all, doc.char_count)
        l4_score, l4_intensity, en_l4_sevs, en_l4_rate = score_axis_from_findings(en_l4_all, doc.char_count)

        criteria["L1"] = CriterionScore(
            criterion_id="L1",
            name="語句・表記の明瞭さ (Lexical Clarity)",
            scope="core",
            score=l1_score,
            grade=score_to_grade(l1_score),
            slop_intensity=l1_intensity,
            source="local",
            summary=_summarize_score(l1_score, "Word choice is direct and concrete.", "Abstract or ornate wording reduces clarity."),
            metrics={"bloated_vocab_hits": en_vocab_hits, "weighted_rate": en_l1_rate, "severity_counts": en_l1_sevs},
            findings_count=len(en_l1_all),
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
            metrics={"max_sentence_words": en_max_words, "overlong_sentences": en_overlong, "weighted_rate": en_l2_rate, "severity_counts": en_l2_sevs},
            findings_count=len(en_l2_all),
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
            metrics={"initial_connective_ratio": en_conn_ratio, "bold_colon_items": doc.bold_colon_items, "weighted_rate": en_l3_rate, "severity_counts": en_l3_sevs},
            findings_count=len(en_l3_all),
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
                "weighted_rate": en_l4_rate,
                "severity_counts": en_l4_sevs,
            },
            findings_count=len(en_l4_all),
        )

    diagnostic_signals: dict[str, Any] = {
        "is_empty_or_truncated": False,
        "sentence_length_mean": sent_len_mean,
        "sentence_length_cv": sent_len_cv,
        "paragraph_sent_cv": para_sent_cv,
        "lexical_mattr": mattr,
        "em_dash_count": doc.em_dash_count,
        "emoji_count": doc.emoji_count,
        "headings_per_1k": headings_per_1k,
        "lists_per_1k": lists_per_1k,
    }
    if ja_res is not None:
        diagnostic_signals["sentence_mora_cv"] = ja_res.sentence_mora_cv
        diagnostic_signals["polite_ratio"] = ja_res.polite_ratio
        diagnostic_signals["style_mix_detected"] = ja_res.style_mix_detected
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
        char_count=doc.char_count,
        prose_char_count=doc.prose_char_count,
        word_count=doc.word_count,
        sentence_count=len(doc.all_sentences),
        paragraph_count=len(doc.prose_paragraphs),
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
