"""SudachiPy-based Japanese morphological, structural, and rhythmic analyzer."""

from __future__ import annotations

import re
import statistics
import threading
from dataclasses import dataclass, field
from functools import lru_cache

from sudachipy import Dictionary, SplitMode

from aislop_eval.core.models import SpanFinding

_SMALL_KATAKANA = frozenset("ァィゥェォャュョヮヵヶぁぃぅぇぉゃゅょゎ")
_KATAKANA_MORA_RE = re.compile(r"[\u30A1-\u30F6ー]")
_KANJI_CHAR_RE = re.compile(r"[\u4E00-\u9FFF]")
_KANJI_RUN_RE = re.compile(r"[\u4E00-\u9FFF]{6,}")
_CLAUSE_SPLIT_RE = re.compile(r"[、，,。！？!?]")

_LOGICAL_CONNECTIVES = frozenset(
    {
        "また",
        "さらに",
        "加えて",
        "一方で",
        "一方",
        "しかし",
        "しかしながら",
        "したがって",
        "そのため",
        "つまり",
        "すなわち",
        "なお",
        "ただし",
        "このように",
        "結果として",
    }
)

_PERSONAL_PRONOUNS = frozenset(
    {"私", "わたし", "僕", "ぼく", "あなた", "彼", "彼女", "彼ら", "彼女ら"}
)
_DEMONSTRATIVE_PRONOUNS = frozenset({"これ", "それ", "あれ", "これら", "それら"})
_DEMONSTRATIVE_STARTS = ("これ", "それ", "その", "この", "これら", "それら")
_ADVERSATIVE_MARKERS = frozenset({"が", "けれど", "けれども", "けど", "ものの", "ながら", "のに"})
_KATAKANA_WORD_RE = re.compile(r"[\u30A1-\u30F6][\u30A1-\u30F6ー]{2,}")
# Detects redundant English glosses attached to Japanese labels/prose, e.g. '比較検討 (Alternatives)'
# while ignoring technical acronyms/standards like '(API)', '(HTTP 429)', '(ISO 8601)', '(UTF-8)'.
_REDUNDANT_EN_GLOSS_RE = re.compile(
    r"[\u3040-\u30FF\u4E00-\u9FFF]{2,}\s*[（(]\s*([A-Z][a-z]{3,}(?:\s+[A-Za-z][a-z]{2,}){0,3})\s*[）)]"
)
_EN_HEADING_RE = re.compile(r"^[A-Za-z][A-Za-z0-9\s\-/:]{2,}$")
_JA_CHAR_RE = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]")
_ORTHO_VARIANT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("行う", "行なう"),
    ("できる", "出来る"),
    ("すべて", "全て"),
    ("さらに", "更に"),
    ("および", "及び"),
    ("または", "又は"),
    ("すでに", "既に"),
    ("あらかじめ", "予め"),
    ("ください", "下さい"),
    ("わかる", "分かる"),
    ("なお", "尚"),
    ("ただし", "但し"),
    ("もっとも", "最も"),
    ("たとえば", "例えば"),
    ("それぞれ", "夫々"),
)


_DICT_LOCK = threading.Lock()
_THREAD_LOCAL = threading.local()


@lru_cache(maxsize=1)
def _get_dictionary() -> Dictionary:
    return Dictionary(dict="core")


def get_tokenizer():
    """Return a thread-local SudachiPy tokenizer backed by the shared dictionary."""
    tok = getattr(_THREAD_LOCAL, "tokenizer", None)
    if tok is None:
        with _DICT_LOCK:
            dictionary = _get_dictionary()
        tok = dictionary.tokenizer()
        _THREAD_LOCAL.tokenizer = tok
    return tok


def count_morae(katakana_reading: str) -> int:
    morae = 0
    for ch in katakana_reading:
        if ch in _SMALL_KATAKANA:
            continue
        if _KATAKANA_MORA_RE.match(ch):
            morae += 1
    return morae


@dataclass
class JapaneseAnalysisResult:
    token_count: int = 0
    content_word_count: int = 0
    noun_ratio: float = 0.0
    kanji_ratio: float = 0.0
    sahen_noun_per_1k: float = 0.0
    noun_no_chain_count: int = 0
    compound_noun_chain_count: int = 0
    long_kanji_compound_count: int = 0
    non_jis_kanji_count: int = 0
    orthographic_variant_count: int = 0
    redundant_en_gloss_count: int = 0
    max_sentence_chars: int = 0
    mean_sentence_chars: float = 0.0
    semi_overlong_sentence_ratio: float = 0.0
    overlong_sentence_count: int = 0
    severe_overlong_sentence_count: int = 0
    no_comma_long_clause_count: int = 0
    adversative_chain_count: int = 0
    nominal_ending_ratio: float = 0.0
    novel_lemma_ratio: float = 1.0
    pronoun_per_1k: float = 0.0
    personal_pronoun_per_1k: float = 0.0
    demonstrative_per_1k: float = 0.0
    initial_demonstrative_ratio: float = 0.0
    initial_connective_ratio: float = 0.0
    topic_jump_ratio: float = 0.0
    topic_jump_pairs: int = 0
    para_initial_demonstrative_count: int = 0
    sentence_mora_counts: list[int] = field(default_factory=list)
    sentence_mora_mean: float = 0.0
    sentence_mora_cv: float = 0.0
    sentence_endings: list[str] = field(default_factory=list)
    max_same_ending_streak: int = 0
    same_ending_pair_ratio: float = 0.0
    polite_ratio: float = 0.0
    plain_ratio: float = 0.0
    style_mix_detected: bool = False
    doubled_particle_count: int = 0
    comma_per_100_chars: float = 0.0
    pos_templates: list[str] = field(default_factory=list)
    content_lemmas_per_sent: list[set[str]] = field(default_factory=list)
    findings: list[SpanFinding] = field(default_factory=list)


def _classify_sentence_ending(morphemes: list) -> tuple[str, str]:
    meaningful = [
        m for m in morphemes if m.part_of_speech()[0] not in ("補助記号", "記号", "空白")
    ]
    if not meaningful:
        return ("other", "other")

    tail = meaningful[-3:]
    surfaces = "".join(m.surface() for m in tail)
    last = meaningful[-1]
    last_pos = last.part_of_speech()[0]
    last_norm = last.normalized_form()
    last_surf = last.surface()

    if any(
        surfaces.endswith(sfx)
        for sfx in (
            "ます",
            "ました",
            "ません",
            "ましょう",
            "です",
            "でした",
            "でしょう",
            "ございます",
            "ございました",
            "ございません",
            "ください",
            "下さい",
            "くださいませ",
            "でしょうか",
            "ですか",
            "ますか",
            "ませんか",
            "でしたか",
            "ましたか",
        )
    ):
        if surfaces.endswith(("ください", "下さい", "くださいませ")):
            return ("〜ください", "polite")
        if surfaces.endswith(("ですか", "ますか", "ませんか", "でしょうか", "でしたか", "ましたか")):
            return ("丁寧疑問", "polite")
        if surfaces.endswith("できます") or surfaces.endswith("可能です"):
            return ("可能・できます系", "polite")
        if surfaces.endswith("られます") or surfaces.endswith("われます"):
            return ("受身・推量ます系", "polite")
        if surfaces.endswith("ました") or surfaces.endswith("でした"):
            return ("過去(ました/でした)", "polite")
        if surfaces.endswith("ます"):
            return ("〜ます", "polite")
        if surfaces.endswith("です"):
            return ("〜です", "polite")
        return ("丁寧その他", "polite")

    if surfaces.endswith("である") or surfaces.endswith("であった"):
        return ("〜である", "plain")
    if surfaces.endswith(("ている", "ており", "てある")):
        return ("〜ている", "plain")
    if surfaces.endswith(("できる", "可能だ")):
        return ("〜できる", "plain")
    if surfaces.endswith("する"):
        return ("〜する", "plain")
    if last_surf == "だ" or last_norm == "だ":
        return ("〜だ", "plain")
    if last_surf == "た" or last_norm == "た":
        return ("〜た", "plain")
    if last_pos in ("動詞", "形容詞", "助動詞"):
        # Distinct native predicates (防ぐ/保つ/返す/ある etc.) are not monotonous repetitions.
        return ("常体一般", "plain")
    if last_pos == "名詞":
        return ("体言止め", "other")
    return ("その他", "other")


def analyze_japanese_prose(
    prose_sentences: list[str],
    stripped_code_text: str,
    char_count: int,
    line_lookup_fn,
    *,
    all_sentences: list[str] | None = None,
    prose_paragraph_sent_counts: list[int] | None = None,
) -> JapaneseAnalysisResult:
    tokenizer = get_tokenizer()
    scale_1k = max(char_count, 1) / 1000.0
    structural_sentences = all_sentences if all_sentences is not None else prose_sentences

    total_tokens = 0
    noun_count = 0
    verb_adj_count = 0
    sahen_nominal_count = 0
    personal_pronoun_count = 0
    demo_pronoun_count = 0
    initial_connective_sents = 0
    initial_demo_sents = 0
    doubled_particle_count = 0
    noun_no_chain_count = 0
    compound_noun_chain_count = 0
    max_sentence_chars = 0
    sent_char_lens: list[int] = []
    semi_overlong_count = 0
    overlong_sentence_count = 0
    severe_overlong_sentence_count = 0
    no_comma_long_clause_count = 0
    adversative_chain_count = 0

    mora_counts: list[int] = []
    endings: list[str] = []
    all_endings: list[str] = []
    polite_count = 0
    plain_count = 0
    pos_templates: list[str] = []
    content_lemmas_per_sent: list[set[str]] = []
    findings: list[SpanFinding] = []

    body_non_ws = re.sub(r"\s+", "", stripped_code_text)
    kanji_chars = len(_KANJI_CHAR_RE.findall(body_non_ws))
    kanji_ratio = round(kanji_chars / len(body_non_ws), 3) if body_non_ws else 0.0

    kanji_matches = list(_KANJI_RUN_RE.finditer(stripped_code_text))
    long_kanji_count = len(kanji_matches)
    for m in kanji_matches[:3]:
        findings.append(
            SpanFinding(
                criterion_id="L1",
                rule_id="ja_long_kanji_run",
                label="長い漢字の連続 (6字以上)",
                excerpt=m.group(0),
                line=line_lookup_fn(m.start()),
                message=f"漢字が{len(m.group(0))}文字連続しており、一目で意味を取りにくくなっています。",
                suggestion="ひらがなや動詞を交えて視認性を高めます。",
                severity="info",
            )
        )

    # Non-JIS (CP932 unencodable) kanji detector: catches simplified Chinese / mojibake chars (e.g. 忇)
    non_jis_hits: list[tuple[str, int]] = []
    seen_non_jis: set[str] = set()
    for m in _KANJI_CHAR_RE.finditer(stripped_code_text):
        ch = m.group(0)
        try:
            ch.encode("cp932")
        except UnicodeEncodeError:
            non_jis_hits.append((ch, m.start()))
            if ch not in seen_non_jis and len(seen_non_jis) < 3:
                seen_non_jis.add(ch)
                ctx_start = max(0, m.start() - 6)
                ctx_end = min(len(stripped_code_text), m.end() + 6)
                findings.append(
                    SpanFinding(
                        criterion_id="L1",
                        rule_id="ja_non_jis_kanji",
                        label="非標準漢字・簡体字の混入",
                        excerpt=stripped_code_text[ctx_start:ctx_end].strip(),
                        line=line_lookup_fn(m.start()),
                        message=f"日本語標準外（非JIS）の漢字『{ch}』が混入しており、誤字・文字化けとして引っかかります。",
                        suggestion="標準的な日本語漢字（常用漢字・JIS第1/第2水準）へ修正します。",
                        severity="high",
                    )
                )
    non_jis_kanji_count = len(non_jis_hits)

    # Intra-document orthographic variant detector (katakana trailing 'ー' pairs + kana/kanji pairs)
    variant_pairs: list[str] = []
    kata_words = set(_KATAKANA_WORD_RE.findall(stripped_code_text))
    for w in sorted(kata_words):
        if w.endswith("ー") and len(w) >= 4 and w[:-1] in kata_words:
            variant_pairs.append(f"{w[:-1]} / {w}")
    for group in _ORTHO_VARIANT_GROUPS:
        present = [form for form in group if form in stripped_code_text]
        if len(present) >= 2:
            variant_pairs.append(" / ".join(present))
    orthographic_variant_count = len(variant_pairs)
    for pair_str in variant_pairs[:3]:
        findings.append(
            SpanFinding(
                criterion_id="L1",
                rule_id="ja_orthographic_variant",
                label="同一文書内の表記揺れ",
                excerpt=pair_str,
                line=1,
                message=f"1つの文書内で『{pair_str}』のように表記が揺れています。",
                suggestion="技術文書では同じ語の表記をどちらかに統一します。",
                severity="warning",
            )
        )

    # Redundant English gloss detector (e.g., '比較検討 (Alternatives)', 'トレードオフ (Consequences)')
    en_gloss_matches = list(_REDUNDANT_EN_GLOSS_RE.finditer(stripped_code_text))
    redundant_en_gloss_count = len(en_gloss_matches)
    if redundant_en_gloss_count >= 2:
        for gm in en_gloss_matches[:3]:
            findings.append(
                SpanFinding(
                    criterion_id="L1",
                    rule_id="ja_redundant_en_gloss",
                    label="不要な英語カッコ併記",
                    excerpt=gm.group(0).strip(),
                    line=line_lookup_fn(gm.start()),
                    message="日本語で十分意味が通じる語に一般的な英訳がカッコ併記され、視認性が煩雑になっています。",
                    suggestion="固有の規格名・API名・略語以外は日本語表記だけに絞ります。",
                    severity="info",
                )
            )

    prose_set_counts: dict[str, int] = {}
    for ps in prose_sentences:
        prose_set_counts[ps] = prose_set_counts.get(ps, 0) + 1

    search_cursor = 0
    for sent in structural_sentences:
        sent_pos = stripped_code_text.find(sent[: min(12, len(sent))], search_cursor)
        if sent_pos >= 0:
            search_cursor = sent_pos + 1
            sent_line = line_lookup_fn(sent_pos)
        else:
            sent_line = 1

        compact_sent = re.sub(r"\s+", "", sent)
        sent_len = len(compact_sent)
        if sent_len > 0:
            sent_char_lens.append(sent_len)
        if sent_len > max_sentence_chars:
            max_sentence_chars = sent_len
        if 75 <= sent_len < 100:
            semi_overlong_count += 1

        if sent_len >= 130:
            severe_overlong_sentence_count += 1
            overlong_sentence_count += 1
            if len([f for f in findings if f.rule_id == "ja_overlong_sentence"]) < 3:
                findings.append(
                    SpanFinding(
                        criterion_id="L2",
                        rule_id="ja_overlong_sentence",
                        label="長すぎる1文 (130字以上)",
                        excerpt=(compact_sent[:48] + "…") if len(compact_sent) > 48 else compact_sent,
                        line=sent_line,
                        message=f"1文が{sent_len}字あり、主述や修飾関係を保ったまま一読で理解するのが難しくなっています。",
                        suggestion="1文1メッセージを目安に2文以上に分けます。",
                        severity="high",
                    )
                )
        elif sent_len >= 100:
            overlong_sentence_count += 1
            if len([f for f in findings if f.rule_id == "ja_overlong_sentence"]) < 3:
                findings.append(
                    SpanFinding(
                        criterion_id="L2",
                        rule_id="ja_overlong_sentence",
                        label="長めの1文 (100字以上)",
                        excerpt=(compact_sent[:48] + "…") if len(compact_sent) > 48 else compact_sent,
                        line=sent_line,
                        message=f"1文が{sent_len}字と長く、読み手の記憶負荷が上がっています。",
                        suggestion="接続助詞の切れ目などで文を分けるか、修飾を整理します。",
                        severity="warning",
                    )
                )

        # Check clauses with 65+ characters and no comma
        for clause in _CLAUSE_SPLIT_RE.split(compact_sent):
            if len(clause) >= 65:
                no_comma_long_clause_count += 1
                if len([f for f in findings if f.rule_id == "ja_no_comma_long_clause"]) < 3:
                    findings.append(
                        SpanFinding(
                            criterion_id="L2",
                            rule_id="ja_no_comma_long_clause",
                            label="読点なしで長すぎる節 (65字以上)",
                            excerpt=(clause[:48] + "…") if len(clause) > 48 else clause,
                            line=sent_line,
                            message=f"読点なしで{len(clause)}字続いており、係り受けの切れ目が見えにくくなっています。",
                            suggestion="意味のまとまりごとに読点を入れるか、文を分けます。",
                            severity="warning",
                        )
                    )
                break

        morphemes = list(tokenizer.tokenize(sent, SplitMode.B))
        if not morphemes:
            continue

        sent_morae = 0
        sent_pos_seq: list[str] = []
        sent_lemmas: set[str] = set()

        first_meaningful = next(
            (m for m in morphemes if m.part_of_speech()[0] not in ("補助記号", "空白", "記号")),
            None,
        )
        if first_meaningful is not None:
            first_surf = first_meaningful.surface()
            first_pos = first_meaningful.part_of_speech()[0]
            if first_pos == "接続詞" or first_surf in _LOGICAL_CONNECTIVES:
                initial_connective_sents += 1
            if first_surf in _DEMONSTRATIVE_PRONOUNS or compact_sent.startswith(_DEMONSTRATIVE_STARTS):
                initial_demo_sents += 1

        clause_particles: list[str] = []
        no_chain_words: list[str] = []
        expecting_no = False
        compound_nouns: list[str] = []
        adversative_hits_in_sent = 0

        for idx, m in enumerate(morphemes):
            pos = m.part_of_speech()
            pos0, pos1, pos2 = pos[0], pos[1], pos[2]
            surf = m.surface()
            norm = m.normalized_form()
            reading = m.reading_form()

            if pos0 not in ("補助記号", "空白"):
                total_tokens += 1
                sent_pos_seq.append(pos0)

            sent_morae += count_morae(reading if reading and reading != "*" else surf)

            if pos0 == "名詞":
                noun_count += 1
                sent_lemmas.add(norm)
                if "サ変" in pos2:
                    next_norm = (
                        morphemes[idx + 1].normalized_form() if idx + 1 < len(morphemes) else ""
                    )
                    if next_norm not in ("為る", "する", "出来る", "できる"):
                        sahen_nominal_count += 1
            elif pos0 in ("動詞", "形容詞", "形状詞"):
                if pos1 != "非自立可能":
                    verb_adj_count += 1
                    sent_lemmas.add(norm)
            elif pos0 == "代名詞":
                if norm in _PERSONAL_PRONOUNS or surf in _PERSONAL_PRONOUNS:
                    personal_pronoun_count += 1
                elif norm in _DEMONSTRATIVE_PRONOUNS or surf in _DEMONSTRATIVE_PRONOUNS:
                    demo_pronoun_count += 1

            # Compound noun consecutive chain (5+ noun/suffix morphemes without particles)
            if pos0 in ("名詞", "接尾辞", "接頭辞") and pos1 != "数詞":
                compound_nouns.append(surf)
            else:
                if len(compound_nouns) >= 5 and len("".join(compound_nouns)) >= 8:
                    compound_noun_chain_count += 1
                    if len([f for f in findings if f.rule_id == "ja_compound_noun_chain"]) < 3:
                        findings.append(
                            SpanFinding(
                                criterion_id="L2",
                                rule_id="ja_compound_noun_chain",
                                label="複合名詞の詰め込み (5語以上連続)",
                                excerpt="".join(compound_nouns),
                                line=sent_line,
                                message="名詞が助詞や動詞を挟まず連続しており、意味の区切りを読み解きにくくなっています。",
                                suggestion="『〜するときの〜を確認する』のように動詞でほぐします。",
                                severity="warning",
                            )
                        )
                compound_nouns = []

            # 名詞＋の 3-chain detector
            if pos0 in ("名詞", "接尾辞") and not expecting_no:
                if no_chain_words:
                    no_chain_words.append(surf)
                else:
                    no_chain_words = [surf]
                expecting_no = True
            elif pos0 == "名詞" and expecting_no and no_chain_words:
                no_chain_words[-1] += surf
            elif pos0 == "助詞" and surf == "の" and expecting_no:
                expecting_no = False
            else:
                if len(no_chain_words) >= 3:
                    noun_no_chain_count += 1
                    if len([f for f in findings if f.rule_id == "ja_noun_no_chain"]) < 3:
                        chain_str = "の".join(no_chain_words)
                        findings.append(
                            SpanFinding(
                                criterion_id="L2",
                                rule_id="ja_noun_no_chain",
                                label="『名詞＋の』の3連以上の詰め込み",
                                excerpt=chain_str,
                                line=sent_line,
                                message="名詞が『の』で3つ以上連結されており、構文の修飾関係が重くなっています。",
                                suggestion="途中の名詞を動詞（『〜を改善して…』など）にほどきます。",
                                severity="warning",
                            )
                        )
                no_chain_words = []
                expecting_no = False

            # Adversative conjunctive particle tracking (〜が、〜が、)
            if pos0 == "助詞" and pos1 == "接続助詞" and surf in _ADVERSATIVE_MARKERS:
                adversative_hits_in_sent += 1

            if surf in ("、", "，", ","):
                clause_particles = []
            elif pos0 == "助詞" and pos1 == "格助詞" and surf in ("が", "を", "に", "で"):
                clause_particles.append(surf)

        if len(compound_nouns) >= 5 and len("".join(compound_nouns)) >= 8:
            compound_noun_chain_count += 1
        if len(no_chain_words) >= 3:
            noun_no_chain_count += 1

        if adversative_hits_in_sent >= 2:
            adversative_chain_count += 1
            if len([f for f in findings if f.rule_id == "ja_adversative_chain"]) < 3:
                findings.append(
                    SpanFinding(
                        criterion_id="L2",
                        rule_id="ja_adversative_chain",
                        label="逆接『〜が、〜が、』の連続",
                        excerpt=(compact_sent[:48] + "…") if len(compact_sent) > 48 else compact_sent,
                        line=sent_line,
                        message="1文の中に逆接の接続助詞が複数回出ており、主張の向きが追いにくくなっています。",
                        suggestion="文を2つに分けるか、逆接の役割を1箇所に絞ります。",
                        severity="warning",
                    )
                )

        for p in ("が", "を", "に"):
            if clause_particles.count(p) >= 3:
                doubled_particle_count += 1
                if len([f for f in findings if f.rule_id == "ja_doubled_particle"]) < 3:
                    findings.append(
                        SpanFinding(
                            criterion_id="L2",
                            rule_id="ja_doubled_particle",
                            label=f"同じ格助詞『{p}』の連続",
                            excerpt=(compact_sent[:48] + "…") if len(compact_sent) > 48 else compact_sent,
                            line=sent_line,
                            message=f"1節の中に格助詞『{p}』が3回以上重なり、係り受けが分かりにくくなっています。",
                            suggestion="文を分けるか、語順や言い回しを変えて助詞の重複を減らします。",
                            severity="warning",
                        )
                    )

        # Rhythm & ending statistics use prose sentences when available
        is_prose = prose_set_counts.get(sent, 0) > 0
        ending_sig, style = _classify_sentence_ending(morphemes)
        all_endings.append(ending_sig)
        if is_prose:
            prose_set_counts[sent] -= 1
            mora_counts.append(sent_morae)
            endings.append(ending_sig)
            if style == "polite":
                polite_count += 1
            elif style == "plain":
                plain_count += 1
        elif not prose_sentences:
            if style == "polite":
                polite_count += 1
            elif style == "plain":
                plain_count += 1

        pos_templates.append("-".join(sent_pos_seq[:12]))
        content_lemmas_per_sent.append(sent_lemmas)

    mora_mean = round(statistics.mean(mora_counts), 2) if mora_counts else 0.0
    mora_cv = (
        round(statistics.stdev(mora_counts) / mora_mean, 3)
        if len(mora_counts) >= 3 and mora_mean > 0
        else 0.0
    )

    _NON_MONOTONOUS_ENDINGS = ("その他", "常体一般", "体言止め")
    max_streak = 0
    max_streak_sig = ""
    cur_streak = 0
    prev_sig = ""
    same_pairs = 0
    for sig in endings:
        if sig in _NON_MONOTONOUS_ENDINGS:
            cur_streak = 0
            prev_sig = ""
            continue
        if sig == prev_sig:
            cur_streak += 1
            same_pairs += 1
        else:
            cur_streak = 1
            prev_sig = sig
        if cur_streak > max_streak:
            max_streak = cur_streak
            max_streak_sig = sig

    if max_streak >= 4:
        findings.append(
            SpanFinding(
                criterion_id="L2",
                rule_id="ja_same_ending_streak",
                label="同じ文末パターンの連続",
                excerpt=f"同一文末（{max_streak_sig}）が最大{max_streak}文連続",
                line=1,
                message=f"同じ文末の形（{max_streak_sig}）が{max_streak}回連続しており、単調で読み進めにくくなっています。",
                suggestion="述語の表現を変えたり複文へつないだりして単調さを避けます。",
                severity="warning",
            )
        )

    same_ending_pair_ratio = (
        round(same_pairs / (len(endings) - 1), 3) if len(endings) >= 2 else 0.0
    )

    styled_total = polite_count + plain_count
    polite_ratio = round(polite_count / styled_total, 3) if styled_total > 0 else 0.0
    plain_ratio = round(plain_count / styled_total, 3) if styled_total > 0 else 0.0
    style_mix = styled_total >= 4 and 0.15 <= polite_ratio <= 0.85

    if style_mix:
        findings.append(
            SpanFinding(
                criterion_id="L2",
                rule_id="ja_style_mix",
                label="敬体（です・ます）と常体（だ・である）の混在",
                excerpt=f"丁寧語 {polite_count}文 / 常体 {plain_count}文",
                line=1,
                message="1つの文章の散文内で『です・ます調』と『だ・である調』が混ざっており、読み心地に引っかかりが生じています。",
                suggestion="文書全体で敬体または常体のどちらかに文体を統一します。",
                severity="warning",
            )
        )

    content_total = noun_count + verb_adj_count
    noun_ratio = round(noun_count / content_total, 3) if content_total > 0 else 0.0
    # Compute comma density on prose text so headings/bullets do not dilute the denominator.
    prose_joined = "".join(prose_sentences)
    prose_non_ws_len = len(re.sub(r"\s+", "", prose_joined))
    if prose_non_ws_len > 0:
        comma_count = prose_joined.count("、") + prose_joined.count("，")
        comma_denom = prose_non_ws_len
    else:
        comma_count = stripped_code_text.count("、") + stripped_code_text.count("，")
        comma_denom = max(char_count, 1)
    sent_denom = max(len(structural_sentences), 1)

    # Coh-Metrix-style adjacent topic continuity within prose paragraphs (or all sentences fallback)
    prose_lemma_sets: list[set[str]] = []
    if prose_sentences:
        for ps in prose_sentences:
            lems: set[str] = set()
            for m in tokenizer.tokenize(ps, SplitMode.B):
                if m.part_of_speech()[0] in ("名詞", "動詞", "形容詞", "形状詞"):
                    lems.add(m.normalized_form())
            prose_lemma_sets.append(lems)

    adj_total_pairs = 0
    adj_jump_pairs = 0
    para_init_demo = 0
    if prose_paragraph_sent_counts and sum(prose_paragraph_sent_counts) == len(prose_lemma_sets):
        offset = 0
        for p_idx, cnt in enumerate(prose_paragraph_sent_counts):
            if p_idx >= 1 and offset < len(prose_sentences):
                p_first = re.sub(r"\s+", "", prose_sentences[offset])
                if p_first.startswith(_DEMONSTRATIVE_STARTS):
                    para_init_demo += 1
            for j in range(offset, offset + cnt - 1):
                a, b = prose_lemma_sets[j], prose_lemma_sets[j + 1]
                if len(a) >= 2 and len(b) >= 2:
                    adj_total_pairs += 1
                    if not (a & b):
                        adj_jump_pairs += 1
            offset += cnt
    elif len(content_lemmas_per_sent) >= 4:
        for j in range(len(content_lemmas_per_sent) - 1):
            a, b = content_lemmas_per_sent[j], content_lemmas_per_sent[j + 1]
            if len(a) >= 2 and len(b) >= 2:
                adj_total_pairs += 1
                if not (a & b):
                    adj_jump_pairs += 1

    topic_jump_ratio = round(adj_jump_pairs / adj_total_pairs, 3) if adj_total_pairs >= 3 else 0.0

    # Continuous information novelty rate across sentences (detects verbose restatement padding)
    seen_lemmas: set[str] = set()
    novel_rates: list[float] = []
    for s_idx, s_lems in enumerate(content_lemmas_per_sent):
        if len(s_lems) < 3:
            seen_lemmas.update(s_lems)
            continue
        if s_idx >= 1:
            novel = len(s_lems - seen_lemmas) / len(s_lems)
            novel_rates.append(novel)
        seen_lemmas.update(s_lems)
    novel_lemma_ratio = round(statistics.mean(novel_rates), 3) if len(novel_rates) >= 5 else 1.0

    mean_sentence_chars = round(statistics.mean(sent_char_lens), 1) if sent_char_lens else 0.0
    semi_overlong_ratio = round(semi_overlong_count / max(len(sent_char_lens), 1), 3)
    nominal_ending_ratio = round(
        sum(1 for e in all_endings if e == "体言止め") / max(len(all_endings), 1), 3
    )

    return JapaneseAnalysisResult(
        token_count=total_tokens,
        content_word_count=content_total,
        noun_ratio=noun_ratio,
        kanji_ratio=kanji_ratio,
        sahen_noun_per_1k=round(sahen_nominal_count / scale_1k, 2),
        noun_no_chain_count=noun_no_chain_count,
        compound_noun_chain_count=compound_noun_chain_count,
        long_kanji_compound_count=long_kanji_count,
        non_jis_kanji_count=non_jis_kanji_count,
        orthographic_variant_count=orthographic_variant_count,
        redundant_en_gloss_count=redundant_en_gloss_count,
        max_sentence_chars=max_sentence_chars,
        mean_sentence_chars=mean_sentence_chars,
        semi_overlong_sentence_ratio=semi_overlong_ratio,
        overlong_sentence_count=overlong_sentence_count,
        severe_overlong_sentence_count=severe_overlong_sentence_count,
        no_comma_long_clause_count=no_comma_long_clause_count,
        adversative_chain_count=adversative_chain_count,
        nominal_ending_ratio=nominal_ending_ratio,
        novel_lemma_ratio=novel_lemma_ratio,
        pronoun_per_1k=round((personal_pronoun_count + demo_pronoun_count) / scale_1k, 2),
        personal_pronoun_per_1k=round(personal_pronoun_count / scale_1k, 2),
        demonstrative_per_1k=round(demo_pronoun_count / scale_1k, 2),
        initial_demonstrative_ratio=round(initial_demo_sents / sent_denom, 3),
        initial_connective_ratio=round(initial_connective_sents / sent_denom, 3),
        topic_jump_ratio=topic_jump_ratio,
        topic_jump_pairs=adj_jump_pairs,
        para_initial_demonstrative_count=para_init_demo,
        sentence_mora_counts=mora_counts,
        sentence_mora_mean=mora_mean,
        sentence_mora_cv=mora_cv,
        sentence_endings=endings,
        max_same_ending_streak=max_streak,
        same_ending_pair_ratio=same_ending_pair_ratio,
        polite_ratio=polite_ratio,
        plain_ratio=plain_ratio,
        style_mix_detected=style_mix,
        doubled_particle_count=doubled_particle_count,
        comma_per_100_chars=round(comma_count / max(comma_denom, 1) * 100.0, 2),
        pos_templates=pos_templates,
        content_lemmas_per_sent=content_lemmas_per_sent,
        findings=findings,
    )
