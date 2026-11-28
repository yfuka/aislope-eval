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
    max_sentence_chars: int = 0
    overlong_sentence_count: int = 0
    severe_overlong_sentence_count: int = 0
    no_comma_long_clause_count: int = 0
    adversative_chain_count: int = 0
    pronoun_per_1k: float = 0.0
    personal_pronoun_per_1k: float = 0.0
    demonstrative_per_1k: float = 0.0
    initial_demonstrative_ratio: float = 0.0
    initial_connective_ratio: float = 0.0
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
        for sfx in ("ます", "ました", "ません", "ましょう", "です", "でした", "でしょう", "ございます")
    ):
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
    if last_surf in ("だ", "た") or last_pos in ("動詞", "形容詞", "助動詞"):
        if last_norm in ("だ", "た"):
            return (f"常体({last_surf})", "plain")
        return (f"常体({last_pos})", "plain")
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
    overlong_sentence_count = 0
    severe_overlong_sentence_count = 0
    no_comma_long_clause_count = 0
    adversative_chain_count = 0

    mora_counts: list[int] = []
    endings: list[str] = []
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
        if sent_len > max_sentence_chars:
            max_sentence_chars = sent_len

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
        if is_prose:
            prose_set_counts[sent] -= 1
            mora_counts.append(sent_morae)
            ending_sig, style = _classify_sentence_ending(morphemes)
            endings.append(ending_sig)
            if style == "polite":
                polite_count += 1
            elif style == "plain":
                plain_count += 1
        else:
            _, style = _classify_sentence_ending(morphemes)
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

    max_streak = 1 if endings else 0
    cur_streak = 1
    same_pairs = 0
    for i in range(1, len(endings)):
        if endings[i] == endings[i - 1] and endings[i] != "その他":
            cur_streak += 1
            same_pairs += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 1

    if max_streak >= 4:
        findings.append(
            SpanFinding(
                criterion_id="L2",
                rule_id="ja_same_ending_streak",
                label="同じ文末パターンの連続",
                excerpt=f"同一文末（{endings[0] if endings else ''}等）が最大{max_streak}文連続",
                line=1,
                message=f"同じ文末の形が{max_streak}回連続しており、単調で読み進めにくくなっています。",
                suggestion="動詞止め・過去形や複文への結合を適度に混ぜます。",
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
                criterion_id="P1",
                rule_id="ja_style_mix",
                label="敬体（です・ます）と常体（だ・である）の混在",
                excerpt=f"丁寧語 {polite_count}文 / 常体 {plain_count}文",
                line=1,
                message="1つの文章内で『です・ます調』と『だ・である調』が不自然に混ざっています。",
                suggestion="読者と媒体に合わせて文体をどちらかに統一します。",
                severity="warning",
            )
        )

    content_total = noun_count + verb_adj_count
    noun_ratio = round(noun_count / content_total, 3) if content_total > 0 else 0.0
    comma_count = stripped_code_text.count("、") + stripped_code_text.count("，")
    sent_denom = max(len(structural_sentences), 1)

    return JapaneseAnalysisResult(
        token_count=total_tokens,
        content_word_count=content_total,
        noun_ratio=noun_ratio,
        kanji_ratio=kanji_ratio,
        sahen_noun_per_1k=round(sahen_nominal_count / scale_1k, 2),
        noun_no_chain_count=noun_no_chain_count,
        compound_noun_chain_count=compound_noun_chain_count,
        long_kanji_compound_count=long_kanji_count,
        max_sentence_chars=max_sentence_chars,
        overlong_sentence_count=overlong_sentence_count,
        severe_overlong_sentence_count=severe_overlong_sentence_count,
        no_comma_long_clause_count=no_comma_long_clause_count,
        adversative_chain_count=adversative_chain_count,
        pronoun_per_1k=round((personal_pronoun_count + demo_pronoun_count) / scale_1k, 2),
        personal_pronoun_per_1k=round(personal_pronoun_count / scale_1k, 2),
        demonstrative_per_1k=round(demo_pronoun_count / scale_1k, 2),
        initial_demonstrative_ratio=round(initial_demo_sents / sent_denom, 3),
        initial_connective_ratio=round(initial_connective_sents / sent_denom, 3),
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
        comma_per_100_chars=round(comma_count / max(char_count, 1) * 100.0, 2),
        pos_templates=pos_templates,
        content_lemmas_per_sent=content_lemmas_per_sent,
        findings=findings,
    )
