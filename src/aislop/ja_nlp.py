"""SudachiPy-based Japanese morphological, rhythmic (mora), and syntactic analyzer."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from functools import lru_cache

from sudachipy import Dictionary, SplitMode

from aislop.models import SpanFinding

# Small combining katakana do NOT count as an independent mora (e.g., キャ = 1 mora, シャ = 1 mora)
_SMALL_KATAKANA = frozenset("ァィゥェォャュョヮヵヶぁぃぅぇぉゃゅょゎ")
_KATAKANA_MORA_RE = re.compile(r"[\u30A1-\u30F6ー]")
_KANJI_RUN_RE = re.compile(r"[\u4E00-\u9FFF]{6,}")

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


@lru_cache(maxsize=1)
def get_tokenizer():
    """Return a cached Sudachi tokenizer instance (core dictionary)."""
    return Dictionary(dict="core").tokenizer()


def count_morae(katakana_reading: str) -> int:
    """Count Japanese phonological morae from a Katakana reading string."""
    morae = 0
    for ch in katakana_reading:
        if ch in _SMALL_KATAKANA:
            continue
        if _KATAKANA_MORA_RE.match(ch):
            morae += 1
    return morae


@dataclass
class JapaneseAnalysisResult:
    """Detailed morphological and rhythmic metrics for a Japanese document."""

    token_count: int = 0
    content_word_count: int = 0
    noun_ratio: float = 0.0
    sahen_noun_per_1k: float = 0.0
    noun_no_chain_count: int = 0
    long_kanji_compound_count: int = 0
    pronoun_per_1k: float = 0.0
    personal_pronoun_per_1k: float = 0.0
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
    """Return (ending_signature, politeness_style: 'polite'|'plain'|'other') for a sentence."""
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

    # Check polite endings (です / ます / でした / ました / ません)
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

    # Check plain endings (だ / である / た / る / い / 体言止め)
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
) -> JapaneseAnalysisResult:
    """Run Sudachi morphological analysis on Japanese sentences and full stripped text."""
    tokenizer = get_tokenizer()
    scale_1k = max(char_count, 1) / 1000.0

    total_tokens = 0
    noun_count = 0
    verb_adj_count = 0
    sahen_nominal_count = 0
    personal_pronoun_count = 0
    demo_pronoun_count = 0
    initial_connective_sents = 0
    doubled_particle_count = 0
    noun_no_chain_count = 0

    mora_counts: list[int] = []
    endings: list[str] = []
    polite_count = 0
    plain_count = 0
    pos_templates: list[str] = []
    content_lemmas_per_sent: list[set[str]] = []
    findings: list[SpanFinding] = []

    # Check 6+ consecutive Kanji runs in stripped_code_text
    kanji_matches = list(_KANJI_RUN_RE.finditer(stripped_code_text))
    long_kanji_count = len(kanji_matches)
    for m in kanji_matches[:3]:
        findings.append(
            SpanFinding(
                criterion_id="J2",
                rule_id="ja_long_kanji_run",
                label="長い漢字の連続 (6字以上)",
                excerpt=m.group(0),
                line=line_lookup_fn(m.start()),
                message=f"漢字が{len(m.group(0))}文字連続しており、硬く圧縮された印象を与えます。",
                suggestion="ひらがなや動詞を交えてほぐします。",
                severity="info",
            )
        )

    # Analyze each prose sentence
    search_cursor = 0
    for sent in prose_sentences:
        sent_pos = stripped_code_text.find(sent[: min(12, len(sent))], search_cursor)
        if sent_pos >= 0:
            search_cursor = sent_pos + 1
            sent_line = line_lookup_fn(sent_pos)
        else:
            sent_line = 1

        morphemes = list(tokenizer.tokenize(sent, SplitMode.B))
        if not morphemes:
            continue

        sent_morae = 0
        sent_pos_seq: list[str] = []
        sent_lemmas: set[str] = set()

        # Check sentence-initial logical connective
        first_meaningful = next(
            (m for m in morphemes if m.part_of_speech()[0] not in ("補助記号", "空白", "記号")),
            None,
        )
        if first_meaningful is not None:
            first_surf = first_meaningful.surface()
            first_pos = first_meaningful.part_of_speech()[0]
            if first_pos == "接続詞" or first_surf in _LOGICAL_CONNECTIVES:
                initial_connective_sents += 1

        # Detect "名詞 + の + 名詞 + の + 名詞" chains & doubled case particles in clauses
        clause_particles: list[str] = []
        no_chain_words: list[str] = []
        expecting_no = False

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

            # Content word ratios (Reinhart et al. 2025 nominalization in Japanese)
            if pos0 == "名詞":
                noun_count += 1
                sent_lemmas.add(norm)
                # Sahen-capable noun NOT immediately followed by する/できる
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

            # Track "名詞 + の + 名詞 + の + 名詞" chain
            if pos0 in ("名詞", "接尾辞") and not expecting_no:
                if no_chain_words:
                    no_chain_words.append(surf)
                else:
                    no_chain_words = [surf]
                expecting_no = True
            elif pos0 == "名詞" and expecting_no and no_chain_words:
                # Compound noun continuation (e.g., 業務 + 効率化 before の)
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
                                criterion_id="J2",
                                rule_id="ja_noun_no_chain",
                                label="『名詞＋の』の3連以上の詰め込み",
                                excerpt=chain_str,
                                line=sent_line,
                                message="名詞が『の』で3つ以上連結されており、指示学習AI特有の名詞偏重スタイルになっています。",
                                suggestion="途中の名詞を動詞（『〜を改善して…』など）にほどきます。",
                                severity="warning",
                            )
                        )
                no_chain_words = []
                expecting_no = False

            # Track doubled case particles within a single comma-delimited clause
            if surf in ("、", "，", ","):
                clause_particles = []
            elif pos0 == "助詞" and pos1 == "格助詞" and surf in ("が", "を", "に", "で"):
                clause_particles.append(surf)

        if len(no_chain_words) >= 3:
            noun_no_chain_count += 1

        # Count clauses where the exact same case particle repeats 3+ times without a comma
        for p in ("が", "を", "に"):
            if clause_particles.count(p) >= 3:
                doubled_particle_count += 1

        mora_counts.append(sent_morae)
        ending_sig, style = _classify_sentence_ending(morphemes)
        endings.append(ending_sig)
        if style == "polite":
            polite_count += 1
        elif style == "plain":
            plain_count += 1

        pos_templates.append("-".join(sent_pos_seq[:12]))
        content_lemmas_per_sent.append(sent_lemmas)

    # Compute rhythm & ending streak statistics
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
                criterion_id="J2",
                rule_id="ja_same_ending_streak",
                label="同じ文末パターンの連続",
                excerpt=f"同一文末（{endings[0] if endings else ''}等）が最大{max_streak}文連続",
                line=1,
                message=f"同じ文末の形が{max_streak}回連続しており、単調なリズムを生んでいます。",
                suggestion="動詞止め・体言止め・過去形や複文への結合を適度に混ぜます。",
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
                criterion_id="J3",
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

    return JapaneseAnalysisResult(
        token_count=total_tokens,
        content_word_count=content_total,
        noun_ratio=noun_ratio,
        sahen_noun_per_1k=round(sahen_nominal_count / scale_1k, 2),
        noun_no_chain_count=noun_no_chain_count,
        long_kanji_compound_count=long_kanji_count,
        pronoun_per_1k=round((personal_pronoun_count + demo_pronoun_count) / scale_1k, 2),
        personal_pronoun_per_1k=round(personal_pronoun_count / scale_1k, 2),
        initial_connective_ratio=(
            round(initial_connective_sents / len(prose_sentences), 3) if prose_sentences else 0.0
        ),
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
