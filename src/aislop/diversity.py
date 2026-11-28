"""Multi-output homogenization & 3-layer diversity analyzer (Criterion U4).

Grounded in:
- Guo, Shang, & Clavel (TACL 2025): Lexical, Syntactic, and Semantic diversity
- Shaib et al. (EMNLP 2024): POS syntactic template repetition & compression ratio
- Kirk et al. (ICLR 2024) & SlopBench (2026): Mode collapse and repeated openers
- Reinhart et al. (PNAS 2025): Genre/register flattening across tasks
"""

from __future__ import annotations

import math
import re
import statistics
import zlib
from collections import Counter
from itertools import combinations
from typing import Any

from aislop.ja_nlp import get_tokenizer
from aislop.models import CriterionScore, DocumentReport, score_to_grade
from sudachipy import SplitMode

_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_EN_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
        "by", "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "will", "would", "can", "could", "should", "this", "that",
        "it", "its", "they", "them", "their", "we", "our", "you", "your", "not",
    }
)


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    compact = re.sub(r"\s+", "", text.lower())
    if not compact:
        return Counter()
    if len(compact) < n:
        return Counter({compact: 1})
    return Counter(compact[i : i + n] for i in range(len(compact) - n + 1))


def _dice_similarity(a: str, b: str, n: int = 3) -> float:
    if not a or not b:
        return 0.0
    ca = _char_ngrams(a, n)
    cb = _char_ngrams(b, n)
    total = sum(ca.values()) + sum(cb.values())
    if total == 0:
        return 0.0
    intersection = sum((ca & cb).values())
    return (2.0 * intersection) / total


def _extract_content_tokens(text: str, language: str) -> list[str]:
    if language == "ja":
        tokenizer = get_tokenizer()
        tokens: list[str] = []
        for m in tokenizer.tokenize(text, SplitMode.B):
            pos0 = m.part_of_speech()[0]
            if pos0 in ("名詞", "動詞", "形容詞", "形状詞"):
                tokens.append(m.normalized_form())
        return tokens
    return [
        w.lower()
        for w in _EN_WORD_RE.findall(text)
        if w.lower() not in _EN_STOPWORDS and len(w) > 2
    ]


def _pairwise_tfidf_cosine(token_lists: list[list[str]]) -> float:
    n_docs = len(token_lists)
    if n_docs < 2:
        return 0.0

    df: Counter[str] = Counter()
    for toks in token_lists:
        for t in set(toks):
            df[t] += 1

    # Smoothed IDF (+1.0 constant so terms shared across all outputs still contribute!)
    idf = {t: math.log((n_docs + 1.0) / (c + 1.0)) + 1.0 for t, c in df.items()}

    vectors: list[dict[str, float]] = []
    norms: list[float] = []
    for toks in token_lists:
        tf = Counter(toks)
        total = max(len(toks), 1)
        vec = {t: (cnt / total) * idf[t] for t, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        vectors.append(vec)
        norms.append(norm)

    sims: list[float] = []
    for (i, vec_a), (j, vec_b) in combinations(enumerate(vectors), 2):
        if norms[i] == 0 or norms[j] == 0:
            sims.append(0.0)
            continue
        common = set(vec_a.keys()) & set(vec_b.keys())
        dot = sum(vec_a[k] * vec_b[k] for k in common)
        sims.append(dot / (norms[i] * norms[j]))

    return round(statistics.mean(sims), 3) if sims else 0.0


def _distinct_ngram_ratio(token_lists: list[list[str]], n: int = 2) -> float:
    all_ngrams: list[tuple[str, ...]] = []
    for toks in token_lists:
        if len(toks) >= n:
            all_ngrams.extend(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
    if not all_ngrams:
        return 1.0
    return round(len(set(all_ngrams)) / len(all_ngrams), 3)


def _pos_template_overlap_and_compression(docs: list[DocumentReport]) -> tuple[float, float]:
    template_sets: list[Counter[str]] = []
    all_templates: list[str] = []
    for d in docs:
        tpls = d.raw_metrics.get("pos_templates", [])
        # Use 5-token prefix of each sentence POS sequence as structural template
        prefixes = ["-".join(t.split("-")[:6]) for t in tpls if t]
        template_sets.append(Counter(prefixes))
        all_templates.extend(prefixes)

    overlaps: list[float] = []
    for ca, cb in combinations(template_sets, 2):
        tot = sum(ca.values()) + sum(cb.values())
        if tot > 0:
            overlaps.append((2.0 * sum((ca & cb).values())) / tot)

    mean_overlap = round(statistics.mean(overlaps), 3) if overlaps else 0.0

    joined = "\n".join(all_templates).encode("utf-8")
    if len(joined) >= 32:
        compressed = zlib.compress(joined, level=6)
        comp_ratio = round(1.0 - (len(compressed) / len(joined)), 3)
    else:
        comp_ratio = 0.0

    return mean_overlap, max(0.0, comp_ratio)


def evaluate_homogenization(
    docs: list[DocumentReport],
    raw_texts: list[str],
) -> tuple[CriterionScore, dict[str, Any]]:
    """Evaluate Criterion U4 (collective homogenization / 金太郎飴感) across >= 2 outputs."""
    if len(docs) < 2:
        score = CriterionScore(
            criterion_id="U4",
            name="何回出しても似る『金太郎飴感』（複数出力の均質化）",
            scope="corpus",
            score=2.0,
            grade="good",
            slop_intensity=0.0,
            source="local",
            summary="単一文書のため複数出力間の比較はスキップされました（2本以上で自動算出）。",
            metrics={},
        )
        return score, {}

    # 1. Opener & Closer similarity (SlopBench 2026)
    openers = [str(d.raw_metrics.get("first_sentence", "")) for d in docs]
    closers = [str(d.raw_metrics.get("last_sentence", "")) for d in docs]
    opener_sims = [_dice_similarity(a, b, 3) for a, b in combinations(openers, 2)]
    closer_sims = [_dice_similarity(a, b, 3) for a, b in combinations(closers, 2) if a and b]
    opener_sim_mean = round(statistics.mean(opener_sims), 3) if opener_sims else 0.0
    closer_sim_mean = round(statistics.mean(closer_sims), 3) if closer_sims else 0.0

    # 2. Lexical & Content overlap (Guo et al., TACL 2025)
    token_lists = [
        _extract_content_tokens(txt, doc.language) for txt, doc in zip(raw_texts, docs)
    ]
    content_cosine = _pairwise_tfidf_cosine(token_lists)
    distinct_2 = _distinct_ngram_ratio(token_lists, n=2)

    # 3. Syntactic template repetition (Shaib et al., EMNLP 2024)
    pos_overlap, pos_compression = _pos_template_overlap_and_compression(docs)

    # 4. Cross-genre register flattening check (Reinhart et al., PNAS 2025)
    unique_genres = {d.genre for d in docs}
    genre_flattening = False
    if len(unique_genres) >= 2:
        polite_vals = [
            float(d.criteria["J3"].metrics.get("polite_ratio", 0.0))
            for d in docs
            if "J3" in d.criteria
        ]
        u2_cvs = [
            float(d.criteria["U2"].metrics.get("sentence_length_cv", 0.0))
            for d in docs
            if "U2" in d.criteria
        ]
        if len(polite_vals) >= 2 and max(polite_vals) - min(polite_vals) < 0.12 and min(polite_vals) >= 0.85:
            genre_flattening = True
        elif len(u2_cvs) >= 2 and max(u2_cvs) - min(u2_cvs) < 0.06:
            genre_flattening = True

    # Combine into U4 slop intensity (0 - 100)
    intensity = 0.0
    if opener_sim_mean > 0.30:
        intensity += min(35.0, (opener_sim_mean - 0.30) * 70.0)
    if closer_sim_mean > 0.35:
        intensity += min(20.0, (closer_sim_mean - 0.35) * 45.0)
    if pos_overlap > 0.35:
        intensity += min(25.0, (pos_overlap - 0.35) * 55.0)
    if distinct_2 < 0.72:
        intensity += min(25.0, (0.72 - distinct_2) * 65.0)
    if len(unique_genres) == 1 and content_cosine > 0.55:
        intensity += min(20.0, (content_cosine - 0.55) * 50.0)
    if genre_flattening:
        intensity += 25.0

    clamped = round(min(100.0, max(0.0, intensity)), 1)
    rubric_score = round(max(0.0, 2.0 * (1.0 - clamped / 100.0)), 2)

    metrics = {
        "opener_similarity_mean": opener_sim_mean,
        "closer_similarity_mean": closer_sim_mean,
        "syntactic_pos_overlap": pos_overlap,
        "pos_compression_ratio": pos_compression,
        "distinct_bigram_ratio": distinct_2,
        "content_tfidf_cosine": content_cosine,
        "distinct_genres_evaluated": len(unique_genres),
        "genre_flattening_detected": genre_flattening,
    }

    if rubric_score >= 1.5:
        summary = "複数出力間で書き出し・構文・語彙に十分なバリエーションがあります。"
    elif rubric_score >= 0.8:
        summary = "複数出力間で書き出しや文の骨格・言い回しにやや似通いが見られます。"
    else:
        summary = "強い『金太郎飴感』があります（書き出しの固定化、構文反復、またはジャンル間の文体平坦化）。"

    criterion = CriterionScore(
        criterion_id="U4",
        name="何回出しても似る『金太郎飴感』（複数出力の均質化）",
        scope="corpus",
        score=rubric_score,
        grade=score_to_grade(rubric_score),
        slop_intensity=clamped,
        source="local",
        summary=summary,
        metrics=metrics,
        findings_count=1 if rubric_score < 1.5 else 0,
    )

    corpus_summary = {
        "criterion_means": _compute_corpus_criterion_means(docs),
        "quality_gate_pass_rate": round(
            sum(1 for d in docs if d.quality_gate.passed) / len(docs), 3
        ),
        **metrics,
    }
    return criterion, corpus_summary


def _compute_corpus_criterion_means(docs: list[DocumentReport]) -> dict[str, float]:
    keys: list[str] = []
    for d in docs:
        for k in d.criteria:
            if k not in keys:
                keys.append(k)
    means: dict[str, float] = {}
    for k in keys:
        vals = [d.criteria[k].score for d in docs if k in d.criteria]
        if vals:
            means[k] = round(statistics.mean(vals), 2)
    return means
