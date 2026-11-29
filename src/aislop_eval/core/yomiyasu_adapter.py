"""Thread-safe adapter wrapping unmodified vendored nanaism/yomiyasu (MIT License).

This module isolates all rule selection, genre-to-doc_type mapping, axis assignment
(L1-L4), and revision meaning-preservation diff checks so that files under
`aislop_eval/vendor/yomiyasu/` remain strictly unmodified.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from aislop_eval.core.models import Genre, Severity, SpanFinding

_VENDOR_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "vendor" / "yomiyasu" / "scripts"
_LOAD_LOCK = threading.Lock()
_LINT_LOCK = threading.Lock()
_DIFF_LOCK = threading.Lock()

_LINT_MOD: ModuleType | None = None
_DIFF_MOD: ModuleType | None = None


def _load_vendor_module(mod_name: str, filename: str) -> ModuleType:
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    path = _VENDOR_SCRIPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Vendored yomiyasu script not found: {path}")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load vendored yomiyasu script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _get_yomiyasu_lint() -> ModuleType:
    global _LINT_MOD
    if _LINT_MOD is None:
        with _LOAD_LOCK:
            if _LINT_MOD is None:
                _LINT_MOD = _load_vendor_module("_aislop_vendored_yomiyasu_lint", "yomiyasu_lint.py")
    return _LINT_MOD


def _get_yomiyasu_diff() -> ModuleType:
    global _DIFF_MOD
    if _DIFF_MOD is None:
        with _LOAD_LOCK:
            if _DIFF_MOD is None:
                _DIFF_MOD = _load_vendor_module("_aislop_vendored_yomiyasu_diff", "yomiyasu_diff.py")
    return _DIFF_MOD


# Genre -> yomiyasu doc_type mapping
_GENRE_TO_DOC_TYPE: dict[str, str | None] = {
    "business": "article",
    "business_email": "mail",
    "tech": "article",
    "casual": "essay",
    "essay": "essay",
    "general": None,
}


@dataclass(frozen=True)
class YomiyasuRuleSpec:
    criterion_id: str  # "L1", "L2", "L3", "L4"
    label: str
    weight: float
    severity: Severity
    suggestion: str = ""
    skip_genres: tuple[str, ...] = ()
    genre_weight_scale: tuple[tuple[str, float], ...] = ()

    def effective_weight(self, genre: str) -> float:
        for g, scale in self.genre_weight_scale:
            if g == genre:
                return self.weight * scale
        return self.weight


# Explicit rule mapping: keeps readability-relevant yomiyasu rules and maps them
# cleanly onto L1-L4 without double-counting or importing house-style biases.
YOMIYASU_RULE_MAP: dict[str, YomiyasuRuleSpec] = {
    # --- L1: 語句・表記の明瞭さ ---
    "metaphor_verb": YomiyasuRuleSpec(
        criterion_id="L1",
        label="曖昧な比喩動詞 (yomiyasu)",
        weight=18.0,
        severity="high",
        suggestion="具体的な動作や状態を表す動詞に置き換えます。",
    ),
    "metaphor_label": YomiyasuRuleSpec(
        criterion_id="L1",
        label="抽象的・比喩的な見出し (yomiyasu)",
        weight=7.0,
        severity="info",
        suggestion="内容がそのまま伝わる具体的な見出しにします。",
        skip_genres=("tech", "essay", "casual"),
    ),
    "calque": YomiyasuRuleSpec(
        criterion_id="L1",
        label="英語直訳・翻訳調の語法 (yomiyasu)",
        weight=13.0,
        severity="warning",
        suggestion="日本語で定着した自然な語句や具体的な表現に言い換えます。",
    ),
    "translated_term": YomiyasuRuleSpec(
        criterion_id="L1",
        label="英語の直訳語 (yomiyasu)",
        weight=12.0,
        severity="warning",
        suggestion="実務で一般的な用語や平易な表現に直します。",
    ),
    "slop_vocabulary": YomiyasuRuleSpec(
        criterion_id="L1",
        label="誇張・AI定番語彙 (yomiyasu)",
        weight=10.0,
        severity="warning",
        suggestion="大げさな修飾を外し、事実ベースの日用語にします。",
    ),
    "ai_phrase": YomiyasuRuleSpec(
        criterion_id="L1",
        label="抽象的なAI定型言い回し (yomiyasu)",
        weight=8.0,
        severity="info",
        suggestion="具体例や実態に沿った自然な表現に置き換えます。",
    ),
    "thin_evaluation": YomiyasuRuleSpec(
        criterion_id="L1",
        label="中身の薄い評価表現 (yomiyasu)",
        weight=7.0,
        severity="info",
        suggestion="何がどう良いのか具体的な根拠や数値で示します。",
    ),
    "katakana_term": YomiyasuRuleSpec(
        criterion_id="L1",
        label="意味がぼやけるカタカナ語 (yomiyasu)",
        weight=5.0,
        severity="info",
        suggestion="文脈で不要なカタカナ語は具体的な日本語に言い換えます。",
        genre_weight_scale=(("tech", 0.5),),
    ),
    "renyo_noun": YomiyasuRuleSpec(
        criterion_id="L1",
        label="不自然な連用形名詞 (yomiyasu)",
        weight=5.0,
        severity="info",
        suggestion="自然な名詞や動詞表現（例：確認・修正など）に整えます。",
    ),
    "bold_not_rendered": YomiyasuRuleSpec(
        criterion_id="L1",
        label="太字記法の表示崩れ (yomiyasu)",
        weight=8.0,
        severity="warning",
        suggestion="Markdownで正しく表示されるよう太字の前後を調整します。",
    ),
    # --- L2: 文構造の読みやすさ ---
    "sentence_end_repetition": YomiyasuRuleSpec(
        criterion_id="L2",
        label="同じ文末パターンの連続 (yomiyasu)",
        weight=14.0,
        severity="warning",
        suggestion="動詞止めや複文への結合を適度に混ぜて単調さを避けます。",
        skip_genres=("casual",),
    ),
    "pause_comma": YomiyasuRuleSpec(
        criterion_id="L2",
        label="短い主語・目的語直後の不自然な読点 (yomiyasu)",
        weight=5.0,
        severity="info",
        suggestion="短い主語・目的語の直後の不要な読点を整理します。",
        skip_genres=("casual",),
    ),
    "bare_verb_chain": YomiyasuRuleSpec(
        criterion_id="L2",
        label="主語・目的語が抜けた動詞連鎖 (yomiyasu)",
        weight=8.0,
        severity="info",
        suggestion="誰が何をするのか補うか、文の構造を整理します。",
        skip_genres=("casual", "essay"),
    ),
    "cleft_list_ending": YomiyasuRuleSpec(
        criterion_id="L2",
        label="述語のない列挙文末 (yomiyasu)",
        weight=8.0,
        severity="info",
        suggestion="述語まで言い切る自然な文構造に整えます。",
    ),
    "fragment_run": YomiyasuRuleSpec(
        criterion_id="L2",
        label="細切れ短文の連続 (yomiyasu)",
        weight=7.0,
        severity="info",
        suggestion="対象と評価を述語でつないで読みやすくします。",
        skip_genres=("casual", "essay"),
    ),
    "copy_comma_noun": YomiyasuRuleSpec(
        criterion_id="L2",
        label="読点と名詞のぶつ切り構文 (yomiyasu)",
        weight=6.0,
        severity="info",
        suggestion="文として自然な修飾・述語関係に直します。",
    ),
    # --- L3: つながり・流れ ---
    "bold_label_list": YomiyasuRuleSpec(
        criterion_id="L3",
        label="『太字見出し＋コロン』箇条書きの多用 (yomiyasu)",
        weight=14.0,
        severity="warning",
        suggestion="流れのある説明は散文にするか、不要な太字ラベルを外します。",
        genre_weight_scale=(("tech", 0.4),),
    ),
    "excess_list": YomiyasuRuleSpec(
        criterion_id="L3",
        label="箇条書きへの過度な依存 (yomiyasu)",
        weight=12.0,
        severity="warning",
        suggestion="文脈のつながりが必要な箇所は通常の段落でつなぎます。",
        skip_genres=("tech",),
    ),
    "excess_bold": YomiyasuRuleSpec(
        criterion_id="L3",
        label="太字装飾の過剰使用 (yomiyasu)",
        weight=8.0,
        severity="info",
        suggestion="本当に視線を集めたい要点だけに太字を絞ります。",
        genre_weight_scale=(("tech", 0.5),),
    ),
    "heading_colon": YomiyasuRuleSpec(
        criterion_id="L3",
        label="見出しの『Xとは：Y』形式 (yomiyasu)",
        weight=5.0,
        severity="info",
        suggestion="コロンを使わず自然な名詞句の見出しにします。",
    ),
    "short_summary_heading": YomiyasuRuleSpec(
        criterion_id="L3",
        label="短文での不要な『まとめ』見出し (yomiyasu)",
        weight=5.0,
        severity="info",
        suggestion="単なる繰り返しならまとめ見出しごと省きます。",
    ),
    # --- L4: 簡潔さ ---
    "meta_filler": YomiyasuRuleSpec(
        criterion_id="L4",
        label="不要な前置き・愛想・定型結び (yomiyasu)",
        weight=16.0,
        severity="warning",
        suggestion="前置きや定型結びを削り、本題から簡潔に書きます。",
    ),
    "negative_parallelism": YomiyasuRuleSpec(
        criterion_id="L4",
        label="過剰な否定対比構文 (yomiyasu)",
        weight=13.0,
        severity="warning",
        suggestion="誤解訂正でなければ否定を外し、言いたい内容を直接述べます。",
    ),
    "negative_parallelism_density": YomiyasuRuleSpec(
        criterion_id="L4",
        label="否定対比構文の多用 (yomiyasu)",
        weight=10.0,
        severity="warning",
        suggestion="言い切れる箇所は肯定文に揃えてくどさを減らします。",
    ),
    "say_hedge": YomiyasuRuleSpec(
        criterion_id="L4",
        label="回りくどい緩衝表現 (yomiyasu)",
        weight=7.0,
        severity="info",
        suggestion="不要な『〜と言える』等を省いて簡潔に言い切ります。",
    ),
    "short_mochiron": YomiyasuRuleSpec(
        criterion_id="L4",
        label="不要な先回り表現『もちろん、』 (yomiyasu)",
        weight=5.0,
        severity="info",
        suggestion="前置きとして不要なら『もちろん、』を外します。",
    ),
    "redundant_bracket": YomiyasuRuleSpec(
        criterion_id="L4",
        label="冗長な補足カッコ (yomiyasu)",
        weight=7.0,
        severity="info",
        suggestion="同じ情報の繰り返しになっている補足カッコを整理します。",
    ),
    "instruction_residue": YomiyasuRuleSpec(
        criterion_id="L4",
        label="AI指示の名残・枠組み予告 (yomiyasu)",
        weight=14.0,
        severity="warning",
        suggestion="書き方や除外のメタ予告を削り、本文だけを残します。",
    ),
    "meta_intro": YomiyasuRuleSpec(
        criterion_id="L4",
        label="不要な枠組み案内『本記事では』 (yomiyasu)",
        weight=10.0,
        severity="info",
        suggestion="本文の繰り返し予告になっている場合は削って本題から入ります。",
    ),
    "count_declaration": YomiyasuRuleSpec(
        criterion_id="L4",
        label="数の定型宣言『ポイントは3つ』 (yomiyasu)",
        weight=9.0,
        severity="info",
        suggestion="不要な前振り宣言を省き、直接中身を示します。",
    ),
    "summary_restatement": YomiyasuRuleSpec(
        criterion_id="L4",
        label="本文を繰り返すだけの締め『まとめると』 (yomiyasu)",
        weight=9.0,
        severity="info",
        suggestion="新しい結論や次の行動がない単なる繰り返しなら削ります。",
    ),
}

# Rules recorded only as non-penalizing diagnostic signals (house-style preferences)
DIAGNOSTIC_ONLY_RULES = frozenset(
    {
        "emoji_prohibited",
        "trailing_colon",
        "dash_decoration",
        "dash_insertion",
        "dash_list_ending",
        "dialogue_period",
        "narrative_density",
        "slide_comma",
        "project_term",
    }
)


@dataclass
class YomiyasuLintOutcome:
    tool_version: str = ""
    total_raw_candidates: int = 0
    findings: list[SpanFinding] = field(default_factory=list)
    axis_penalties: dict[str, float] = field(
        default_factory=lambda: {"L1": 0.0, "L2": 0.0, "L3": 0.0, "L4": 0.0}
    )
    rule_counts: dict[str, int] = field(default_factory=dict)
    rule_lines: dict[str, set[int]] = field(default_factory=dict)
    rule_messages_by_line: dict[tuple[str, int], list[str]] = field(default_factory=dict)
    diagnostic_hits: dict[str, int] = field(default_factory=dict)


def run_yomiyasu_lint(text: str, *, genre: Genre = "general") -> YomiyasuLintOutcome:
    """Run vendored yomiyasu_lint.lint_text safely and map selected hits to L1-L4."""
    mod = _get_yomiyasu_lint()
    doc_type = _GENRE_TO_DOC_TYPE.get(genre, None)
    with _LINT_LOCK:
        raw = mod.lint_text(text, doc_type=doc_type)

    outcome = YomiyasuLintOutcome(
        tool_version=str(raw.get("tool_version", "")),
        total_raw_candidates=int(raw.get("candidate_count", 0)),
    )

    per_rule_emitted: dict[str, int] = {}
    for item in raw.get("findings", []):
        rule = str(item.get("rule", ""))
        line_no = int(item.get("line", 1) or 1)
        snippet = str(item.get("snippet", "")).strip()
        msg = str(item.get("message", "")).strip()

        if rule in DIAGNOSTIC_ONLY_RULES:
            outcome.diagnostic_hits[rule] = outcome.diagnostic_hits.get(rule, 0) + 1
            continue

        spec = YOMIYASU_RULE_MAP.get(rule)
        if spec is None:
            outcome.diagnostic_hits[rule] = outcome.diagnostic_hits.get(rule, 0) + 1
            continue
        if genre in spec.skip_genres:
            outcome.diagnostic_hits[f"skipped:{rule}"] = (
                outcome.diagnostic_hits.get(f"skipped:{rule}", 0) + 1
            )
            continue

        outcome.rule_counts[rule] = outcome.rule_counts.get(rule, 0) + 1
        outcome.rule_lines.setdefault(rule, set()).add(line_no)
        outcome.rule_messages_by_line.setdefault((rule, line_no), []).append(msg)

        # Diminishing marginal penalty per repeated rule so one rule never overwhelms an axis.
        hit_n = outcome.rule_counts[rule]
        base_w = spec.effective_weight(genre)
        decay = 1.0 if hit_n == 1 else (0.65 if hit_n == 2 else 0.4)
        outcome.axis_penalties[spec.criterion_id] += base_w * decay

        if per_rule_emitted.get(rule, 0) < 4:
            per_rule_emitted[rule] = per_rule_emitted.get(rule, 0) + 1
            excerpt = snippet if len(snippet) <= 80 else snippet[:79] + "…"
            outcome.findings.append(
                SpanFinding(
                    criterion_id=spec.criterion_id,
                    rule_id=f"yomiyasu_{rule}",
                    label=spec.label,
                    excerpt=excerpt or "(該当行)",
                    line=line_no,
                    message=msg,
                    suggestion=spec.suggestion,
                    severity=spec.severity,
                )
            )

    return outcome


@dataclass
class RevisionMeaningResult:
    """Local meaning-preservation gate result from vendored yomiyasu_diff."""

    tool_version: str
    changed: bool
    passed: bool
    meaning_risk_count: int
    high_risk_count: int
    stiffness_review_count: int
    tone_review_count: int
    risks: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_version": self.tool_version,
            "changed": self.changed,
            "passed": self.passed,
            "meaning_risk_count": self.meaning_risk_count,
            "high_risk_count": self.high_risk_count,
            "stiffness_review_count": self.stiffness_review_count,
            "tone_review_count": self.tone_review_count,
            "risks": list(self.risks),
            "summary": self.summary,
        }


def check_revision_meaning_preservation(
    original_text: str,
    revised_text: str,
    *,
    genre: Genre = "general",
) -> RevisionMeaningResult:
    """Run vendored yomiyasu_diff.diff safely to flag potential meaning alterations."""
    mod = _get_yomiyasu_diff()
    doc_type = _GENRE_TO_DOC_TYPE.get(genre, None)
    with _DIFF_LOCK:
        raw = mod.diff(original_text, revised_text, doc_type=doc_type)
        raw_risks = list(raw.get("meaning_risks") or [])
        formatted_risks: list[dict[str, Any]] = []
        for r in raw_risks:
            is_high = bool(mod.fail_on_count([r]) > 0)
            if (r.get("kind"), r.get("subkind")) == ("sentence_type", "marks"):
                detail = r.get("detail") or {}
                lost_txt = "、".join(
                    f"{m.get('kind', '')}({'・'.join(m.get('hits') or [])})"
                    for m in (detail.get("lost") or [])
                )
                added_txt = "、".join(
                    f"{m.get('kind', '')}({'・'.join(m.get('hits') or [])})"
                    for m in (detail.get("added") or [])
                )
                msg = (
                    f"文の種類（依頼・推量・伝聞等）が変わった恐れ"
                    f"（消えた語: {lost_txt or 'なし'} / 増えた語: {added_txt or 'なし'}）。"
                    "原文の意図や断定の強さが保たれているか確認してください。"
                )
            else:
                msg = str(mod._risk_line(r))
            formatted_risks.append(
                {
                    "kind": str(r.get("kind", "")),
                    "subkind": str(r.get("subkind") or ""),
                    "high_risk": is_high,
                    "old_line": r.get("old_line"),
                    "new_line": r.get("new_line"),
                    "old": r.get("old"),
                    "new": r.get("new"),
                    "message": msg,
                }
            )
        stiff_reviews = sum(
            1
            for c in ((raw.get("stiffness") or {}).get("candidates") or [])
            if isinstance(c, dict) and c.get("level") == "review"
        )
        tone_reviews = sum(
            1
            for c in ((raw.get("tone") or {}).get("candidates") or [])
            if isinstance(c, dict) and c.get("level") == "review"
        )

    high_cnt = int(raw.get("fail_on_meaning_risk_count", 0))
    total_cnt = len(formatted_risks)
    changed = bool(raw.get("changed", False))
    passed = high_cnt == 0

    if not changed:
        summary = "原文と推敲文に差分はありません。"
    elif passed and total_cnt == 0:
        summary = "ローカル差分検査では意味改変リスクは検出されませんでした（最終確認は原文対照・LLM判定推奨）。"
    elif passed:
        summary = f"重大な意味改変リスクは0件ですが、要確認の変更候補が{total_cnt}件あります。"
    else:
        summary = f"意味が変わる恐れの強い変更が{high_cnt}件（全{total_cnt}件中）検出されました。原文と照合してください。"

    return RevisionMeaningResult(
        tool_version=str(raw.get("tool_version", "")),
        changed=changed,
        passed=passed,
        meaning_risk_count=total_cnt,
        high_risk_count=high_cnt,
        stiffness_review_count=stiff_reviews,
        tone_review_count=tone_reviews,
        risks=formatted_risks,
        summary=summary,
    )
