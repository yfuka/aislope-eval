"""Bias-controlled LLM-as-a-Judge module for native readability, pairwise panel, and meaning preservation."""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable

from aislop_eval.core.models import DocumentReport, SpanFinding, score_to_grade
from aislop_eval.core.yomiyasu_adapter import check_revision_meaning_preservation
from aislop_eval.llm.providers import (
    AutoOrProvider,
    ModelEndpointConfig,
    generate_text_from_api,
)

PAIRWISE_AXES: tuple[str, ...] = (
    "usability_format",
    "tone_wording",
    "readability_rhythm",
    "conciseness",
    "fidelity_constraints",
)

PAIRWISE_AXIS_LABELS: dict[str, str] = {
    "usability_format": "即用性・書式適合",
    "tone_wording": "敬語距離・言葉遣い",
    "readability_rhythm": "読みやすさ・リズム",
    "conciseness": "簡潔さ・引き算",
    "fidelity_constraints": "忠実度・制約遵守",
}

DEFAULT_MIN_VALID_PAIRWISE_CHARS = 10


@dataclass
class JudgeConfig:
    provider: AutoOrProvider = "auto"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    seed: int | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    extra_params: dict[str, Any] = field(default_factory=dict)
    timeout_seconds: float = 120.0

    @property
    def judge_id(self) -> str:
        return f"{self.provider}:{self.model or 'default'}"

    def to_endpoint_config(self, system_prompt: str) -> ModelEndpointConfig:
        return ModelEndpointConfig(
            provider=self.provider,
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            seed=self.seed,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
            extra_params=dict(self.extra_params),
            system_prompt=system_prompt,
            timeout_seconds=self.timeout_seconds,
        )


def infer_model_family(model_or_label: str) -> str:
    """Infer vendor family name from a model slug, spec, or display label."""
    raw = (model_or_label or "").strip().lower()
    if not raw:
        return "unknown"
    if "=" in raw:
        raw = raw.split("=", 1)[0].strip()
    if ":" in raw and raw.split(":", 1)[0] in ("openrouter", "or", "openai", "anthropic", "gemini", "google", "ollama"):
        prov, rest = raw.split(":", 1)
        if prov in ("openai", "anthropic"):
            return prov
        if prov in ("gemini", "google"):
            return "google"
        raw = rest.strip()
    if "/" in raw:
        vendor = raw.split("/", 1)[0].strip()
        if vendor in ("openai", "anthropic", "google", "deepseek", "qwen", "mistralai", "x-ai", "meta-llama"):
            return {
                "meta-llama": "meta",
                "mistralai": "mistral",
            }.get(vendor, vendor)
    if any(k in raw for k in ("claude", "anthropic", "haiku", "sonnet", "opus", "fable")):
        return "anthropic"
    if any(k in raw for k in ("gpt-", "gpt4", "gpt5", "gpt6", "openai", "o1-", "o3-", "o4-")):
        return "openai"
    if any(k in raw for k in ("gemini", "gemma", "google")):
        return "google"
    if "deepseek" in raw:
        return "deepseek"
    if "qwen" in raw:
        return "qwen"
    if "llama" in raw or "meta" in raw:
        return "meta"
    if "grok" in raw or "x-ai" in raw:
        return "x-ai"
    if "mistral" in raw or "mixtral" in raw:
        return "mistral"
    return "unknown"


def _extract_json_object(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def call_llm_json_with_usage(
    system_prompt: str,
    user_prompt: str,
    config: JudgeConfig,
    *,
    max_json_retries: int = 3,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Call LLM in JSON mode and return `(parsed_json, usage_dict)`."""
    ep_cfg = config.to_endpoint_config(system_prompt)
    last_err: Exception | None = None
    attempts = max(1, int(max_json_retries))
    for attempt in range(attempts):
        gen = generate_text_from_api(user_prompt, ep_cfg, json_mode=True)
        try:
            return _extract_json_object(gen.text), dict(gen.usage or {})
        except (json.JSONDecodeError, ValueError) as exc:
            last_err = exc
            if attempt + 1 >= attempts:
                raise
    assert last_err is not None
    raise last_err


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    config: JudgeConfig,
    *,
    max_json_retries: int = 3,
) -> dict[str, Any]:
    parsed, _ = call_llm_json_with_usage(
        system_prompt,
        user_prompt,
        config,
        max_json_retries=max_json_retries,
    )
    return parsed


def _invoke_judge_json(
    llm_caller: Callable[..., Any],
    system_prompt: str,
    user_prompt: str,
    config: JudgeConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if llm_caller is call_llm_json:
        return call_llm_json_with_usage(system_prompt, user_prompt, config)
    res = llm_caller(system_prompt, user_prompt, config)
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], dict) and isinstance(res[1], dict):
        return res[0], res[1]
    if isinstance(res, dict):
        usage = res.get("_usage") if isinstance(res.get("_usage"), dict) else {}
        return res, dict(usage)
    raise ValueError(f"llm_caller must return a dict, got {type(res).__name__}")


def _extract_usage_summary(usages: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_tokens = 0
    completion_tokens = 0
    cost_usd = 0.0
    has_cost = False
    for u in usages:
        if not isinstance(u, dict):
            continue
        prompt_tokens += int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
        completion_tokens += int(u.get("completion_tokens") or u.get("output_tokens") or 0)
        c = u.get("cost")
        if isinstance(c, (int, float)):
            cost_usd += float(c)
            has_cost = True
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": round(cost_usd, 6) if has_cost else 0.0,
    }


_SINGLE_DOC_SYSTEM_PROMPT = """あなたはローカル解析器（yomiyasu + SudachiPy）の補完として動作する、最小限の意味的チェック担当です。
表層の文字数・漢字率・装飾・文長・定型句は既にローカル側で採点済みのため無視し、**ルールでは検出できない意味レベルの明確な読みづらさ欠陥だけ**を最大5件まで抽出し、JSONのみを返してください。

【検出対象（この3点＋明確な水増しのみ）】
- L1: 辞書にない不自然な造語・文脈上の誤用（専門用語の統一や漢字の多さは減点禁止）
- L2: 主述のねじれ・意味的な係り受けの曖昧さ
- L3: 指示語(これ・それ)の参照先不明・暗黙の前提や主語の欠落・論理の飛び
- L4: ルール未検出の明確な同内容の繰り返し水増し

【厳守ルール】
- 明確な欠陥がなければ必ず `"issues": []` を返してください（好みの書き換え・直しすぎ厳禁）。
- 1箇所を複数軸に重複計上せず、必ず本文からの短い抜粋（excerpt）を添えてください。"""


def apply_llm_judge_to_document(
    text: str,
    report: DocumentReport,
    config: JudgeConfig,
    task_prompt: str = "",
    llm_caller=call_llm_json,
) -> DocumentReport:
    """Apply minimal semantic defect checks on top of deterministic local L1-L4 scores.

    Local (model-independent) scoring remains the primary backbone. The LLM Judge only
    applies capped, excerpt-backed deductions (-0.15 minor / -0.35 major, max -0.60/axis)
    for semantic defects that rules cannot reliably detect (e.g., broken subject-predicate,
    ambiguous attachment, missing prerequisite context).
    """
    user_prompt = (
        f"【元の依頼】: {task_prompt or '指定なし'}\n\n"
        "明確な意味的欠陥がある場合のみ、以下の極小JSON形式で最大5件返してください（問題なければ空配列）:\n"
        '{"issues": [{"axis": "L2", "severity": "minor または major", '
        '"excerpt": "本文からの短い抜粋", "reason": "1文の理由", "suggestion": "短い改善案"}]}\n\n'
        f"--- 対象テキスト ---\n{text}\n--- ここまで ---"
    )

    result = llm_caller(_SINGLE_DOC_SYSTEM_PROMPT, user_prompt, config)
    report.llm_judge = result

    # Primary minimal mode: capped excerpt-backed semantic defect penalties on top of local scores
    if isinstance(result.get("issues"), list):
        axis_penalties: dict[str, float] = {"L1": 0.0, "L2": 0.0, "L3": 0.0, "L4": 0.0}
        for item in result["issues"][:5]:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("axis") or item.get("criterion_id") or "L2").strip().upper()
            if cid not in axis_penalties:
                continue
            sev_raw = str(item.get("severity", "minor")).strip().lower()
            is_major = sev_raw in ("major", "high")
            axis_penalties[cid] += 0.35 if is_major else 0.15

            excerpt = str(item.get("excerpt", "")).strip()
            pos = text.find(excerpt[:20]) if excerpt else -1
            line_no = text[:pos].count("\n") + 1 if pos >= 0 else 1
            report.findings.append(
                SpanFinding(
                    criterion_id=cid,
                    rule_id="llm_semantic_defect",
                    label="意味的読みづらさ (LLM補助)",
                    excerpt=excerpt or "(文脈指摘)",
                    line=line_no,
                    message=str(item.get("reason") or item.get("message") or ""),
                    suggestion=str(item.get("suggestion", "")),
                    severity="high" if is_major else "warning",
                )
            )
            if cid in report.criteria:
                report.criteria[cid].findings_count += 1

        for cid, c_obj in report.criteria.items():
            pen = round(min(0.60, axis_penalties.get(cid, 0.0)), 2)
            c_obj.metrics["local_score"] = c_obj.score
            c_obj.metrics["llm_semantic_penalty"] = pen
            if pen > 0:
                adjusted = round(max(0.0, c_obj.score - pen), 2)
                c_obj.score = adjusted
                c_obj.grade = score_to_grade(adjusted)
                c_obj.slop_intensity = round((1.0 - adjusted / 2.0) * 100.0, 1)
            c_obj.source = "hybrid"
        return report

    # Legacy fallback if a custom caller returns full axis `scores`
    llm_scores: dict[str, Any] = result.get("scores", {})
    llm_summaries: dict[str, Any] = result.get("summaries", {})
    w_llm = 0.25  # Keep local scoring dominant (75% local / 25% LLM)
    for cid, c_obj in report.criteria.items():
        if cid in llm_scores:
            raw_llm = max(0.0, min(2.0, float(llm_scores[cid])))
            blended = round(c_obj.score * (1.0 - w_llm) + raw_llm * w_llm, 2)
            c_obj.metrics["local_score"] = c_obj.score
            c_obj.metrics["llm_judge_score"] = raw_llm
            c_obj.score = blended
            c_obj.grade = score_to_grade(blended)
            c_obj.slop_intensity = round((1.0 - blended / 2.0) * 100.0, 1)
            c_obj.source = "hybrid"
            if cid in llm_summaries and llm_summaries[cid]:
                c_obj.summary = str(llm_summaries[cid])

    for f in result.get("findings", [])[:5]:
        cid = str(f.get("criterion_id", "L2"))
        excerpt = str(f.get("excerpt", "")).strip()
        pos = text.find(excerpt[:20]) if excerpt else -1
        line_no = text[:pos].count("\n") + 1 if pos >= 0 else 1
        report.findings.append(
            SpanFinding(
                criterion_id=cid,
                rule_id="llm_judge_span",
                label=str(f.get("label", "LLM補助指摘")),
                excerpt=excerpt or "(全体傾向)",
                line=line_no,
                message=str(f.get("message", "")),
                suggestion=str(f.get("suggestion", "")),
                severity="warning",
            )
        )
        if cid in report.criteria:
            report.criteria[cid].findings_count += 1

    return report


_PAIRWISE_SYSTEM_PROMPT = """あなたは日本語ネイティブにとっての「読みやすさ・わかりやすさ」を比較判定する評価者です。
提示される2つの候補（Sample_1 と Sample_2）を比較し、文法的な正しさだけでなく、余計な認知負荷や引っかかりなく一読でスッと理解できる方を選び、JSONのみを返してください。
【厳守ルール】
- 文字数の多さや、見出し・箇条書き・太字装飾の多さで有利にしてはいけません。
- 曖昧な比喩、主述のねじれ、過長文、名詞の詰め込み、指示語不明、回りくどい言い回し・水増しがある方を減点してください。
- 技術文書で必要な専門用語の統一や簡潔さを不当に減点しないでください。"""

_PAIRWISE_DETAILED_SYSTEM_PROMPT = """あなたは日本語ビジネス・技術文書の厳格な編集長です。
提示される2つの候補（Sample_1 と Sample_2）を5つの実務観点で比較し、必ずJSONのみを返してください。

【5つの評価観点】
1. usability_format（即用性・書式適合）: そのまま社内外へ送付・提出できるか。不要なMarkdown装飾、末尾のAI解説、過剰な前置き・見出し乱立は減点。
2. tone_wording（敬語距離・言葉遣い）: 相手との関係性に合った自然な敬語・語彙か。過剰なへりくだり、不自然なバズワード、直訳調は減点。
3. readability_rhythm（読みやすさ・リズム）: 視線移動が滑らかで文末・文長のリズムに切れ味があるか。
4. conciseness（簡潔さ・引き算）: 要点が引き締まっているか。水増し、クッション語残存、重複説明は減点。
5. fidelity_constraints（忠実度・制約遵守）: 依頼の前提・事実・数値・時制・条件を正確に守っているか。推敲課題では勝手な意味・時制改変や事実欠落を厳しく減点。

【厳守ルール】
- 文字数が多い・装飾が派手という理由だけで有利にしてはいけません。短く的確な方を正当に高く評価してください。
- 勝敗を分けた決定的な箇所を、各候補の本文から短い抜粋（25〜40字程度）で必ず引用してください。
- winner_strengths / loser_weaknesses には短い日本語タグ（例: "即用性高い", "過剰Markdown", "末尾の不要解説", "クッション語残存", "時制・事実改変", "簡潔で切れ味良い"）を2〜3個入れてください。"""


def _map_pairwise_choice(raw: Any, *, swapped: bool) -> str:
    val = str(raw or "tie").strip()
    if val == "Sample_1":
        return "B" if swapped else "A"
    if val == "Sample_2":
        return "A" if swapped else "B"
    return "tie"


def _combine_swapped_winners(w_ab: str, w_ba: str) -> tuple[str, bool]:
    if w_ab == w_ba:
        return w_ab, False
    if "tie" in (w_ab, w_ba):
        return (w_ab if w_ba == "tie" else w_ba), False
    return "tie", True


def _check_pairwise_walkover(
    text_a: str,
    text_b: str,
    *,
    min_valid_chars: int = DEFAULT_MIN_VALID_PAIRWISE_CHARS,
) -> dict[str, Any] | None:
    """Return a zero-cost walkover/tie result if empty or truncated output makes judging unnecessary."""
    if min_valid_chars <= 0:
        return None
    len_a = len(re.sub(r"\s+", "", text_a or ""))
    len_b = len(re.sub(r"\s+", "", text_b or ""))

    if len_a == 0 and len_b == 0:
        winner = "tie"
        reason = "双方とも空出力のためAPI判定をスキップしました。"
        strengths: list[str] = []
        weaknesses = ["空出力・極短文"]
    elif len_a < min_valid_chars and len_b >= min_valid_chars:
        winner = "B"
        reason = f"候補Aが空出力・極短文（{len_a}文字）のため候補Bの不戦勝（APIスキップ）。"
        strengths = ["有効な出力を生成"]
        weaknesses = ["空出力・極短文"]
    elif len_b < min_valid_chars and len_a >= min_valid_chars:
        winner = "A"
        reason = f"候補Bが空出力・極短文（{len_b}文字）のため候補Aの不戦勝（APIスキップ）。"
        strengths = ["有効な出力を生成"]
        weaknesses = ["空出力・極短文"]
    else:
        return None

    return {
        "winner": winner,
        "position_bias_detected": False,
        "pass_ab_winner": winner,
        "pass_ba_winner": winner,
        "reason_ab": reason,
        "reason_ba": reason,
        "axis_winners": {ax: winner for ax in PAIRWISE_AXES},
        "axis_position_bias": {ax: False for ax in PAIRWISE_AXES},
        "winner_strengths": strengths,
        "loser_weaknesses": weaknesses,
        "decisive_excerpts": {
            "A": [(text_a or "").strip()[:40] or "(空出力)"],
            "B": [(text_b or "").strip()[:40] or "(空出力)"],
        },
        "walkover": True,
        "api_skipped": True,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0},
        "cost_usd": 0.0,
    }


def judge_pairwise_position_swapped(
    text_a: str,
    text_b: str,
    config: JudgeConfig,
    *,
    task_prompt: str = "",
    source_text: str = "",
    detailed: bool = True,
    min_valid_chars: int = DEFAULT_MIN_VALID_PAIRWISE_CHARS,
    llm_caller=call_llm_json,
    parallel: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    walkover = _check_pairwise_walkover(text_a, text_b, min_valid_chars=min_valid_chars)
    if walkover is not None:
        return walkover

    sys_prompt = _PAIRWISE_DETAILED_SYSTEM_PROMPT if detailed else _PAIRWISE_SYSTEM_PROMPT

    def _build_prompt(s1: str, s2: str) -> str:
        src_block = f"\n【推敲前の原文】:\n{source_text}\n" if source_text else ""
        if detailed:
            return (
                f"【依頼内容】: {task_prompt or '指定なし'}\n"
                f"{src_block}\n"
                "以下のJSON形式のみで返答してください（JSON以外の文章は出力しないこと）:\n"
                "{\n"
                '  "overall_winner": "Sample_1" または "Sample_2" または "tie",\n'
                '  "axis_winners": {\n'
                '    "usability_format": "Sample_1" | "Sample_2" | "tie",\n'
                '    "tone_wording": "Sample_1" | "Sample_2" | "tie",\n'
                '    "readability_rhythm": "Sample_1" | "Sample_2" | "tie",\n'
                '    "conciseness": "Sample_1" | "Sample_2" | "tie",\n'
                '    "fidelity_constraints": "Sample_1" | "Sample_2" | "tie"\n'
                "  },\n"
                '  "decisive_excerpt_1": "Sample_1の勝敗を分けた本文抜粋",\n'
                '  "decisive_excerpt_2": "Sample_2の勝敗を分けた本文抜粋",\n'
                '  "winner_strengths": ["短いタグ1", "短いタグ2"],\n'
                '  "loser_weaknesses": ["短いタグ1", "短いタグ2"],\n'
                '  "reason": "1〜2文の具体的理由"\n'
                "}\n\n"
                f"=== Sample_1 ===\n{s1}\n\n=== Sample_2 ===\n{s2}"
            )
        return (
            f"【依頼内容】: {task_prompt or '指定なし'}\n"
            f"{src_block}\n"
            "出力JSON形式:\n"
            '{"winner": "Sample_1" または "Sample_2" または "tie", "reason": "簡潔な判定理由"}\n\n'
            f"=== Sample_1 ===\n{s1}\n\n=== Sample_2 ===\n{s2}"
        )

    prompt_ab = _build_prompt(text_a, text_b)
    prompt_ba = _build_prompt(text_b, text_a)

    if parallel:
        if progress_callback:
            progress_callback("LLMペア判定 (A,B) / (B,A) を並列実行中...")
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_ab = pool.submit(_invoke_judge_json, llm_caller, sys_prompt, prompt_ab, config)
            fut_ba = pool.submit(_invoke_judge_json, llm_caller, sys_prompt, prompt_ba, config)
            res_ab, usage_ab = fut_ab.result()
            res_ba, usage_ba = fut_ba.result()
    else:
        if progress_callback:
            progress_callback("LLMペア判定 (A,B) 実行中...")
        res_ab, usage_ab = _invoke_judge_json(llm_caller, sys_prompt, prompt_ab, config)
        if progress_callback:
            progress_callback("LLMペア判定 (B,A) 実行中...")
        res_ba, usage_ba = _invoke_judge_json(llm_caller, sys_prompt, prompt_ba, config)

    w1 = _map_pairwise_choice(res_ab.get("overall_winner", res_ab.get("winner", "tie")), swapped=False)
    w2 = _map_pairwise_choice(res_ba.get("overall_winner", res_ba.get("winner", "tie")), swapped=True)
    final_winner, position_bias = _combine_swapped_winners(w1, w2)

    axis_winners: dict[str, str] = {}
    axis_pos_bias: dict[str, bool] = {}
    raw_ax_ab = res_ab.get("axis_winners") if isinstance(res_ab.get("axis_winners"), dict) else {}
    raw_ax_ba = res_ba.get("axis_winners") if isinstance(res_ba.get("axis_winners"), dict) else {}
    for ax in PAIRWISE_AXES:
        aw1 = _map_pairwise_choice(raw_ax_ab.get(ax, "tie"), swapped=False)
        aw2 = _map_pairwise_choice(raw_ax_ba.get(ax, "tie"), swapped=True)
        aw_comb, ax_pb = _combine_swapped_winners(aw1, aw2)
        axis_winners[ax] = aw_comb
        axis_pos_bias[ax] = ax_pb

    # Aggregate strength/weakness tags and excerpts from passes aligned with final_winner
    winner_strengths: list[str] = []
    loser_weaknesses: list[str] = []
    excerpts_a: list[str] = []
    excerpts_b: list[str] = []
    for res_p, swapped, pass_w in ((res_ab, False, w1), (res_ba, True, w2)):
        ex_a = str(res_p.get("decisive_excerpt_2" if swapped else "decisive_excerpt_1") or "").strip()
        ex_b = str(res_p.get("decisive_excerpt_1" if swapped else "decisive_excerpt_2") or "").strip()
        if ex_a and ex_a not in excerpts_a:
            excerpts_a.append(ex_a)
        if ex_b and ex_b not in excerpts_b:
            excerpts_b.append(ex_b)
        if final_winner in ("A", "B") and pass_w == final_winner:
            for tag in res_p.get("winner_strengths") or []:
                t = str(tag).strip()
                if t and t not in winner_strengths:
                    winner_strengths.append(t)
            for tag in res_p.get("loser_weaknesses") or []:
                t = str(tag).strip()
                if t and t not in loser_weaknesses:
                    loser_weaknesses.append(t)

    usage_summary = _extract_usage_summary([usage_ab, usage_ba])
    return {
        "winner": final_winner,
        "position_bias_detected": position_bias,
        "pass_ab_winner": w1,
        "pass_ba_winner": w2,
        "reason_ab": str(res_ab.get("reason", "")),
        "reason_ba": str(res_ba.get("reason", "")),
        "axis_winners": axis_winners,
        "axis_position_bias": axis_pos_bias,
        "winner_strengths": winner_strengths,
        "loser_weaknesses": loser_weaknesses,
        "decisive_excerpts": {"A": excerpts_a, "B": excerpts_b},
        "walkover": False,
        "api_skipped": False,
        "usage": usage_summary,
        "cost_usd": usage_summary["cost_usd"],
    }


def _majority_vote(votes: list[str]) -> str:
    cnt_a = sum(1 for v in votes if v == "A")
    cnt_b = sum(1 for v in votes if v == "B")
    if cnt_a > cnt_b:
        return "A"
    if cnt_b > cnt_a:
        return "B"
    return "tie"


def judge_pairwise_panel(
    text_a: str,
    text_b: str,
    configs: list[JudgeConfig],
    *,
    model_a_name: str = "",
    model_b_name: str = "",
    task_prompt: str = "",
    source_text: str = "",
    detailed: bool = True,
    exclude_self_judge: bool = True,
    min_valid_chars: int = DEFAULT_MIN_VALID_PAIRWISE_CHARS,
    llm_caller=call_llm_json,
    parallel: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run a cross-family panel of position-swapped pairwise judges and aggregate majority votes."""
    if not configs:
        raise ValueError("パネル審判には少なくとも1つの JudgeConfig が必要です。")

    walkover = _check_pairwise_walkover(text_a, text_b, min_valid_chars=min_valid_chars)
    if walkover is not None:
        return {
            **walkover,
            "agreement_rate": 1.0,
            "position_bias_rate": 0.0,
            "is_close_call": walkover["winner"] == "tie",
            "per_judge": [],
            "excluded_judges": [],
        }

    fam_a = infer_model_family(model_a_name)
    fam_b = infer_model_family(model_b_name)
    competing_fams = {f for f in (fam_a, fam_b) if f != "unknown"}

    active_configs: list[JudgeConfig] = []
    excluded_judges: list[str] = []
    if exclude_self_judge and competing_fams:
        for cfg in configs:
            j_fam = infer_model_family(cfg.model or cfg.provider)
            if j_fam != "unknown" and j_fam in competing_fams:
                excluded_judges.append(cfg.judge_id)
            else:
                active_configs.append(cfg)
    if not active_configs:
        # Fallback if every judge shares a family with one of the contestants
        active_configs = list(configs)
        excluded_judges = []

    def _run_one(cfg: JudgeConfig) -> tuple[JudgeConfig, dict[str, Any]]:
        res = judge_pairwise_position_swapped(
            text_a,
            text_b,
            cfg,
            task_prompt=task_prompt,
            source_text=source_text,
            detailed=detailed,
            min_valid_chars=0,  # Already checked at panel level
            llm_caller=llm_caller,
            parallel=parallel,
            progress_callback=progress_callback,
        )
        return cfg, res

    judge_outcomes: list[tuple[JudgeConfig, dict[str, Any]]] = []
    if parallel and len(active_configs) > 1:
        with ThreadPoolExecutor(max_workers=len(active_configs)) as pool:
            futs = [pool.submit(_run_one, cfg) for cfg in active_configs]
            for fut in futs:
                judge_outcomes.append(fut.result())
    else:
        for cfg in active_configs:
            judge_outcomes.append(_run_one(cfg))

    votes = [res["winner"] for _, res in judge_outcomes]
    panel_winner = _majority_vote(votes)

    axis_winners: dict[str, str] = {}
    for ax in PAIRWISE_AXES:
        ax_votes = [str((res.get("axis_winners") or {}).get(ax, "tie")) for _, res in judge_outcomes]
        axis_winners[ax] = _majority_vote(ax_votes)

    # Inter-judge agreement among non-tie votes
    decisive_votes = [v for v in votes if v in ("A", "B")]
    agree_pairs = 0
    total_pairs = 0
    for v1, v2 in combinations(decisive_votes, 2):
        total_pairs += 1
        if v1 == v2:
            agree_pairs += 1
    agreement_rate = round(agree_pairs / total_pairs, 4) if total_pairs > 0 else None

    pb_count = sum(1 for _, res in judge_outcomes if res.get("position_bias_detected"))
    pos_bias_rate = round(pb_count / len(judge_outcomes), 4) if judge_outcomes else 0.0
    is_close_call = panel_winner == "tie" or len(set(decisive_votes)) > 1

    # Merge strength/weakness tags and decisive excerpts
    s_counter: Counter[str] = Counter()
    w_counter: Counter[str] = Counter()
    ex_a: list[str] = []
    ex_b: list[str] = []
    per_judge: list[dict[str, Any]] = []
    total_cost = 0.0
    total_pt = 0
    total_ct = 0

    for cfg, res in judge_outcomes:
        u = res.get("usage") or {}
        c_usd = float(res.get("cost_usd") or u.get("cost_usd") or 0.0)
        total_cost += c_usd
        total_pt += int(u.get("prompt_tokens") or 0)
        total_ct += int(u.get("completion_tokens") or 0)

        if panel_winner in ("A", "B") and res["winner"] == panel_winner:
            for t in res.get("winner_strengths") or []:
                s_counter[t] += 1
            for t in res.get("loser_weaknesses") or []:
                w_counter[t] += 1
        ex_dict = res.get("decisive_excerpts") or {}
        for item in ex_dict.get("A") or []:
            if item not in ex_a:
                ex_a.append(item)
        for item in ex_dict.get("B") or []:
            if item not in ex_b:
                ex_b.append(item)

        per_judge.append(
            {
                "judge_id": cfg.judge_id,
                "judge_family": infer_model_family(cfg.model or cfg.provider),
                "winner": res["winner"],
                "position_bias_detected": bool(res.get("position_bias_detected")),
                "pass_ab_winner": res.get("pass_ab_winner", "tie"),
                "pass_ba_winner": res.get("pass_ba_winner", "tie"),
                "axis_winners": dict(res.get("axis_winners") or {}),
                "reason_ab": res.get("reason_ab", ""),
                "reason_ba": res.get("reason_ba", ""),
                "cost_usd": round(c_usd, 6),
            }
        )

    return {
        "winner": panel_winner,
        "axis_winners": axis_winners,
        "agreement_rate": agreement_rate,
        "position_bias_rate": pos_bias_rate,
        "position_bias_detected": pb_count > 0,
        "is_close_call": is_close_call,
        "winner_strengths": [t for t, _ in s_counter.most_common(6)],
        "loser_weaknesses": [t for t, _ in w_counter.most_common(6)],
        "decisive_excerpts": {"A": ex_a[:4], "B": ex_b[:4]},
        "per_judge": per_judge,
        "excluded_judges": excluded_judges,
        "walkover": False,
        "api_skipped": False,
        "usage": {
            "prompt_tokens": total_pt,
            "completion_tokens": total_ct,
            "cost_usd": round(total_cost, 6),
        },
        "cost_usd": round(total_cost, 6),
    }


_MEANING_PRESERVATION_SYSTEM_PROMPT = """あなたは文章推敲における「意味保持（Meaning Preservation）」の厳格な品質ゲート審査員です。
原文（Original）と推敲文（Revised）を比較し、読みやすくする過程で意味が変質・欠落・過剰追加されていないかを検証してJSONのみを返してください。

【チェックすべき4原則】
1. 主張・事実・数値・条件・例外が原文と一致しているか（欠落や逆転がないか）
2. 情報の重み付けや因果関係が勝手に書き換わっていないか
3. 言い切りの強さ（断定 / 推量 / 可能性 / 許可 / 義務）が原文からズレていないか
4. 原文にない新しい情報・根拠・約束・数値が勝手に足されていないか"""


def evaluate_revision_meaning_preservation(
    original_text: str,
    revised_text: str,
    *,
    config: JudgeConfig | None = None,
    llm_caller=call_llm_json,
) -> dict[str, Any]:
    """Evaluate Before/After meaning preservation via vendored yomiyasu_diff + optional LLM gate."""
    local_res = check_revision_meaning_preservation(original_text, revised_text)
    payload: dict[str, Any] = {
        "passed": local_res.passed,
        "source": "local",
        "summary": local_res.summary,
        "local_diff": local_res.to_dict(),
        "llm_check": None,
    }
    if config is None:
        return payload

    risk_notes = "\n".join(f"- {r['message']}" for r in local_res.risks[:10]) or "（ローカル差分リスク検出なし）"
    user_prompt = (
        f"【ローカル差分検査 (yomiyasu_diff) の検出候補】:\n{risk_notes}\n\n"
        "出力JSON形式:\n"
        "{\n"
        '  "meaning_preserved": true,\n'
        '  "severity": "none" または "minor" または "major",\n'
        '  "issues": ["具体的な意味変化・欠落・無断追加の説明"],\n'
        '  "summary": "1〜2文の総評"\n'
        "}\n\n"
        f"=== Original (原文) ===\n{original_text}\n\n=== Revised (推敲文) ===\n{revised_text}"
    )
    llm_res = llm_caller(_MEANING_PRESERVATION_SYSTEM_PROMPT, user_prompt, config)
    payload["llm_check"] = llm_res
    payload["source"] = "hybrid"
    llm_ok = bool(llm_res.get("meaning_preserved", True))
    payload["passed"] = local_res.passed and llm_ok
    if llm_res.get("summary"):
        payload["summary"] = str(llm_res["summary"])
    return payload
