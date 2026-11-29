"""Bias-controlled LLM-as-a-Judge module for native readability and meaning preservation."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from aislop_eval.core.models import DocumentReport, Genre, SpanFinding, score_to_grade
from aislop_eval.core.yomiyasu_adapter import check_revision_meaning_preservation
from aislop_eval.llm.providers import (
    AutoOrProvider,
    ModelEndpointConfig,
    generate_text_from_api,
)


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


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    config: JudgeConfig,
    *,
    max_json_retries: int = 3,
) -> dict[str, Any]:
    ep_cfg = config.to_endpoint_config(system_prompt)
    last_err: Exception | None = None
    attempts = max(1, int(max_json_retries))
    for attempt in range(attempts):
        gen = generate_text_from_api(user_prompt, ep_cfg, json_mode=True)
        try:
            return _extract_json_object(gen.text)
        except (json.JSONDecodeError, ValueError) as exc:
            last_err = exc
            if attempt + 1 >= attempts:
                raise
    assert last_err is not None
    raise last_err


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
        f"【想定ジャンル】: {report.genre}\n"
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


def judge_pairwise_position_swapped(
    text_a: str,
    text_b: str,
    config: JudgeConfig,
    *,
    genre: str = "general",
    audience: str = "",
    task_prompt: str = "",
    llm_caller=call_llm_json,
    parallel: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    def _build_prompt(s1: str, s2: str) -> str:
        return (
            f"【想定ジャンル】: {genre}\n"
            f"【想定読者・場面】: {audience or '指定なし'}\n"
            f"【依頼内容】: {task_prompt or '指定なし'}\n\n"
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
            fut_ab = pool.submit(llm_caller, _PAIRWISE_SYSTEM_PROMPT, prompt_ab, config)
            fut_ba = pool.submit(llm_caller, _PAIRWISE_SYSTEM_PROMPT, prompt_ba, config)
            res_ab = fut_ab.result()
            res_ba = fut_ba.result()
    else:
        if progress_callback:
            progress_callback("LLMペア判定 (A,B) 実行中...")
        res_ab = llm_caller(_PAIRWISE_SYSTEM_PROMPT, prompt_ab, config)
        if progress_callback:
            progress_callback("LLMペア判定 (B,A) 実行中...")
        res_ba = llm_caller(_PAIRWISE_SYSTEM_PROMPT, prompt_ba, config)

    w1_raw = str(res_ab.get("winner", "tie"))
    w1 = "A" if w1_raw == "Sample_1" else ("B" if w1_raw == "Sample_2" else "tie")

    w2_raw = str(res_ba.get("winner", "tie"))
    w2 = "B" if w2_raw == "Sample_1" else ("A" if w2_raw == "Sample_2" else "tie")

    if w1 == w2:
        final_winner = w1
        position_bias = False
    elif "tie" in (w1, w2):
        final_winner = w1 if w2 == "tie" else w2
        position_bias = False
    else:
        final_winner = "tie"
        position_bias = True

    return {
        "winner": final_winner,
        "position_bias_detected": position_bias,
        "pass_ab_winner": w1,
        "pass_ba_winner": w2,
        "reason_ab": str(res_ab.get("reason", "")),
        "reason_ba": str(res_ba.get("reason", "")),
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
    genre: Genre = "general",
    config: JudgeConfig | None = None,
    llm_caller=call_llm_json,
) -> dict[str, Any]:
    """Evaluate Before/After meaning preservation via vendored yomiyasu_diff + optional LLM gate."""
    local_res = check_revision_meaning_preservation(original_text, revised_text, genre=genre)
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
        f"【想定ジャンル】: {genre}\n"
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
