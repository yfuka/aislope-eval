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


def call_llm_json(system_prompt: str, user_prompt: str, config: JudgeConfig) -> dict[str, Any]:
    ep_cfg = config.to_endpoint_config(system_prompt)
    gen = generate_text_from_api(user_prompt, ep_cfg, json_mode=True)
    return _extract_json_object(gen.text)


_SINGLE_DOC_SYSTEM_PROMPT = """あなたは言語学・編集実務に精通した、日本語ネイティブにとっての「読みやすさ（わかりやすさ）」の評価者です。
文法上は誤っていない文章であっても、読み手に余計な認知負荷や引っかかりを与える箇所を見抜き、採点ルーブリック（各項目 0.0〜2.0点、高いほど読みやすい）に従ってJSONのみを返してください。

【採点バイアス防止の厳守ルール】
1. 文章の長さ、見出し（#）や箇条書き（・/-）の多さ、太字の多さで絶対に加点してはいけません。流れを分断する不要な装飾は L3 で減点してください。
2. 漢字の多さや専門用語の反復だけで不当に減点しないでください。技術文書や専門家向け文章では、正確な専門用語の統一や簡潔な短文揃い、自然な無生物主語（例：本APIはJSONを返す）は読みやすさにつながります。
3. 「直しすぎ」禁止：文脈上自然で一読してスッと意味が取れる表現まで、好みの問題で減点しないでください。
4. 二重減点禁止：同じ問題箇所を複数軸で重複減点せず、最も当てはまる1軸（L1〜L4 または P1）だけに記録してください。
5. 減点した場合は必ず本文中の具体的な該当箇所（excerpt）を抜き出してください。"""


def apply_llm_judge_to_document(
    text: str,
    report: DocumentReport,
    config: JudgeConfig,
    task_prompt: str = "",
    llm_caller=call_llm_json,
) -> DocumentReport:
    has_p1 = "P1" in report.criteria
    criteria_desc = [
        "L1 (語句・表記の明瞭さ): 曖昧な比喩、不自然な直訳語・造語、不要な抽象語、表記揺れや漢字過多による引っかかりがないか (0-2)",
        "L2 (文構造の読みやすさ): 過長文、主述のねじれ、係り受けの曖昧さ、不自然なモノ主語、名詞詰め込み、単調な文末連続がないか (0-2)",
        "L3 (つながり・流れ): 指示語(これ・それ)の参照先不明、必要な主語や前提の欠落、接続詞の過剰・飛躍、流れを壊す装飾がないか (0-2)",
        "L4 (簡潔さ): 回りくどい表現(〜することが可能等)、重複表現、過剰な否定対比、言い換え水増し、不要な前置き・締めがないか (0-2)",
    ]
    if has_p1:
        criteria_desc.append(
            "P1 (場面・読者への適合): 指定された相手との関係性・読者レベル・ジャンルに合った自然な敬語・距離感・文体になっているか (0-2)"
        )

    score_template = '{"L1": 2.0, "L2": 2.0, "L3": 2.0, "L4": 2.0' + (', "P1": 2.0}' if has_p1 else "}")
    user_prompt = (
        f"【想定ジャンル】: {report.genre}\n"
        f"【想定読者・場面】: {report.audience or '指定なし（一般的なネイティブ読者）'}\n"
        f"【元の依頼プロンプト】: {task_prompt or '指定なし'}\n\n"
        "【評価対象項目】:\n" + "\n".join(f"- {c}" for c in criteria_desc) + "\n\n"
        "以下のJSON形式で出力してください:\n"
        "{\n"
        '  "quality_gate_passed": true,\n'
        '  "quality_gate_issues": [],\n'
        f'  "scores": {score_template},\n'
        '  "summaries": {"L2": "講評..."},\n'
        '  "findings": [\n'
        '    {"criterion_id": "L2", "label": "短い問題名", "excerpt": "本文からの抜粋", '
        '"message": "読みづらさの理由", "suggestion": "読みやすい改善案"}\n'
        "  ]\n"
        "}\n\n"
        f"--- 対象テキスト ---\n{text}\n--- ここまで ---"
    )

    result = llm_caller(_SINGLE_DOC_SYSTEM_PROMPT, user_prompt, config)
    report.llm_judge = result

    if not result.get("quality_gate_passed", True):
        report.quality_gate.passed = False
        report.quality_gate.source = "llm_judge"
        for issue in result.get("quality_gate_issues", []):
            report.quality_gate.issues.append(str(issue))

    llm_scores: dict[str, Any] = result.get("scores", {})
    llm_summaries: dict[str, Any] = result.get("summaries", {})
    llm_weights = {
        "L1": 0.55,
        "L2": 0.55,
        "L3": 0.65,
        "L4": 0.45,
        "P1": 0.65,
    }

    for cid, c_obj in report.criteria.items():
        if cid in llm_scores:
            raw_llm = max(0.0, min(2.0, float(llm_scores[cid])))
            w_llm = llm_weights.get(cid, 0.50)
            blended = round(c_obj.score * (1.0 - w_llm) + raw_llm * w_llm, 2)
            c_obj.metrics["local_score"] = c_obj.score
            c_obj.metrics["llm_judge_score"] = raw_llm
            c_obj.score = blended
            c_obj.grade = score_to_grade(blended)
            c_obj.slop_intensity = round((1.0 - blended / 2.0) * 100.0, 1)
            c_obj.source = "hybrid"
            if cid in llm_summaries and llm_summaries[cid]:
                c_obj.summary = str(llm_summaries[cid])

    for f in result.get("findings", [])[:8]:
        cid = str(f.get("criterion_id", "L2"))
        excerpt = str(f.get("excerpt", "")).strip()
        pos = text.find(excerpt[:20]) if excerpt else -1
        line_no = text[:pos].count("\n") + 1 if pos >= 0 else 1
        report.findings.append(
            SpanFinding(
                criterion_id=cid,
                rule_id="llm_judge_span",
                label=str(f.get("label", "LLM採点指摘")),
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
