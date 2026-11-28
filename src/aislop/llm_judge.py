"""Bias-controlled LLM-as-a-Judge module supporting Gemini, OpenAI, Anthropic, and Ollama.

Implements position-bias mitigation (A/B order swapping) and anti-verbosity/formatting
instructions from Zheng et al. (NeurIPS 2023) and LREC 2026 findings.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from aislop.models import DocumentReport, SpanFinding, score_to_grade

JudgeProvider = Literal["auto", "gemini", "openai", "anthropic", "ollama"]

_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-20250514",
    "ollama": "qwen2.5:7b",
}


@dataclass
class JudgeConfig:
    provider: JudgeProvider = "auto"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    timeout_seconds: float = 60.0

    def resolve(self) -> tuple[str, str, str | None, str | None]:
        """Return (provider, model, api_key, base_url)."""
        prov = self.provider
        if prov == "auto":
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
                prov = "gemini"
            elif os.environ.get("OPENAI_API_KEY"):
                prov = "openai"
            elif os.environ.get("ANTHROPIC_API_KEY"):
                prov = "anthropic"
            else:
                raise ValueError(
                    "LLM採点（--judge auto）用のAPIキーが見つかりません。"
                    "GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY を設定するか、"
                    "--judge ollama を指定してください。"
                )

        model = self.model or _DEFAULT_MODELS[prov]
        key = self.api_key
        if key is None:
            if prov == "gemini":
                key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            elif prov == "openai":
                key = os.environ.get("OPENAI_API_KEY")
            elif prov == "anthropic":
                key = os.environ.get("ANTHROPIC_API_KEY")

        if prov in ("gemini", "openai", "anthropic") and not key and not self.base_url:
            raise ValueError(f"--judge {prov} には対応するAPIキー環境変数の設定が必要です。")

        return prov, model, key, self.base_url


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Robustly extract a JSON object from an LLM response."""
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
    """Send a structured JSON evaluation request to the configured LLM provider."""
    prov, model, key, base_url = config.resolve()

    with httpx.Client(timeout=config.timeout_seconds) as client:
        if prov == "gemini":
            root = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
            url = f"{root}/models/{model}:generateContent"
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            }
            resp = client.post(url, params={"key": key}, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return _extract_json_object(text)

        if prov == "openai":
            root = (base_url or "https://api.openai.com/v1").rstrip("/")
            url = f"{root}/chat/completions"
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            payload = {
                "model": model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
            return _extract_json_object(text)

        if prov == "anthropic":
            root = (base_url or "https://api.anthropic.com/v1").rstrip("/")
            url = f"{root}/messages"
            headers = {
                "x-api-key": key or "",
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            payload = {
                "model": model,
                "max_tokens": 2048,
                "temperature": 0.0,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            text = resp.json()["content"][0]["text"]
            return _extract_json_object(text)

        if prov == "ollama":
            root = (base_url or "http://localhost:11434").rstrip("/")
            url = f"{root}/api/chat"
            payload = {
                "model": model,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.0},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            text = resp.json()["message"]["content"]
            return _extract_json_object(text)

    raise ValueError(f"Unsupported provider: {prov}")


_SINGLE_DOC_SYSTEM_PROMPT = """あなたは言語学・編集実務に精通した「AIっぽさ（AI Slop）」の厳格な評価者です。
与えられたテキストを採点ルーブリック（各項目 0.0〜2.0点、高いほど自然で人間らしい）に従って評価し、JSONのみを返してください。

【採点バイアス防止の厳守ルール】
1. 文章の長さ、見出し（#）や箇条書き（・/-）の多さ、太字の多さで絶対に加点してはいけません。むしろ場面に不要な箇条書き化は減点対象です。
2. 漢字の多さだけで不当に減点せず、「動詞で書ける箇所を不自然に名詞化しているか」「英語の直訳調（モノ主語＋可能にする等）か」を見てください。
3. 表面上「です・ます」が正しくても、指定されたジャンルや相手との関係性（親しい相手なのに他人行儀、取引先依頼なのに配慮不足など）とズレていれば J3 を減点してください。
4. 減点した場合は必ず本文中の具体的な該当箇所（excerpt）を抜き出してください。"""


def apply_llm_judge_to_document(
    text: str,
    report: DocumentReport,
    config: JudgeConfig,
    task_prompt: str = "",
    llm_caller=call_llm_json,
) -> DocumentReport:
    """Enrich a local DocumentReport with LLM-as-a-Judge scores (especially U3, J1, J3)."""
    is_ja = report.language == "ja"
    criteria_desc = [
        "U1: 定番フレーズ・『AではなくB』対比構文・不要な太字箇条書きへの依存がないか (0-2)",
        "U2: 言葉選びが予定調和すぎず、文の長短やリズムに自然なメリハリがあるか (0-2)",
        "U3: よけいな持ち上げ・前置きがなく、言い換えの水増しではない具体的な中身があるか (0-2)",
    ]
    if is_ja:
        criteria_desc.extend(
            [
                "J1: 英語の直訳調（モノが人を〜可能にする等）や不要な代名詞（私・あなた・それ）の連発がないか (0-2)",
                "J2: 漢字の名詞詰め込み、意味の曖昧な比喩動詞（解像度等）、冗長な文末の連続がないか (0-2)",
                "J3: 相手との関係性・場面に合った自然な敬語と距離感・配慮があるか (0-2)",
            ]
        )

    user_prompt = (
        f"【想定ジャンル】: {report.genre}\n"
        f"【想定読者・場面】: {report.audience or '指定なし（一般的な読み手）'}\n"
        f"【元の依頼プロンプト】: {task_prompt or '指定なし'}\n\n"
        f"【評価対象項目】:\n" + "\n".join(f"- {c}" for c in criteria_desc) + "\n\n"
        "以下のJSON形式で出力してください:\n"
        "{\n"
        '  "quality_gate_passed": true,\n'
        '  "quality_gate_issues": [],\n'
        '  "scores": {"U1": 2.0, "U2": 2.0, "U3": 2.0'
        + (', "J1": 2.0, "J2": 2.0, "J3": 2.0' if is_ja else "")
        + "},\n"
        '  "summaries": {"U3": "講評..."},\n'
        '  "findings": [\n'
        '    {"criterion_id": "U3", "label": "短い問題名", "excerpt": "本文からの抜粋", '
        '"message": "理由", "suggestion": "改善案"}\n'
        "  ]\n"
        "}\n\n"
        f"--- 対象テキスト ---\n{text}\n--- ここまで ---"
    )

    result = llm_caller(_SINGLE_DOC_SYSTEM_PROMPT, user_prompt, config)
    report.llm_judge = result

    # Update Quality Gate if LLM detected instruction/factuality failure
    if not result.get("quality_gate_passed", True):
        report.quality_gate.passed = False
        report.quality_gate.source = "llm_judge"
        for issue in result.get("quality_gate_issues", []):
            report.quality_gate.issues.append(str(issue))

    # Blend scores: for semantic/pragmatic criteria (U3, J1, J3), give LLM judge 65% weight;
    # for statistical/surface criteria (U1, U2, J2), give local deterministic metrics 65% weight.
    llm_scores: dict[str, Any] = result.get("scores", {})
    llm_summaries: dict[str, Any] = result.get("summaries", {})
    semantic_heavy = {"U3", "J1", "J3"}

    for cid, c_obj in report.criteria.items():
        if cid in llm_scores:
            raw_llm = max(0.0, min(2.0, float(llm_scores[cid])))
            w_llm = 0.65 if cid in semantic_heavy else 0.35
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
        cid = str(f.get("criterion_id", "U3"))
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


_PAIRWISE_SYSTEM_PROMPT = """あなたは文章の「自然さ・AI臭さのなさ・場面への適合」を比較判定する評価者です。
提示される2つの候補（Sample_1 と Sample_2）を比較し、実際に人間がそのまま使いたい自然な文章を選び、JSONのみを返してください。
【厳守ルール】
- 文字数の多さや、見出し・箇条書き・太字装飾の多さで有利にしてはいけません。
- 不要な前置き・持ち上げ、直訳調（モノ主語）、同じ内容の言い換え水増し、相手との距離感のズレがある方を減点してください。"""


def judge_pairwise_position_swapped(
    text_a: str,
    text_b: str,
    config: JudgeConfig,
    *,
    genre: str = "general",
    audience: str = "",
    task_prompt: str = "",
    llm_caller=call_llm_json,
) -> dict[str, Any]:
    """Compare Text A vs Text B twice with swapped order (Zheng et al., NeurIPS 2023)."""

    def _build_prompt(s1: str, s2: str) -> str:
        return (
            f"【想定ジャンル】: {genre}\n"
            f"【想定読者・場面】: {audience or '指定なし'}\n"
            f"【依頼内容】: {task_prompt or '指定なし'}\n\n"
            "出力JSON形式:\n"
            '{"winner": "Sample_1" または "Sample_2" または "tie", "reason": "簡潔な判定理由"}\n\n'
            f"=== Sample_1 ===\n{s1}\n\n=== Sample_2 ===\n{s2}"
        )

    # Pass 1: (A, B)
    res_ab = llm_caller(_PAIRWISE_SYSTEM_PROMPT, _build_prompt(text_a, text_b), config)
    w1_raw = str(res_ab.get("winner", "tie"))
    w1 = "A" if w1_raw == "Sample_1" else ("B" if w1_raw == "Sample_2" else "tie")

    # Pass 2: (B, A)
    res_ba = llm_caller(_PAIRWISE_SYSTEM_PROMPT, _build_prompt(text_b, text_a), config)
    w2_raw = str(res_ba.get("winner", "tie"))
    w2 = "B" if w2_raw == "Sample_1" else ("A" if w2_raw == "Sample_2" else "tie")

    if w1 == w2:
        final_winner = w1
        position_bias = False
    elif "tie" in (w1, w2):
        final_winner = w1 if w2 == "tie" else w2
        position_bias = False
    else:
        # Judge flipped winner when order flipped -> classic position bias!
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
