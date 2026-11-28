"""Unified multi-provider LLM client for text generation and LLM-as-a-Judge."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv

ProviderName = Literal["gemini", "openai", "anthropic", "ollama"]
AutoOrProvider = Literal["auto", "gemini", "openai", "anthropic", "ollama"]

DEFAULT_MODELS: dict[ProviderName, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-20250514",
    "ollama": "qwen2.5:7b",
}


def ensure_dotenv_loaded(dotenv_path: str | Path | None = None) -> None:
    """Load variables from `.env` in CWD (without overriding already-exported shell env vars)."""
    if dotenv_path is not None:
        load_dotenv(dotenv_path=Path(dotenv_path), override=False)
    else:
        cwd_env = Path.cwd() / ".env"
        if cwd_env.exists():
            load_dotenv(dotenv_path=cwd_env, override=False)


def resolve_api_key(provider: ProviderName, explicit_key: str | None = None, api_key_env: str | None = None) -> str | None:
    ensure_dotenv_loaded()
    if explicit_key:
        return explicit_key
    if api_key_env:
        return os.environ.get(api_key_env)
    if provider == "gemini":
        return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if provider == "openai":
        return os.environ.get("OPENAI_API_KEY")
    if provider == "anthropic":
        return os.environ.get("ANTHROPIC_API_KEY")
    return None


def resolve_base_url(provider: ProviderName, explicit_base_url: str | None = None) -> str | None:
    ensure_dotenv_loaded()
    if explicit_base_url:
        return explicit_base_url
    if provider == "openai":
        return os.environ.get("OPENAI_BASE_URL") or None
    if provider == "ollama":
        return os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST") or None
    return None


def detect_available_provider() -> ProviderName:
    ensure_dotenv_loaded()
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    raise ValueError(
        "利用可能なAPIキー環境変数が見つかりません。"
        "GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY のいずれかを設定するか、"
        "ollama:... を指定してください。"
    )


@dataclass
class ModelEndpointConfig:
    provider: AutoOrProvider = "auto"
    model: str | None = None
    label: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    base_url: str | None = None
    temperature: float = 0.7
    max_tokens: int = 1024
    system_prompt: str = ""
    timeout_seconds: float = 90.0

    @classmethod
    def from_target_spec(
        cls,
        spec: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_prompt: str = "",
        timeout_seconds: float = 90.0,
    ) -> ModelEndpointConfig:
        custom_label: str | None = None
        if "=" in spec:
            spec, custom_label = spec.split("=", 1)

        parts = spec.split(":", 1)
        if len(parts) == 2 and parts[0].lower() in ("gemini", "openai", "anthropic", "ollama"):
            prov: AutoOrProvider = parts[0].lower()  # type: ignore[assignment]
            model_name = parts[1].strip() or None
        elif spec.lower() in ("auto", "gemini", "openai", "anthropic", "ollama"):
            prov = spec.lower()  # type: ignore[assignment]
            model_name = None
        else:
            raise ValueError(
                f"モデルの指定形式が不正です: '{spec}'。"
                "'gemini:gemini-2.5-flash'、'openai:gpt-4o-mini'、'anthropic:claude-sonnet-4-20250514'、"
                "'ollama:qwen2.5:7b' のように 'プロバイダ:モデル名' で指定してください。"
            )

        return cls(
            provider=prov,
            model=model_name,
            label=custom_label,
            api_key=api_key,
            api_key_env=api_key_env,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            timeout_seconds=timeout_seconds,
        )

    def resolve(self) -> tuple[ProviderName, str, str | None, str | None, str]:
        prov: ProviderName = (
            detect_available_provider() if self.provider == "auto" else self.provider
        )
        model = self.model or DEFAULT_MODELS[prov]
        key = resolve_api_key(prov, self.api_key, self.api_key_env)
        effective_base_url = resolve_base_url(prov, self.base_url)
        if prov in ("gemini", "openai", "anthropic") and not key and not effective_base_url:
            env_hint = {
                "gemini": "GEMINI_API_KEY または GOOGLE_API_KEY",
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
            }[prov]
            raise ValueError(f"{prov} の呼び出しには環境変数（または .env ファイルの） {env_hint} の設定が必要です。")
        label = self.label or f"{prov}:{model}"
        return prov, model, key, effective_base_url, label


@dataclass
class GenerationResult:
    text: str
    provider: str
    model: str
    label: str
    latency_ms: int
    temperature: float
    timestamp_utc: str
    usage: dict[str, Any] = field(default_factory=dict)


def generate_text_from_api(
    user_prompt: str,
    config: ModelEndpointConfig,
    *,
    json_mode: bool = False,
) -> GenerationResult:
    prov, model, key, base_url, label = config.resolve()
    sys_prompt = config.system_prompt.strip()
    t0 = time.perf_counter()

    with httpx.Client(timeout=config.timeout_seconds) as client:
        if prov == "gemini":
            root = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
            url = f"{root}/models/{model}:generateContent"
            gen_cfg: dict[str, Any] = {
                "temperature": config.temperature,
                "maxOutputTokens": config.max_tokens,
            }
            if json_mode:
                gen_cfg["responseMimeType"] = "application/json"
            payload: dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": gen_cfg,
            }
            if sys_prompt:
                payload["systemInstruction"] = {"parts": [{"text": sys_prompt}]}
            resp = client.post(url, params={"key": key}, json=payload)
            resp.raise_for_status()
            body = resp.json()
            parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts)
            usage = body.get("usageMetadata", {})

        elif prov == "openai":
            root = (base_url or "https://api.openai.com/v1").rstrip("/")
            url = f"{root}/chat/completions"
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            messages: list[dict[str, str]] = []
            if sys_prompt:
                messages.append({"role": "system", "content": sys_prompt})
            messages.append({"role": "user", "content": user_prompt})
            payload = {
                "model": model,
                "temperature": config.temperature,
                "max_tokens": config.max_tokens,
                "messages": messages,
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
            text = body["choices"][0]["message"]["content"] or ""
            usage = body.get("usage", {})

        elif prov == "anthropic":
            root = (base_url or "https://api.anthropic.com/v1").rstrip("/")
            url = f"{root}/messages"
            headers = {
                "x-api-key": key or "",
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            payload = {
                "model": model,
                "max_tokens": config.max_tokens,
                "temperature": config.temperature,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            if sys_prompt:
                payload["system"] = sys_prompt
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
            blocks = body.get("content", [])
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            usage = body.get("usage", {})

        elif prov == "ollama":
            root = (base_url or "http://localhost:11434").rstrip("/")
            url = f"{root}/api/chat"
            messages = []
            if sys_prompt:
                messages.append({"role": "system", "content": sys_prompt})
            messages.append({"role": "user", "content": user_prompt})
            payload = {
                "model": model,
                "stream": False,
                "options": {
                    "temperature": config.temperature,
                    "num_predict": config.max_tokens,
                },
                "messages": messages,
            }
            if json_mode:
                payload["format"] = "json"
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            body = resp.json()
            text = body.get("message", {}).get("content", "")
            usage = {
                "prompt_eval_count": body.get("prompt_eval_count"),
                "eval_count": body.get("eval_count"),
            }
        else:
            raise ValueError(f"未対応のプロバイダです: {prov}")

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return GenerationResult(
        text=text,
        provider=prov,
        model=model,
        label=label,
        latency_ms=elapsed_ms,
        temperature=config.temperature,
        timestamp_utc=now_iso,
        usage=usage,
    )
