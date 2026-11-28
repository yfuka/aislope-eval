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
CloudProviderName = Literal["gemini", "openai", "anthropic"]

CLOUD_PROVIDERS: tuple[CloudProviderName, ...] = ("gemini", "openai", "anthropic")

PROVIDER_LABELS: dict[ProviderName, str] = {
    "gemini": "Google (Gemini)",
    "openai": "OpenAI",
    "anthropic": "Anthropic (Claude)",
    "ollama": "Ollama (ローカル)",
}

ANTHROPIC_REQUIRED_DEFAULT_MAX_TOKENS = 8192

REASONING_EFFORT_CHOICES: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)


@dataclass(frozen=True)
class ModelPreset:
    """Metadata for a curated major model option shown in the GUI and CLI."""

    provider: ProviderName
    model_id: str
    display_name: str
    description: str
    reasoning_efforts: tuple[str, ...] = ()

    @property
    def spec(self) -> str:
        return f"{self.provider}:{self.model_id}"


MODEL_CATALOG: dict[ProviderName, tuple[ModelPreset, ...]] = {
    "gemini": (
        ModelPreset(
            provider="gemini",
            model_id="gemini-4-carbon",
            display_name="Gemini 4 Carbon",
            description="最上位・深層推論フラッグシップ",
            reasoning_efforts=("low", "medium", "high", "xhigh"),
        ),
        ModelPreset(
            provider="gemini",
            model_id="gemini-4-neon",
            display_name="Gemini 4 Neon",
            description="フロンティア級・高速完了",
            reasoning_efforts=("minimal", "low", "medium", "high", "xhigh"),
        ),
        ModelPreset(
            provider="gemini",
            model_id="gemini-4-argon",
            display_name="Gemini 4 Argon",
            description="効率重視フロンティア推論",
            reasoning_efforts=("low", "medium", "high", "xhigh"),
        ),
        ModelPreset(
            provider="gemini",
            model_id="gemini-4-hydrogen",
            display_name="Gemini 4 Hydrogen",
            description="高速・日常＆コーディング向け",
            reasoning_efforts=("minimal", "low", "medium", "high", "xhigh"),
        ),
        ModelPreset(
            provider="gemini",
            model_id="gemini-3.8-flash",
            display_name="Gemini 3.8 Flash",
            description="高知能 Flash（バランス型・既定）",
            reasoning_efforts=("low", "medium", "high"),
        ),
        ModelPreset(
            provider="gemini",
            model_id="gemini-3.6-flash",
            display_name="Gemini 3.6 Flash",
            description="高速・汎用 Flash",
            reasoning_efforts=("minimal", "low", "medium", "high"),
        ),
        ModelPreset(
            provider="gemini",
            model_id="gemini-3.5-flash-lite",
            display_name="Gemini 3.5 Flash-Lite",
            description="最軽量・低コスト高スループット",
            reasoning_efforts=("minimal", "low", "medium", "high"),
        ),
    ),
    "openai": (
        ModelPreset(
            provider="openai",
            model_id="gpt-6.2-astra",
            display_name="GPT-6.2 Astra",
            description="最上位フラッグシップ・高度な推論",
            reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        ),
        ModelPreset(
            provider="openai",
            model_id="gpt-6.2-sol",
            display_name="GPT-6.2 Sol",
            description="バランス主力フラッグシップ（既定）",
            reasoning_efforts=("low", "medium", "high", "xhigh"),
        ),
        ModelPreset(
            provider="openai",
            model_id="gpt-6.1-terra",
            display_name="GPT-6.1 Terra",
            description="高速・効率・自然な文章生成",
            reasoning_efforts=("low", "medium", "high"),
        ),
        ModelPreset(
            provider="openai",
            model_id="gpt-6-luna",
            display_name="GPT-6 Luna",
            description="最軽量・低コスト高スループット",
            reasoning_efforts=("none", "minimal", "low", "medium", "high"),
        ),
    ),
    "anthropic": (
        ModelPreset(
            provider="anthropic",
            model_id="claude-fable-5-2",
            display_name="Claude Fable 5.2",
            description="最上位推論フラッグシップ",
            reasoning_efforts=("low", "medium", "high", "max"),
        ),
        ModelPreset(
            provider="anthropic",
            model_id="claude-opus-5-5",
            display_name="Claude Opus 5.5",
            description="高性能フラッグシップ（複雑な業務向け）",
            reasoning_efforts=("low", "medium", "high", "max"),
        ),
        ModelPreset(
            provider="anthropic",
            model_id="claude-sonnet-5-5",
            display_name="Claude Sonnet 5.5",
            description="速度と知能のバランス主力（既定）",
            reasoning_efforts=("low", "medium", "high", "max"),
        ),
        ModelPreset(
            provider="anthropic",
            model_id="claude-haiku-5-5",
            display_name="Claude Haiku 5.5",
            description="最速・低コストモデル",
            reasoning_efforts=("low", "medium", "high"),
        ),
    ),
    "ollama": (
        ModelPreset(
            provider="ollama",
            model_id="qwen2.5:7b",
            display_name="Qwen 2.5 7B",
            description="日本語に強い定番ローカルモデル（既定）",
        ),
        ModelPreset(
            provider="ollama",
            model_id="gemma3:12b",
            display_name="Gemma 3 12B",
            description="自然な文章生成向けローカルモデル",
        ),
    ),
}

DEFAULT_MODELS: dict[ProviderName, str] = {
    "gemini": "gemini-3.8-flash",
    "openai": "gpt-6.2-sol",
    "anthropic": "claude-sonnet-5-5",
    "ollama": "qwen2.5:7b",
}


def list_model_presets(provider: ProviderName | None = None) -> list[ModelPreset]:
    """Return curated model presets for one provider or all providers."""
    if provider is not None:
        return list(MODEL_CATALOG.get(provider, ()))
    presets: list[ModelPreset] = []
    for prov in ("gemini", "openai", "anthropic", "ollama"):
        presets.extend(MODEL_CATALOG[prov])
    return presets


def get_provider_model_options(provider: ProviderName) -> dict[str, str]:
    """Build `{model_id: human_label}` mapping for GUI dropdown selectors."""
    return {
        preset.model_id: f"{preset.display_name} ({preset.model_id}) — {preset.description}"
        for preset in MODEL_CATALOG.get(provider, ())
    }


def ensure_dotenv_loaded(dotenv_path: str | Path | None = None) -> None:
    """Load variables from `.env` in CWD (without overriding already-exported shell env vars)."""
    if dotenv_path is not None:
        load_dotenv(dotenv_path=Path(dotenv_path), override=False)
    else:
        cwd_env = Path.cwd() / ".env"
        if cwd_env.exists():
            load_dotenv(dotenv_path=cwd_env, override=False)


def resolve_api_key(
    provider: ProviderName,
    explicit_key: str | None = None,
    api_key_env: str | None = None,
) -> str | None:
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


def is_provider_configured(provider: ProviderName) -> bool:
    """Return whether credentials (or local runtime) are available for the provider."""
    if provider == "ollama":
        return True
    if resolve_api_key(provider):
        return True
    return bool(resolve_base_url(provider))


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


def _normalize_provider_alias(raw: str) -> str:
    lowered = raw.strip().lower()
    if lowered == "google":
        return "gemini"
    return lowered


def _normalize_effort_value(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if not cleaned or cleaned == "default":
        return None
    return cleaned


def _map_gemini_thinking_level(effort: str) -> str:
    if effort == "max":
        return "xhigh"
    if effort == "none":
        return "minimal"
    return effort


def _map_anthropic_effort(effort: str) -> str:
    if effort in ("none", "minimal"):
        return "low"
    if effort == "xhigh":
        return "max"
    return effort


def _deep_merge(target: dict[str, Any], overrides: dict[str, Any]) -> None:
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], val)
        else:
            target[key] = val


@dataclass
class ModelEndpointConfig:
    """Configuration for a target LLM endpoint.

    All inference parameters default to ``None``, which preserves each model/API's
    native default values (parameters are only sent in the API payload when explicitly
    customized). The sole protocol-level exception is Anthropic's mandatory ``max_tokens``
    field, which falls back to ``ANTHROPIC_REQUIRED_DEFAULT_MAX_TOKENS`` when unset.
    """

    provider: AutoOrProvider = "auto"
    model: str | None = None
    label: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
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
    system_prompt: str = ""
    timeout_seconds: float = 120.0

    def inference_params_summary(self) -> dict[str, Any]:
        """Return only explicitly customized (non-default) inference parameters."""
        summary: dict[str, Any] = {}
        if self.temperature is not None:
            summary["temperature"] = self.temperature
        if self.top_p is not None:
            summary["top_p"] = self.top_p
        if self.top_k is not None:
            summary["top_k"] = self.top_k
        if self.max_tokens is not None:
            summary["max_tokens"] = self.max_tokens
        effort = _normalize_effort_value(self.reasoning_effort)
        if effort is not None:
            summary["reasoning_effort"] = effort
        if self.seed is not None:
            summary["seed"] = self.seed
        if self.frequency_penalty is not None:
            summary["frequency_penalty"] = self.frequency_penalty
        if self.presence_penalty is not None:
            summary["presence_penalty"] = self.presence_penalty
        if self.extra_params:
            summary["extra_params"] = dict(self.extra_params)
        return summary

    @classmethod
    def from_target_spec(
        cls,
        spec: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        seed: int | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        extra_params: dict[str, Any] | None = None,
        system_prompt: str = "",
        timeout_seconds: float = 120.0,
    ) -> ModelEndpointConfig:
        custom_label: str | None = None
        if "=" in spec:
            spec, custom_label = spec.split("=", 1)

        parts = spec.split(":", 1)
        head_norm = _normalize_provider_alias(parts[0])
        spec_norm = _normalize_provider_alias(spec)

        if len(parts) == 2 and head_norm in ("gemini", "openai", "anthropic", "ollama"):
            prov: AutoOrProvider = head_norm  # type: ignore[assignment]
            model_name = parts[1].strip() or None
        elif spec_norm in ("auto", "gemini", "openai", "anthropic", "ollama"):
            prov = spec_norm  # type: ignore[assignment]
            model_name = None
        else:
            raise ValueError(
                f"モデルの指定形式が不正です: '{spec}'。"
                "'gemini:gemini-3.8-flash'、'openai:gpt-6.2-sol'、'anthropic:claude-sonnet-5-5'、"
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
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            reasoning_effort=_normalize_effort_value(reasoning_effort),
            seed=seed,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            extra_params=dict(extra_params) if extra_params else {},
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
class PreparedAPIRequest:
    """Resolved HTTP request parameters for a provider API call."""

    provider: ProviderName
    model: str
    label: str
    url: str
    headers: dict[str, str]
    params: dict[str, Any]
    payload: dict[str, Any]


@dataclass
class GenerationResult:
    text: str
    provider: str
    model: str
    label: str
    latency_ms: int
    temperature: float | None
    timestamp_utc: str
    usage: dict[str, Any] = field(default_factory=dict)
    inference_params: dict[str, Any] = field(default_factory=dict)


def build_api_request(
    user_prompt: str,
    config: ModelEndpointConfig,
    *,
    json_mode: bool = False,
) -> PreparedAPIRequest:
    """Construct provider-specific URL, headers, query params, and JSON payload.

    Inference parameters set to ``None`` are omitted so each model uses its own
    API default behavior (critical for modern reasoning models such as GPT-6,
    Claude 5.5/5.2, and Gemini 4).
    """
    prov, model, key, base_url, label = config.resolve()
    sys_prompt = config.system_prompt.strip()
    effort = _normalize_effort_value(config.reasoning_effort)

    headers: dict[str, str] = {}
    params: dict[str, Any] = {}

    if prov == "gemini":
        root = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{root}/models/{model}:generateContent"
        if key:
            params["key"] = key
        gen_cfg: dict[str, Any] = {}
        if config.temperature is not None:
            gen_cfg["temperature"] = config.temperature
        if config.top_p is not None:
            gen_cfg["topP"] = config.top_p
        if config.top_k is not None:
            gen_cfg["topK"] = config.top_k
        if config.max_tokens is not None:
            gen_cfg["maxOutputTokens"] = config.max_tokens
        if config.seed is not None:
            gen_cfg["seed"] = config.seed
        if config.frequency_penalty is not None:
            gen_cfg["frequencyPenalty"] = config.frequency_penalty
        if config.presence_penalty is not None:
            gen_cfg["presencePenalty"] = config.presence_penalty
        if effort is not None:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": _map_gemini_thinking_level(effort)}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        }
        if gen_cfg:
            payload["generationConfig"] = gen_cfg
        if sys_prompt:
            payload["systemInstruction"] = {"parts": [{"text": sys_prompt}]}
        if config.extra_params:
            _deep_merge(payload, config.extra_params)

    elif prov == "openai":
        root = (base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{root}/chat/completions"
        if key:
            headers["Authorization"] = f"Bearer {key}"
        messages: list[dict[str, str]] = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": user_prompt})
        payload = {
            "model": model,
            "messages": messages,
        }
        if config.temperature is not None:
            payload["temperature"] = config.temperature
        if config.top_p is not None:
            payload["top_p"] = config.top_p
        if config.max_tokens is not None:
            payload["max_completion_tokens"] = config.max_tokens
        if effort is not None:
            payload["reasoning_effort"] = effort
        if config.seed is not None:
            payload["seed"] = config.seed
        if config.frequency_penalty is not None:
            payload["frequency_penalty"] = config.frequency_penalty
        if config.presence_penalty is not None:
            payload["presence_penalty"] = config.presence_penalty
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if config.extra_params:
            _deep_merge(payload, config.extra_params)

    elif prov == "anthropic":
        root = (base_url or "https://api.anthropic.com/v1").rstrip("/")
        url = f"{root}/messages"
        headers = {
            "x-api-key": key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        effective_max_tokens = (
            config.max_tokens
            if config.max_tokens is not None
            else ANTHROPIC_REQUIRED_DEFAULT_MAX_TOKENS
        )
        payload = {
            "model": model,
            "max_tokens": effective_max_tokens,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if sys_prompt:
            payload["system"] = sys_prompt
        if config.temperature is not None:
            payload["temperature"] = config.temperature
        if config.top_p is not None:
            payload["top_p"] = config.top_p
        if config.top_k is not None:
            payload["top_k"] = config.top_k
        if effort is not None:
            payload["output_config"] = {"effort": _map_anthropic_effort(effort)}
        if config.extra_params:
            _deep_merge(payload, config.extra_params)

    elif prov == "ollama":
        root = (base_url or "http://localhost:11434").rstrip("/")
        url = f"{root}/api/chat"
        messages = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": user_prompt})
        options: dict[str, Any] = {}
        if config.temperature is not None:
            options["temperature"] = config.temperature
        if config.top_p is not None:
            options["top_p"] = config.top_p
        if config.top_k is not None:
            options["top_k"] = config.top_k
        if config.max_tokens is not None:
            options["num_predict"] = config.max_tokens
        if config.seed is not None:
            options["seed"] = config.seed
        if config.frequency_penalty is not None:
            options["frequency_penalty"] = config.frequency_penalty
        if config.presence_penalty is not None:
            options["presence_penalty"] = config.presence_penalty
        payload = {
            "model": model,
            "stream": False,
            "messages": messages,
        }
        if options:
            payload["options"] = options
        if json_mode:
            payload["format"] = "json"
        if config.extra_params:
            _deep_merge(payload, config.extra_params)

    else:
        raise ValueError(f"未対応のプロバイダです: {prov}")

    return PreparedAPIRequest(
        provider=prov,
        model=model,
        label=label,
        url=url,
        headers=headers,
        params=params,
        payload=payload,
    )


def _raise_for_status_with_detail(resp: httpx.Response, provider: str, model: str) -> None:
    if not resp.is_error:
        return
    detail = ""
    try:
        err_json = resp.json()
        if isinstance(err_json, dict):
            err_obj = err_json.get("error")
            if isinstance(err_obj, dict):
                detail = str(err_obj.get("message") or err_obj)
            elif err_obj:
                detail = str(err_obj)
            elif "message" in err_json:
                detail = str(err_json["message"])
    except Exception:
        detail = resp.text[:300].strip()
    if not detail:
        detail = resp.text[:300].strip()
    msg = f"{provider}:{model} API エラー (HTTP {resp.status_code})"
    if detail:
        msg = f"{msg}: {detail}"
    raise httpx.HTTPStatusError(msg, request=resp.request, response=resp)


def generate_text_from_api(
    user_prompt: str,
    config: ModelEndpointConfig,
    *,
    json_mode: bool = False,
) -> GenerationResult:
    req = build_api_request(user_prompt, config, json_mode=json_mode)
    t0 = time.perf_counter()

    with httpx.Client(timeout=config.timeout_seconds) as client:
        resp = client.post(
            req.url,
            headers=req.headers or None,
            params=req.params or None,
            json=req.payload,
        )
        _raise_for_status_with_detail(resp, req.provider, req.model)
        body = resp.json()

    if req.provider == "gemini":
        candidates = body.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = body.get("usageMetadata", {})
    elif req.provider == "openai":
        choices = body.get("choices") or []
        msg_content = choices[0].get("message", {}).get("content") if choices else ""
        if isinstance(msg_content, list):
            text = "".join(
                part.get("text", "") for part in msg_content if isinstance(part, dict)
            )
        else:
            text = msg_content or ""
        usage = body.get("usage", {})
    elif req.provider == "anthropic":
        blocks = body.get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage = body.get("usage", {})
    elif req.provider == "ollama":
        text = body.get("message", {}).get("content", "")
        usage = {
            "prompt_eval_count": body.get("prompt_eval_count"),
            "eval_count": body.get("eval_count"),
        }
    else:
        raise ValueError(f"未対応のプロバイダです: {req.provider}")

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return GenerationResult(
        text=text,
        provider=req.provider,
        model=req.model,
        label=req.label,
        latency_ms=elapsed_ms,
        temperature=config.temperature,
        timestamp_utc=now_iso,
        usage=usage,
        inference_params=config.inference_params_summary(),
    )
