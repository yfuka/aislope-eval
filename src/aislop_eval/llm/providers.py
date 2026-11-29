"""Unified multi-provider LLM client for text generation and LLM-as-a-Judge."""

from __future__ import annotations

import io
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx
from dotenv import dotenv_values

ProviderName = Literal["gemini", "openai", "anthropic", "openrouter", "ollama"]
AutoOrProvider = Literal["auto", "gemini", "openai", "anthropic", "openrouter", "ollama"]
CloudProviderName = Literal["gemini", "openai", "anthropic", "openrouter"]

ALL_PROVIDERS: tuple[ProviderName, ...] = (
    "gemini",
    "openai",
    "anthropic",
    "openrouter",
    "ollama",
)
DIRECT_CLOUD_PROVIDERS: tuple[CloudProviderName, ...] = (
    "gemini",
    "openai",
    "anthropic",
)
CLOUD_PROVIDERS: tuple[CloudProviderName, ...] = (
    "gemini",
    "openai",
    "anthropic",
    "openrouter",
)

PROVIDER_LABELS: dict[ProviderName, str] = {
    "gemini": "Google (Gemini)",
    "openai": "OpenAI",
    "anthropic": "Anthropic (Claude)",
    "openrouter": "OpenRouter",
    "ollama": "Ollama (ローカル)",
}

DEFAULT_BASE_URLS: dict[ProviderName, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434",
}
OPENROUTER_DEFAULT_BASE_URL = DEFAULT_BASE_URLS["openrouter"]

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

_TRACKED_ENV_KEYS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
    "OLLAMA_BASE_URL",
    "OLLAMA_HOST",
)
_SECRET_ENV_KEYS: frozenset[str] = frozenset(
    {
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
    }
)

_OPENROUTER_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._:-]*$")

# Track variables loaded from `.env` so edits/deletions in `.env` can be synced live
# without clobbering externally exported shell variables (unless explicitly forced).
_DOTENV_LOCK = threading.RLock()
_DOTENV_MANAGED_KEYS: dict[str, str] = {}
_DOTENV_LAST_STATE: tuple[Path, bytes, frozenset[str]] | None = None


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


_ANTHROPIC_VERSION_HYPHEN_RE = re.compile(r"-(\d+)-(\d+)$")

_DIRECT_MODEL_CATALOG: dict[CloudProviderName, tuple[ModelPreset, ...]] = {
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
}

_OPENROUTER_EXTRA_PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        provider="openrouter",
        model_id="qwen/qwen4-max",
        display_name="Qwen4 Max",
        description="OpenRouter経由・Alibaba最上位",
        reasoning_efforts=("low", "medium", "high"),
    ),
    ModelPreset(
        provider="openrouter",
        model_id="deepseek/deepseek-v4-pro",
        display_name="DeepSeek V4 Pro",
        description="OpenRouter経由・高コスパ推論主力",
        reasoning_efforts=("low", "medium", "high"),
    ),
    ModelPreset(
        provider="openrouter",
        model_id="x-ai/grok-4.7",
        display_name="Grok 4.7",
        description="OpenRouter経由・xAIフラッグシップ",
        reasoning_efforts=("low", "medium", "high"),
    ),
    ModelPreset(
        provider="openrouter",
        model_id="meta-llama/llama-4-maverick",
        display_name="Llama 4 Maverick",
        description="OpenRouter経由・オープンウェイト基準線",
    ),
    ModelPreset(
        provider="openrouter",
        model_id="mistralai/mistral-small-2603",
        display_name="Mistral Small 2603",
        description="OpenRouter経由・Mistral軽量モデル",
        reasoning_efforts=("low", "medium", "high"),
    ),
)

DEFAULT_MODELS: dict[ProviderName, str] = {
    "gemini": "gemini-3.8-flash",
    "openai": "gpt-6.2-sol",
    "anthropic": "claude-sonnet-5-5",
    "openrouter": "openai/gpt-6.2-sol",
    "ollama": "qwen2.5:7b",
}


def to_openrouter_model_id(provider: ProviderName, model_id: str) -> str:
    """Convert a direct-provider model ID into its canonical OpenRouter ``vendor/model`` slug."""
    cleaned = model_id.strip()
    if provider == "openrouter":
        return cleaned
    if provider == "gemini":
        return cleaned if "/" in cleaned else f"google/{cleaned}"
    if provider == "openai":
        return cleaned if "/" in cleaned else f"openai/{cleaned}"
    if provider == "anthropic":
        if "/" in cleaned:
            vendor, slug = cleaned.split("/", 1)
            return f"{vendor}/{_ANTHROPIC_VERSION_HYPHEN_RE.sub(r'-\1.\2', slug)}"
        return f"anthropic/{_ANTHROPIC_VERSION_HYPHEN_RE.sub(r'-\1.\2', cleaned)}"
    raise ValueError(f"プロバイダ '{provider}' は OpenRouter モデルIDへ変換できません。")


def _format_openrouter_mirrored_description(desc: str, *, is_default: bool) -> str:
    cleaned = desc.replace("・既定", "").replace("（既定）", "")
    suffix = "（既定）" if is_default else ""
    return f"OpenRouter経由・{cleaned}{suffix}"


def _build_openrouter_mirrored_presets(provider: CloudProviderName) -> tuple[ModelPreset, ...]:
    items: list[ModelPreset] = []
    for preset in _DIRECT_MODEL_CATALOG[provider]:
        or_id = to_openrouter_model_id(provider, preset.model_id)
        items.append(
            ModelPreset(
                provider="openrouter",
                model_id=or_id,
                display_name=preset.display_name,
                description=_format_openrouter_mirrored_description(
                    preset.description,
                    is_default=(or_id == DEFAULT_MODELS["openrouter"]),
                ),
                reasoning_efforts=preset.reasoning_efforts,
            )
        )
    return tuple(items)


_OPENROUTER_GROUPED_PRESETS: tuple[tuple[str, str, tuple[ModelPreset, ...]], ...] = (
    ("gemini", PROVIDER_LABELS["gemini"], _build_openrouter_mirrored_presets("gemini")),
    ("openai", PROVIDER_LABELS["openai"], _build_openrouter_mirrored_presets("openai")),
    ("anthropic", PROVIDER_LABELS["anthropic"], _build_openrouter_mirrored_presets("anthropic")),
    ("other", "その他 (Qwen / DeepSeek / xAI / Meta / Mistral)", _OPENROUTER_EXTRA_PRESETS),
)

MODEL_CATALOG: dict[ProviderName, tuple[ModelPreset, ...]] = {
    "gemini": _DIRECT_MODEL_CATALOG["gemini"],
    "openai": _DIRECT_MODEL_CATALOG["openai"],
    "anthropic": _DIRECT_MODEL_CATALOG["anthropic"],
    "openrouter": tuple(
        preset
        for _, _, group_presets in _OPENROUTER_GROUPED_PRESETS
        for preset in group_presets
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


@dataclass(frozen=True)
class ProviderStatus:
    """Human-readable runtime status for one LLM provider."""

    provider: ProviderName
    label: str
    configured: bool
    effective_base_url: str
    endpoint_host: str
    is_custom_base_url: bool
    key_source: str | None
    base_url_source: str | None
    via_openrouter_fallback: bool = False
    warnings: tuple[str, ...] = ()


def list_model_presets(provider: ProviderName | None = None) -> list[ModelPreset]:
    """Return curated model presets for one provider or all providers."""
    if provider is not None:
        return list(MODEL_CATALOG.get(provider, ()))
    presets: list[ModelPreset] = []
    for prov in ALL_PROVIDERS:
        presets.extend(MODEL_CATALOG[prov])
    return presets


def get_provider_model_options(provider: ProviderName) -> dict[str, str]:
    """Build `{model_id: human_label}` mapping for GUI dropdown selectors."""
    return {
        preset.model_id: f"{preset.display_name} ({preset.model_id}) — {preset.description}"
        for preset in MODEL_CATALOG.get(provider, ())
    }


def get_openrouter_grouped_presets() -> tuple[tuple[str, str, tuple[ModelPreset, ...]], ...]:
    """Return OpenRouter presets grouped by vendor (Google, OpenAI, Anthropic, Other)."""
    return _OPENROUTER_GROUPED_PRESETS


def to_openrouter_spec(spec: str) -> str | None:
    """Convert a target spec (e.g. ``anthropic:claude-opus-5-5``) to its OpenRouter spec.

    Returns ``None`` for non-cloud providers (e.g. ``ollama``) or invalid specs.
    """
    try:
        cfg = ModelEndpointConfig.from_target_spec(spec)
    except ValueError:
        return None
    if cfg.provider not in CLOUD_PROVIDERS:
        return None
    base_model = cfg.model or DEFAULT_MODELS[cfg.provider]
    or_model = to_openrouter_model_id(cfg.provider, base_model)
    out = f"openrouter:{or_model}"
    if cfg.label:
        out = f"{out}={cfg.label}"
    return out


def _is_openrouter_url(url: str | None) -> bool:
    if not url:
        return False
    host = (urlsplit(url.strip()).hostname or "").lower()
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def _extract_host(url: str) -> str:
    parsed = urlsplit(url.strip())
    return parsed.netloc or url.strip()


def _sanitize_url_for_display(url: str) -> str:
    """Remove query string (e.g., Gemini `?key=...`) before showing URLs in error messages."""
    parsed = urlsplit(url.strip())
    if not parsed.scheme:
        return url.strip()
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _mask_env_preview(key: str, val: str) -> str:
    cleaned = val.strip()
    if not cleaned:
        return "(空)"
    if key in _SECRET_ENV_KEYS:
        if len(cleaned) <= 8:
            return "*" * len(cleaned)
        return f"{cleaned[:5]}...{cleaned[-4:]}"
    return cleaned


def _parse_dotenv_bytes(raw_bytes: bytes) -> dict[str, str]:
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    parsed = dotenv_values(stream=io.StringIO(text))
    return {k: v for k, v in parsed.items() if k and v is not None}


def _resolve_dotenv_path(dotenv_path: str | Path | None = None) -> Path:
    if dotenv_path is not None:
        return Path(dotenv_path)
    return Path.cwd() / ".env"


def _sync_dotenv(
    dotenv_path: str | Path | None = None,
    *,
    override_shell: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Synchronize `.env` into `os.environ` while preserving shell env precedence by default.

    Variables that were loaded from `.env` are tracked so edits and removals in `.env`
    take effect live without restarting a long-running Web server. Externally exported
    shell variables are never overwritten unless ``override_shell=True``.
    """
    global _DOTENV_LAST_STATE

    with _DOTENV_LOCK:
        target = _resolve_dotenv_path(dotenv_path)
        resolved = target.resolve()

        if not target.exists():
            removed: list[str] = []
            for k, prev_val in list(_DOTENV_MANAGED_KEYS.items()):
                if os.environ.get(k) == prev_val:
                    os.environ.pop(k, None)
                    removed.append(k)
                _DOTENV_MANAGED_KEYS.pop(k, None)
            _DOTENV_LAST_STATE = None
            return {
                "path": str(target),
                "exists": False,
                "updated": [],
                "removed": removed,
                "shadowed": [],
            }

        raw_bytes = target.read_bytes()
        if (
            not force
            and not override_shell
            and _DOTENV_LAST_STATE is not None
            and _DOTENV_LAST_STATE[0] == resolved
            and _DOTENV_LAST_STATE[1] == raw_bytes
            and all(os.environ.get(k) is not None for k in _DOTENV_LAST_STATE[2])
        ):
            return {
                "path": str(target),
                "exists": True,
                "updated": [],
                "removed": [],
                "shadowed": [],
            }

        parsed = _parse_dotenv_bytes(raw_bytes)
        updated: list[str] = []
        removed: list[str] = []
        shadowed: list[str] = []

        # Remove keys that were previously loaded from `.env` but deleted/commented out now.
        for k, prev_val in list(_DOTENV_MANAGED_KEYS.items()):
            if k not in parsed:
                if os.environ.get(k) == prev_val:
                    os.environ.pop(k, None)
                    removed.append(k)
                _DOTENV_MANAGED_KEYS.pop(k, None)

        for k, new_val in parsed.items():
            current = os.environ.get(k)
            was_managed = k in _DOTENV_MANAGED_KEYS and current == _DOTENV_MANAGED_KEYS[k]

            if current is None or was_managed or override_shell:
                if current != new_val:
                    os.environ[k] = new_val
                    updated.append(k)
                _DOTENV_MANAGED_KEYS[k] = new_val
            else:
                # Externally set shell/process variable takes precedence.
                _DOTENV_MANAGED_KEYS.pop(k, None)
                if current != new_val:
                    shadowed.append(k)

        _DOTENV_LAST_STATE = (resolved, raw_bytes, frozenset(parsed.keys()))
        return {
            "path": str(target),
            "exists": True,
            "updated": updated,
            "removed": removed,
            "shadowed": shadowed,
        }


def ensure_dotenv_loaded(dotenv_path: str | Path | None = None) -> None:
    """Load and live-sync variables from `.env` without overriding external shell env vars."""
    _sync_dotenv(dotenv_path=dotenv_path, override_shell=False, force=False)


def reload_dotenv(
    dotenv_path: str | Path | None = None,
    *,
    override_shell: bool = False,
) -> dict[str, Any]:
    """Force a reload of `.env`, optionally overriding existing shell environment variables."""
    return _sync_dotenv(dotenv_path=dotenv_path, override_shell=override_shell, force=True)


def _describe_env_origin(var_name: str) -> str:
    with _DOTENV_LOCK:
        current = os.environ.get(var_name)
        if current is None:
            return "未設定"
        if var_name in _DOTENV_MANAGED_KEYS and _DOTENV_MANAGED_KEYS[var_name] == current:
            return ".env"
        return "シェル環境変数"


def _resolve_openrouter_fallback_key() -> str | None:
    """Reuse `OPENAI_API_KEY` for OpenRouter when `OPENAI_BASE_URL` explicitly targets openrouter.ai."""
    oai_url = os.environ.get("OPENAI_BASE_URL") or ""
    oai_key = os.environ.get("OPENAI_API_KEY") or ""
    if _is_openrouter_url(oai_url) and oai_key:
        return oai_key
    return None


def resolve_api_key(
    provider: ProviderName,
    explicit_key: str | None = None,
    api_key_env: str | None = None,
) -> str | None:
    ensure_dotenv_loaded()
    if explicit_key:
        return explicit_key
    if api_key_env:
        return os.environ.get(api_key_env) or None
    if provider == "gemini":
        return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or None
    if provider == "openai":
        return os.environ.get("OPENAI_API_KEY") or None
    if provider == "anthropic":
        return os.environ.get("ANTHROPIC_API_KEY") or None
    if provider == "openrouter":
        return os.environ.get("OPENROUTER_API_KEY") or _resolve_openrouter_fallback_key()
    return None


def _is_keyless_custom_endpoint(provider: ProviderName, base_url: str | None) -> bool:
    """Return True when ``base_url`` targets a non-default third-party/local proxy (e.g. vLLM)."""
    if not base_url:
        return False
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        return False
    if cleaned == DEFAULT_BASE_URLS[provider].rstrip("/"):
        return False
    if _is_openrouter_url(cleaned):
        return False
    return True


def resolve_base_url(provider: ProviderName, explicit_base_url: str | None = None) -> str | None:
    """Return explicitly customized base URL for a provider, or `None` when using the default."""
    ensure_dotenv_loaded()
    if explicit_base_url:
        return explicit_base_url
    if provider == "openai":
        return os.environ.get("OPENAI_BASE_URL") or None
    if provider == "openrouter":
        direct = os.environ.get("OPENROUTER_BASE_URL") or None
        if direct:
            return direct
        if not os.environ.get("OPENROUTER_API_KEY") and _resolve_openrouter_fallback_key():
            return os.environ.get("OPENAI_BASE_URL") or None
        return None
    if provider == "ollama":
        return os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST") or None
    return None


def get_effective_base_url(
    provider: ProviderName,
    explicit_base_url: str | None = None,
) -> str:
    """Return the actual endpoint root URL (custom override or provider default)."""
    custom = resolve_base_url(provider, explicit_base_url)
    return (custom or DEFAULT_BASE_URLS[provider]).rstrip("/")


def is_provider_configured(provider: ProviderName) -> bool:
    """Return whether credentials (or local runtime) are available for the provider."""
    if provider == "ollama":
        return True
    if resolve_api_key(provider):
        return True
    return _is_keyless_custom_endpoint(provider, resolve_base_url(provider))


def get_provider_status(provider: ProviderName) -> ProviderStatus:
    """Inspect active credentials, endpoint host, and configuration warnings for a provider."""
    ensure_dotenv_loaded()
    effective_url = get_effective_base_url(provider)
    default_url = DEFAULT_BASE_URLS[provider]
    custom_url = resolve_base_url(provider)
    is_custom = bool(custom_url and custom_url.rstrip("/") != default_url.rstrip("/"))
    host = _extract_host(effective_url)
    warnings: list[str] = []
    key_source: str | None = None
    base_url_source: str | None = None
    via_fallback = False

    if provider == "gemini":
        if os.environ.get("GEMINI_API_KEY"):
            key_source = f"GEMINI_API_KEY ({_describe_env_origin('GEMINI_API_KEY')})"
        elif os.environ.get("GOOGLE_API_KEY"):
            key_source = f"GOOGLE_API_KEY ({_describe_env_origin('GOOGLE_API_KEY')})"
        base_url_source = "既定値"
    elif provider == "openai":
        oai_key = os.environ.get("OPENAI_API_KEY") or ""
        oai_url = os.environ.get("OPENAI_BASE_URL") or ""
        if oai_key:
            key_source = f"OPENAI_API_KEY ({_describe_env_origin('OPENAI_API_KEY')})"
        if oai_url:
            base_url_source = f"OPENAI_BASE_URL ({_describe_env_origin('OPENAI_BASE_URL')})"
            if _is_openrouter_url(oai_url):
                warnings.append(
                    "OPENAI_BASE_URL が OpenRouter に向いています。OpenAI本家と併用したい場合は OPENROUTER_API_KEY へ移行してください。"
                )
        else:
            base_url_source = "既定値"
            if oai_key.startswith("sk-or-"):
                warnings.append(
                    "OPENAI_API_KEY に OpenRouter のキー (sk-or-...) が設定されていますが OPENAI_BASE_URL が未設定のため api.openai.com に送信されます。OPENROUTER_API_KEY に設定し直してください。"
                )
    elif provider == "anthropic":
        if os.environ.get("ANTHROPIC_API_KEY"):
            key_source = f"ANTHROPIC_API_KEY ({_describe_env_origin('ANTHROPIC_API_KEY')})"
        base_url_source = "既定値"
    elif provider == "openrouter":
        if os.environ.get("OPENROUTER_API_KEY"):
            key_source = f"OPENROUTER_API_KEY ({_describe_env_origin('OPENROUTER_API_KEY')})"
        elif _resolve_openrouter_fallback_key():
            key_source = (
                f"OPENAI_API_KEY ({_describe_env_origin('OPENAI_API_KEY')} / OPENAI_BASE_URL互換)"
            )
            via_fallback = True
        if os.environ.get("OPENROUTER_BASE_URL"):
            base_url_source = (
                f"OPENROUTER_BASE_URL ({_describe_env_origin('OPENROUTER_BASE_URL')})"
            )
        elif via_fallback and os.environ.get("OPENAI_BASE_URL"):
            base_url_source = f"OPENAI_BASE_URL ({_describe_env_origin('OPENAI_BASE_URL')})"
        else:
            base_url_source = "既定値"
    elif provider == "ollama":
        key_source = "不要 (ローカル)"
        if os.environ.get("OLLAMA_BASE_URL"):
            base_url_source = f"OLLAMA_BASE_URL ({_describe_env_origin('OLLAMA_BASE_URL')})"
        elif os.environ.get("OLLAMA_HOST"):
            base_url_source = f"OLLAMA_HOST ({_describe_env_origin('OLLAMA_HOST')})"
        else:
            base_url_source = "既定値"

    return ProviderStatus(
        provider=provider,
        label=PROVIDER_LABELS[provider],
        configured=is_provider_configured(provider),
        effective_base_url=effective_url,
        endpoint_host=host,
        is_custom_base_url=is_custom,
        key_source=key_source,
        base_url_source=base_url_source,
        via_openrouter_fallback=via_fallback,
        warnings=tuple(warnings),
    )


def get_env_diagnostics(dotenv_path: str | Path | None = None) -> dict[str, Any]:
    """Return `.env` load status, shell-shadowed variables, and per-provider connection status."""
    ensure_dotenv_loaded(dotenv_path=dotenv_path)
    target = _resolve_dotenv_path(dotenv_path)
    exists = target.exists()

    shadowed_vars: list[dict[str, str]] = []
    if exists:
        parsed = _parse_dotenv_bytes(target.read_bytes())
        for key, dotenv_val in parsed.items():
            if not dotenv_val:
                continue
            current = os.environ.get(key)
            if current is None or current == dotenv_val:
                continue
            is_tracked = key in _TRACKED_ENV_KEYS
            if is_tracked:
                shadowed_vars.append(
                    {
                        "key": key,
                        "shell_preview": _mask_env_preview(key, current),
                        "dotenv_preview": _mask_env_preview(key, dotenv_val),
                    }
                )

    providers = {prov: get_provider_status(prov) for prov in ALL_PROVIDERS}
    return {
        "dotenv_path": str(target),
        "dotenv_exists": exists,
        "shadowed_vars": shadowed_vars,
        "providers": providers,
    }


def detect_available_provider() -> ProviderName:
    ensure_dotenv_loaded()
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    raise ValueError(
        "利用可能なAPIキー環境変数が見つかりません。"
        "GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY / OPENROUTER_API_KEY のいずれかを設定するか、"
        "ollama:... を指定してください。"
    )


def _normalize_provider_alias(raw: str) -> str:
    lowered = raw.strip().lower()
    if lowered == "google":
        return "gemini"
    if lowered in ("or", "open-router"):
        return "openrouter"
    return lowered


def _looks_like_openrouter_slug(raw: str) -> bool:
    """Return True when ``raw`` matches OpenRouter's ``vendor/model`` (optional ``:variant``) slug."""
    cleaned = raw.strip()
    if not cleaned or "://" in cleaned or cleaned.count("/") != 1:
        return False
    return bool(_OPENROUTER_SLUG_RE.match(cleaned))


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

        spec = spec.strip()
        parts = spec.split(":", 1)
        head_norm = _normalize_provider_alias(parts[0])
        spec_norm = _normalize_provider_alias(spec)

        if len(parts) == 2 and head_norm in ALL_PROVIDERS:
            prov: AutoOrProvider = head_norm  # type: ignore[assignment]
            model_name: str | None = parts[1].strip() or None
        elif spec_norm in ("auto", *ALL_PROVIDERS):
            prov = spec_norm  # type: ignore[assignment]
            model_name = None
        elif _looks_like_openrouter_slug(spec):
            prov = "openrouter"
            model_name = spec
        else:
            raise ValueError(
                f"モデルの指定形式が不正です: '{spec}'。"
                "'gemini:gemini-3.8-flash'、'openai:gpt-6.2-sol'、'anthropic:claude-sonnet-5-5'、"
                "'openrouter:openai/gpt-6.1-terra'（または OpenRouter スラッグ 'openai/gpt-6.1-terra'）、"
                "'ollama:qwen2.5:7b' のように指定してください。"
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
        if prov in CLOUD_PROVIDERS and not key and not _is_keyless_custom_endpoint(prov, effective_base_url):
            env_hint = {
                "gemini": "GEMINI_API_KEY または GOOGLE_API_KEY",
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "openrouter": "OPENROUTER_API_KEY（または OPENAI_BASE_URL=https://openrouter.ai/api/v1 と OPENAI_API_KEY）",
            }[prov]
            extra = (
                f"（OpenRouter以外のOpenAI互換APIで使う場合は 'openai:{model}' のように指定してください）"
                if prov == "openrouter"
                else ""
            )
            raise ValueError(
                f"{prov} の呼び出しには環境変数（または .env ファイルの） {env_hint} の設定が必要です。{extra}"
            )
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
        root = (base_url or DEFAULT_BASE_URLS["gemini"]).rstrip("/")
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

    elif prov in ("openai", "openrouter"):
        root = (base_url or DEFAULT_BASE_URLS[prov]).rstrip("/")
        url = f"{root}/chat/completions"
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if prov == "openrouter":
            headers["X-Title"] = "aislop-eval"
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
            if prov == "openrouter":
                payload["max_tokens"] = config.max_tokens
            else:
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
        root = (base_url or DEFAULT_BASE_URLS["anthropic"]).rstrip("/")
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
        root = (base_url or DEFAULT_BASE_URLS["ollama"]).rstrip("/")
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


def _raise_for_status_with_detail(
    resp: httpx.Response,
    provider: str,
    model: str,
    url: str = "",
) -> None:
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

    raw_url = url or (str(resp.request.url) if getattr(resp, "request", None) is not None else "")
    safe_url = _sanitize_url_for_display(raw_url)
    loc = f" @ {safe_url}" if safe_url else ""
    msg = f"{provider}:{model} API エラー (HTTP {resp.status_code}{loc})"
    if detail:
        msg = f"{msg}: {detail}"
    if (
        provider == "openai"
        and resp.status_code == 401
        and "api.openai.com" in safe_url
        and (os.environ.get("OPENAI_API_KEY") or "").startswith("sk-or-")
    ):
        msg = (
            f"{msg} "
            "[ヒント: OpenRouter のキーが api.openai.com に送信されています。"
            "OPENROUTER_API_KEY を設定して openrouter:... または vendor/model 形式で指定してください]"
        )
    raise httpx.HTTPStatusError(msg, request=resp.request, response=resp)


_RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})


def generate_text_from_api(
    user_prompt: str,
    config: ModelEndpointConfig,
    *,
    json_mode: bool = False,
    max_retries: int = 5,
) -> GenerationResult:
    req = build_api_request(user_prompt, config, json_mode=json_mode)
    t0 = time.perf_counter()

    attempts = max(1, int(max_retries))
    body: dict[str, Any] = {}
    for attempt in range(attempts):
        try:
            with httpx.Client(timeout=config.timeout_seconds) as client:
                resp = client.post(
                    req.url,
                    headers=req.headers or None,
                    params=req.params or None,
                    json=req.payload,
                )
                is_inflight_402 = (
                    resp.status_code == 402
                    and ("in-flight" in resp.text.lower() or "retry after" in resp.text.lower())
                )
                if (resp.status_code in _RETRYABLE_HTTP_STATUS or is_inflight_402) and attempt + 1 < attempts:
                    retry_after = resp.headers.get("retry-after")
                    if retry_after and retry_after.replace(".", "", 1).isdigit():
                        wait_s = min(20.0, float(retry_after))
                    elif is_inflight_402:
                        wait_s = min(20.0, 4.0 * (attempt + 1))
                    else:
                        wait_s = min(16.0, 2.0 * (2**attempt))
                    time.sleep(wait_s)
                    continue
                _raise_for_status_with_detail(resp, req.provider, req.model, url=req.url)
                body = resp.json()
                break
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt + 1 >= attempts:
                raise
            time.sleep(min(16.0, 2.0 * (2**attempt)))

    if req.provider == "gemini":
        candidates = body.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = body.get("usageMetadata", {})
    elif req.provider in ("openai", "openrouter"):
        choices = body.get("choices") or []
        msg_obj = choices[0].get("message", {}) if choices else {}
        msg_content = msg_obj.get("content")
        if isinstance(msg_content, list):
            text = "".join(
                part.get("text", "")
                for part in msg_content
                if isinstance(part, dict) and part.get("type", "text") != "reasoning"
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
