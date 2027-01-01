#!/usr/bin/env python3
"""switchboard.py — Lightweight local + cloud OpenAI-compatible LLM switchboard.

One HTTP door for Ollama, vLLM/llama.cpp/SGLang, and cloud OpenAI-compatible
providers, built entirely on the Python 3.10+ standard library.

Routes:
    GET  /health                Service identity and liveness
    GET  /v1/models             Unified local + cloud catalog with capabilities
    POST /v1/chat/completions   Streaming & non-streaming chat completions
    POST /v1/responses          OpenAI Responses API passthrough

Core invariants:
  1. Structural local/cloud isolation: cloud requests resolve and return before
     any local GPU claim gate or local serving state is reachable.
  2. Measured reasoning-budget floor (STARVE_FLOOR): raises under-budgeted
     `max_tokens` for reasoning models that otherwise return empty replies,
     announcing the change via `X-Switchboard-Max-Tokens-Raised`.
  3. Served-not-card `context_length` introspection with explicit provenance.
  4. Streaming & non-streaming empty-`<think></think>` filter for local servers.
  5. Ollama graded `reasoning_effort` + tool-call NDJSON-to-OpenAI-SSE bridge.
  6. Explicit `Connection: close` + socket close on unchunked SSE streams.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hmac
import importlib
import importlib.util
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

SERVICE = "llm-switchboard"
VERSION = 1

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8330
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_VLLM_PORTS = [8000, 8001, 8002]
DEFAULT_STARVE_FLOOR = 6000
DEFAULT_PROBE_TTL = 3600

# 16x16 solid PNG used by the local vision capability probe (checks whether the
# server accepts image inputs rather than guessing from model names).
_VISION_PROBE_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAF0lEQVR4nGP4z8BAEiJN9aiG"
    "UQ1DSgMAkPn/Afnh+ngAAAAASUVORK5CYII="
)

_EMPTY_THINK = "<think></think>"

DEFAULT_PROVIDERS: dict[str, dict[str, Any]] = {
    "openai": {
        "base_url": "https://api.openai.com",
        "api_key_env": "OPENAI_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GEMINI_API_KEY",
        "chat_suffix": "/chat/completions",
    },
    "xai": {
        "base_url": "https://api.x.ai",
        "api_key_env": "XAI_API_KEY",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "anthropic": {
        "base_url": "https://openrouter.ai/api",
        "api_key_env": "OPENROUTER_API_KEY",
    },
}

DEFAULT_CLOUD_MODELS: dict[str, dict[str, Any]] = {
    "openai/gpt-4o": {
        "provider": "openai",
        "upstream": "gpt-4o",
        "starves": False,
        "vision": True,
        "tools": True,
        "context_length": 128000,
        "context_length_source": "published (OpenAI docs)",
    },
    "openai/o3-mini": {
        "provider": "openai",
        "upstream": "o3-mini",
        "starves": False,
        "vision": False,
        "tools": True,
        "context_length": 200000,
        "context_length_source": "published (OpenAI docs)",
    },
    "gemini/gemini-2.5-pro": {
        "provider": "gemini",
        "upstream": "gemini-2.5-pro",
        "starves": True,
        "vision": True,
        "tools": True,
        "context_length": 1048576,
        "context_length_source": "published (Google AI docs)",
    },
    "gemini/gemini-2.5-flash": {
        "provider": "gemini",
        "upstream": "gemini-2.5-flash",
        "starves": True,
        "vision": True,
        "tools": True,
        "context_length": 1048576,
        "context_length_source": "published (Google AI docs)",
    },
    "xai/grok-3": {
        "provider": "xai",
        "upstream": "grok-3",
        "starves": False,
        "vision": False,
        "tools": True,
        "context_length": 131072,
        "context_length_source": "published (xAI docs)",
    },
    "deepseek/deepseek-chat": {
        "provider": "deepseek",
        "upstream": "deepseek-chat",
        "starves": False,
        "vision": False,
        "tools": True,
        "context_length": 65536,
        "context_length_source": "published (DeepSeek docs)",
    },
    "deepseek/deepseek-reasoner": {
        "provider": "deepseek",
        "upstream": "deepseek-reasoner",
        "starves": False,
        "vision": False,
        "tools": True,
    },
    "anthropic/claude-sonnet-4": {
        "provider": "anthropic",
        "upstream": "anthropic/claude-sonnet-4",
        "starves": False,
        "vision": True,
        "tools": True,
        "context_length": 200000,
        "context_length_source": "published (OpenRouter catalogue)",
    },
}


# ── Pure helpers (stream filter, tool-call dialect, dotenv parsing) ───────────


def strip_empty_think(text: Any) -> Any:
    """Return `text` without a leading whitespace-only `<think></think>` block.

    Non-empty `<think>...</think>` blocks, mid-string tags, and unterminated
    opening tags are returned unchanged.
    """
    if not isinstance(text, str) or not text.lstrip().startswith("<think>"):
        return text
    close_idx = text.find("</think>")
    open_idx = text.find("<think>")
    if close_idx == -1 or close_idx < open_idx:
        return text
    if text[open_idx + len("<think>"):close_idx].strip():
        return text
    return text[close_idx + len("</think>"):].lstrip()


def _think_undecided(buf: str) -> bool:
    """True while accumulated opening content could still form an empty think block."""
    compact = "".join(buf.split())
    return (
        compact == ""
        or (_EMPTY_THINK.startswith(compact) and compact != _EMPTY_THINK)
        or compact == _EMPTY_THINK
    )


class ThinkStreamFilter:
    """SSE pass-through holding opening content deltas only until decided.

    If the reply opens with a whitespace-only `<think></think>` block (even
    split across arbitrary deltas), that block is stripped and subsequent text
    is emitted. Any other opening is released byte-for-byte.
    """

    def __init__(self, write: Callable[[bytes], Any]) -> None:
        self.write = write
        self.held: list[bytes] = []
        self.buf = ""
        self.done = False

    def _flush(self) -> None:
        for raw in self.held:
            self.write(raw)
        self.held = []

    def feed(self, raw: bytes) -> None:
        if self.done:
            self.write(raw)
            return
        line = raw.decode("utf-8", "replace").strip()
        content: str | None = None
        obj: dict[str, Any] | None = None
        if line.startswith("data:") and line[5:].strip() != "[DONE]":
            try:
                obj = json.loads(line[5:].strip())
                content = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content")
            except (ValueError, AttributeError, IndexError, TypeError):
                obj = None
        if not content:
            if self.held and line.startswith("data:") and line[5:].strip() == "[DONE]":
                self.done = True
                self._flush()
                self.write(raw)
                return
            if self.held:
                self.held.append(raw)
                return
            self.write(raw)
            return
        self.buf += content
        if _think_undecided(self.buf):
            self.held.append(raw)
            return
        self.done = True
        rest = strip_empty_think(self.buf)
        if rest != self.buf and obj is not None:
            # Drop held content deltas; keep non-content metadata lines.
            self.held = [h for h in self.held if b'"content"' not in h]
            self._flush()
            obj["choices"][0]["delta"]["content"] = rest
            self.write(b"data: " + json.dumps(obj).encode("utf-8") + b"\n")
            return
        self.held.append(raw)
        self._flush()

    def close(self) -> None:
        self._flush()


def tool_msgs_to_native(messages: list[Any]) -> list[Any]:
    """Convert OpenAI-dialect messages to Ollama native `/api/chat` shape.

    OpenAI carries assistant `tool_calls[*].function.arguments` as a JSON
    string; native Ollama expects a dict. Messages without `tool_calls` pass
    through untouched so no-tool conversations stay byte-identical.
    """
    out: list[Any] = []
    for msg in messages:
        if not (isinstance(msg, dict) and msg.get("tool_calls")):
            out.append(msg)
            continue
        cloned = dict(msg)
        converted = []
        for tc in msg["tool_calls"]:
            fn = dict((tc or {}).get("function") or {})
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    fn["arguments"] = json.loads(args)
                except ValueError:
                    pass  # leave malformed JSON as-is so upstream rejects loudly
            converted.append({"function": fn})
        cloned["tool_calls"] = converted
        out.append(cloned)
    return out


def tool_calls_to_openai(tool_calls: list[Any] | None) -> list[dict[str, Any]]:
    """Convert Ollama native `tool_calls` to OpenAI shape.

    Serializes dict arguments to JSON strings and supplies `id` + `type`.
    """
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls or []):
        fn = dict((tc or {}).get("function") or {})
        if not isinstance(fn.get("arguments"), str):
            fn["arguments"] = json.dumps(fn.get("arguments") or {})
        out.append({"id": f"call_{idx}", "type": "function", "function": fn})
    return out


def _parse_dotenv(path: str) -> dict[str, str]:
    """Parse a simple KEY=VALUE dotenv file using stdlib only."""
    values: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key:
                values[key] = val
    return values


def _clean_secret(raw: Any, label: str) -> str:
    """Validate and unwrap a credential string; raise KeyError on bad values."""
    if not isinstance(raw, str):
        raise KeyError(f"credential {label!r} is not a string")
    val = raw.strip()
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        try:
            unwrapped = json.loads(val)
            if isinstance(unwrapped, str):
                val = unwrapped.strip()
        except ValueError:
            pass
    if not val:
        raise KeyError(f"credential {label!r} is empty")
    return val


def load_egress_redactor(spec: str | None) -> Any | None:
    """Optionally load an egress redactor module by file path or module name.

    Compatible with `tedinoue/ai-utilities/egress-redactor` (exposes
    `redact_response_obj` and `SSERedactor`). Returns None when unset.
    """
    if not spec:
        return None
    expanded = os.path.expanduser(spec.strip())
    if not expanded:
        return None
    if expanded.endswith(".py") or os.sep in expanded:
        if not os.path.isfile(expanded):
            raise FileNotFoundError(f"egress redactor file not found: {expanded}")
        mod_spec = importlib.util.spec_from_file_location("switchboard_egress_redactor", expanded)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"cannot load egress redactor from {expanded}")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(expanded)


# ── Configuration & Credential Store ──────────────────────────────────────────


def _normalize_cloud_models(
    raw_models: dict[str, dict[str, Any]],
    providers: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Resolve provider defaults onto each cloud model entry."""
    normalized: dict[str, dict[str, Any]] = {}
    for public_id, entry in raw_models.items():
        merged: dict[str, Any] = {}
        prov_name = entry.get("provider")
        if prov_name and prov_name in providers:
            merged.update(providers[prov_name])
        merged.update(entry)
        base_url = (merged.get("base_url") or merged.get("base") or "").rstrip("/")
        if not base_url:
            raise ValueError(f"cloud model {public_id!r} missing base_url")
        upstream = merged.get("upstream") or public_id
        api_key_env = merged.get("api_key_env") or merged.get("key")
        if not api_key_env:
            raise ValueError(f"cloud model {public_id!r} missing api_key_env")
        item: dict[str, Any] = {
            "provider": prov_name or "",
            "base_url": base_url,
            "upstream": upstream,
            "api_key_env": api_key_env,
            "starves": bool(merged.get("starves", False)),
            "vision": bool(merged.get("vision", False)),
            "tools": bool(merged.get("tools", False)),
        }
        if merged.get("chat_suffix"):
            item["chat_suffix"] = merged["chat_suffix"]
        if merged.get("responses_suffix"):
            item["responses_suffix"] = merged["responses_suffix"]
        if merged.get("context_length") is not None:
            item["context_length"] = int(merged["context_length"])
            item["context_length_source"] = (
                merged.get("context_length_source")
                or merged.get("ctx_source")
                or "published (config)"
            )
        normalized[public_id] = item
    return normalized


@dataclass
class SwitchboardConfig:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    ollama_url: str = DEFAULT_OLLAMA_URL
    vllm_ports: list[int] = field(default_factory=lambda: list(DEFAULT_VLLM_PORTS))
    starve_floor: int = DEFAULT_STARVE_FLOOR
    local_gpu_claim_file: str | None = None
    api_key: str | None = None
    dotenv_file: str | None = None
    keys_file: str | None = None
    measured_context: dict[str, int] = field(default_factory=dict)
    providers: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_PROVIDERS.items()}
    )
    cloud_models: dict[str, dict[str, Any]] = field(default_factory=dict)
    probe_ttl: int = DEFAULT_PROBE_TTL
    probe_timeout: float = 5.0
    upstream_timeout: float = 600.0
    native_timeout: float = 3600.0
    egress_redactor_spec: str | None = None

    def __post_init__(self) -> None:
        self.ollama_url = self.ollama_url.rstrip("/")
        if self.local_gpu_claim_file:
            self.local_gpu_claim_file = os.path.expanduser(self.local_gpu_claim_file)
        if self.dotenv_file:
            self.dotenv_file = os.path.expanduser(self.dotenv_file)
        if self.keys_file:
            self.keys_file = os.path.expanduser(self.keys_file)
        if not self.cloud_models:
            self.cloud_models = _normalize_cloud_models(DEFAULT_CLOUD_MODELS, self.providers)
        else:
            self.cloud_models = _normalize_cloud_models(self.cloud_models, self.providers)


def load_config(
    config_path: str | None = None,
    environ: dict[str, str] | None = None,
) -> SwitchboardConfig:
    """Load configuration from defaults, optional JSON file, and environment."""
    env = os.environ if environ is None else environ
    resolved_path = config_path or env.get("SWITCHBOARD_CONFIG") or None

    raw: dict[str, Any] = {}
    if resolved_path:
        with open(os.path.expanduser(resolved_path), encoding="utf-8") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            raise ValueError(f"config file {resolved_path!r} must contain a JSON object")

    providers = {k: dict(v) for k, v in DEFAULT_PROVIDERS.items()}
    if isinstance(raw.get("providers"), dict):
        for name, spec in raw["providers"].items():
            if isinstance(spec, dict):
                providers[name] = dict(spec)

    raw_cloud = raw.get("cloud_models")
    cloud_models = (
        _normalize_cloud_models(raw_cloud, providers)
        if isinstance(raw_cloud, dict)
        else _normalize_cloud_models(DEFAULT_CLOUD_MODELS, providers)
    )

    measured_context = {
        str(k): int(v)
        for k, v in (raw.get("measured_context") or {}).items()
    }

    key_files = raw.get("api_key_files") or {}
    dotenv_file = env.get("SWITCHBOARD_ENV_FILE") or key_files.get("dotenv") or None
    keys_file = env.get("SWITCHBOARD_KEYS_FILE") or key_files.get("json") or None

    host = env.get("SWITCHBOARD_HOST") or str(raw.get("host") or DEFAULT_HOST)
    port = int(env.get("SWITCHBOARD_PORT") or raw.get("port") or DEFAULT_PORT)
    ollama_url = env.get("SWITCHBOARD_OLLAMA_URL") or str(raw.get("ollama_url") or DEFAULT_OLLAMA_URL)

    if "SWITCHBOARD_VLLM_PORTS" in env:
        vllm_ports = [int(p.strip()) for p in env["SWITCHBOARD_VLLM_PORTS"].split(",") if p.strip()]
    elif "vllm_ports" in raw:
        vllm_ports = [int(p) for p in (raw.get("vllm_ports") or [])]
    else:
        vllm_ports = list(DEFAULT_VLLM_PORTS)

    starve_floor = int(env.get("SWITCHBOARD_STARVE_FLOOR") or raw.get("starve_floor") or DEFAULT_STARVE_FLOOR)

    claim_file = env.get("LOCAL_GPU_CLAIM_FILE")
    if claim_file is None:
        claim_file = raw.get("local_gpu_claim_file")
    if isinstance(claim_file, str) and not claim_file.strip():
        claim_file = None

    api_key = env.get("SWITCHBOARD_API_KEY")
    if not api_key and raw.get("api_key_env"):
        api_key = env.get(str(raw["api_key_env"]))
    if not api_key and raw.get("api_key"):
        api_key = str(raw["api_key"])
    if isinstance(api_key, str) and not api_key.strip():
        api_key = None

    egress_spec = env.get("SWITCHBOARD_EGRESS_REDACTOR") or raw.get("egress_redactor") or None

    return SwitchboardConfig(
        host=host,
        port=port,
        ollama_url=ollama_url,
        vllm_ports=vllm_ports,
        starve_floor=starve_floor,
        local_gpu_claim_file=claim_file,
        api_key=api_key,
        dotenv_file=dotenv_file,
        keys_file=keys_file,
        measured_context=measured_context,
        providers=providers,
        cloud_models=cloud_models,
        probe_ttl=int(raw.get("probe_ttl", DEFAULT_PROBE_TTL)),
        egress_redactor_spec=egress_spec,
    )


class KeyStore:
    """In-memory provider credential resolver with env, dotenv, and JSON lookup.

    Keys are cached in process memory only and re-read from disk/environment
    exclusively when `force=True` (triggered once on an upstream 401/403).
    """

    def __init__(
        self,
        *,
        dotenv_file: str | None = None,
        keys_file: str | None = None,
        environ: dict[str, str] | None = None,
    ) -> None:
        self.dotenv_file = dotenv_file
        self.keys_file = keys_file
        self._environ = environ
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def get(self, key_name: str, *, alias: str | None = None, force: bool = False) -> str:
        with self._lock:
            if not force and key_name in self._cache:
                return self._cache[key_name]

        val = self._lookup(key_name, alias=alias)
        cleaned = _clean_secret(val, key_name)
        with self._lock:
            self._cache[key_name] = cleaned
        return cleaned

    def _lookup(self, key_name: str, *, alias: str | None = None) -> str:
        env = os.environ if self._environ is None else self._environ
        candidates = [key_name] + ([alias] if alias and alias != key_name else [])

        # 1. Process environment
        for name in candidates:
            val = env.get(name)
            if val is not None and val.strip():
                return val

        # 2. Optional dotenv file
        if self.dotenv_file and os.path.isfile(self.dotenv_file):
            dotenv_vals = _parse_dotenv(self.dotenv_file)
            for name in candidates:
                if name in dotenv_vals and dotenv_vals[name].strip():
                    return dotenv_vals[name]

        # 3. Optional JSON keys file
        if self.keys_file and os.path.isfile(self.keys_file):
            with open(self.keys_file, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                for name in candidates:
                    if name in data and isinstance(data[name], str) and data[name].strip():
                        return data[name]

        sources = [f"env:{key_name}"]
        if self.dotenv_file:
            sources.append(f"dotenv:{self.dotenv_file}")
        if self.keys_file:
            sources.append(f"json:{self.keys_file}")
        raise KeyError(f"API key {key_name!r} not found (checked {', '.join(sources)})")


# ── Switchboard Core ──────────────────────────────────────────────────────────


class Switchboard:
    """Core switchboard state: routing, discovery, probes, claim gate, keys."""

    def __init__(
        self,
        config: SwitchboardConfig | None = None,
        *,
        key_store: KeyStore | None = None,
        egress_redactor: Any | None = None,
    ) -> None:
        self.config = config or load_config()
        self.key_store = key_store or KeyStore(
            dotenv_file=self.config.dotenv_file,
            keys_file=self.config.keys_file,
        )
        self.egress_redactor = (
            egress_redactor
            if egress_redactor is not None
            else load_egress_redactor(self.config.egress_redactor_spec)
        )
        self._vllm_tools_cache: dict[tuple[int, str], tuple[bool, float]] = {}
        self._vllm_vision_cache: dict[tuple[int, str], tuple[bool, float]] = {}
        self._probe_lock = threading.Lock()
        self._probe_inflight: set[tuple[str, int, str]] = set()

    # ── Authentication ────────────────────────────────────────────────────

    def check_auth(self, authorization_header: str | None) -> bool:
        """Verify optional Bearer authentication using constant-time comparison."""
        expected = self.config.api_key
        if not expected:
            return True
        if not authorization_header:
            return False
        parts = authorization_header.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return hmac.compare_digest(parts[1].encode("utf-8"), expected.encode("utf-8"))

    # ── Classification (runs first; cloud never touches local state) ──────

    def classify(self, model_id: str) -> tuple[str, str | None, str, dict[str, Any]]:
        """Resolve `model_id` -> `(klass, base_url, upstream_id, spec)`.

        `klass` is one of `'cloud'`, `'vllm'`, or `'ollama'`.
        Callers MUST handle `klass == 'cloud'` and return before touching any
        local GPU claim or local backend state.
        """
        if model_id in self.config.cloud_models:
            spec = self.config.cloud_models[model_id]
            return "cloud", spec["base_url"], spec["upstream"], spec
        if model_id.startswith("vllm/"):
            mid = model_id[len("vllm/"):]
            port = self.vllm_port_for(mid)
            return "vllm", (f"http://127.0.0.1:{port}" if port is not None else None), mid, {}
        return "ollama", self.config.ollama_url, self.to_ollama(model_id), {}

    # ── Ollama introspection ──────────────────────────────────────────────

    def ollama_tags(self) -> list[str]:
        try:
            with urllib.request.urlopen(self.config.ollama_url + "/api/tags", timeout=5) as resp:
                return [m["name"] for m in json.load(resp).get("models", []) if m.get("name")]
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            return []

    def to_ollama(self, model_id: str) -> str:
        """Exact-match tag lookup (verbatim or `vendor/<exact tag>`).

        Never performs fuzzy family-prefix substitution: unknown tags pass
        through verbatim so Ollama returns an explicit 404.
        """
        tags = self.ollama_tags()
        if model_id in tags:
            return model_id
        tail = model_id.split("/", 1)[-1]
        if tail in tags:
            return tail
        return model_id

    def ollama_live_ctx(self) -> dict[str, int]:
        """Return `{model: context_length}` for currently loaded Ollama models."""
        try:
            with urllib.request.urlopen(self.config.ollama_url + "/api/ps", timeout=5) as resp:
                return {
                    m["name"]: int(m["context_length"])
                    for m in json.load(resp).get("models", [])
                    if m.get("name") and m.get("context_length")
                }
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            return {}

    def ollama_caps(self, tag: str) -> list[str]:
        try:
            req = urllib.request.Request(
                self.config.ollama_url + "/api/show",
                data=json.dumps({"model": tag}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                return list(json.load(resp).get("capabilities") or [])
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            return []

    # ── vLLM / llama.cpp / SGLang discovery & capability probes ──────────

    def vllm_models(self) -> list[tuple[int, str, int | None]]:
        """Probe configured local OpenAI-compatible ports for served models."""
        out: list[tuple[int, str, int | None]] = []
        for port in self.config.vllm_ports:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as resp:
                    for item in json.load(resp).get("data", []):
                        mid = item.get("id")
                        if mid:
                            ctx = item.get("max_model_len") or (item.get("meta") or {}).get("n_ctx")
                            out.append((port, mid, int(ctx) if ctx else None))
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
        return out

    def vllm_port_for(self, mid: str) -> int | None:
        """Resolve which configured local port currently serves `mid`, or None."""
        for port, served, _ in self.vllm_models():
            if served == mid:
                return port
        return None

    def _probe_cap_swr(
        self,
        kind: str,
        cache: dict[tuple[int, str], tuple[bool, float]],
        probe_fn: Callable[[int, str], bool],
        port: int,
        mid: str,
    ) -> bool | None:
        """Stale-while-revalidate cache check for local capability probes."""
        key = (port, mid)
        hit = cache.get(key)
        if hit is not None:
            if (time.monotonic() - hit[1]) >= self.config.probe_ttl:
                self._kick_bg_probe(kind, probe_fn, port, mid)
            return hit[0]
        return None

    def _kick_bg_probe(
        self,
        kind: str,
        probe_fn: Callable[[int, str], bool],
        port: int,
        mid: str,
    ) -> None:
        tag = (kind, port, mid)
        with self._probe_lock:
            if tag in self._probe_inflight:
                return
            self._probe_inflight.add(tag)

        def _run() -> None:
            try:
                probe_fn(port, mid)
            except Exception:  # noqa: BLE001
                pass
            finally:
                with self._probe_lock:
                    self._probe_inflight.discard(tag)

        threading.Thread(target=_run, daemon=True).start()

    def probe_vllm_tools(self, port: int, mid: str) -> bool:
        """Measure tool-calling support by sending a minimal forced `ping` tool."""
        key = (port, mid)
        hit = self._vllm_tools_cache.get(key)
        if hit and (time.monotonic() - hit[1]) < self.config.probe_ttl:
            return hit[0]
        try:
            body = json.dumps({
                "model": mid,
                "max_tokens": 128,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": "Call the ping tool with msg set to hi."}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "description": "reply check",
                        "parameters": {
                            "type": "object",
                            "properties": {"msg": {"type": "string"}},
                            "required": ["msg"],
                        },
                    },
                }],
                "tool_choice": "required",
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.load(resp)
            calls = (data.get("choices") or [{}])[0].get("message", {}).get("tool_calls")
            ok = bool(calls and calls[0].get("function", {}).get("name") == "ping")
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            ok = False
        self._vllm_tools_cache[key] = (ok, time.monotonic())
        return ok

    def probe_vllm_vision(self, port: int, mid: str) -> bool:
        """Measure image-input support by sending a 1-token 16x16 PNG request."""
        key = (port, mid)
        hit = self._vllm_vision_cache.get(key)
        if hit and (time.monotonic() - hit[1]) < self.config.probe_ttl:
            return hit[0]
        try:
            body = json.dumps({
                "model": mid,
                "max_tokens": 1,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "ping"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64," + _VISION_PROBE_PNG},
                        },
                    ],
                }],
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                ok = bool(json.load(resp).get("choices"))
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            ok = False
        self._vllm_vision_cache[key] = (ok, time.monotonic())
        return ok

    # ── Starves check & Local GPU claim gate ──────────────────────────────

    def starves(self, klass: str, upstream: str, spec: dict[str, Any]) -> bool:
        """Whether this model can consume a small completion budget on reasoning."""
        if klass == "cloud":
            return bool(spec.get("starves"))
        if klass == "vllm":
            return False
        return "thinking" in self.ollama_caps(upstream)

    def local_gpu_claim(self) -> tuple[str | None, str | None]:
        """Return `(holder, reason)` if a local GPU claim file is active.

        Disabled (returns `(None, None)`) when `local_gpu_claim_file` is unset
        or missing. Fails open on unreadable or malformed claim files so a
        corrupt lock file never locks out local inference silently.
        """
        path = self.config.local_gpu_claim_file
        if not path:
            return None, None
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise ValueError("claim payload is not a JSON object")
        except FileNotFoundError:
            return None, None
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(
                f"[{SERVICE}] GUARD-ERROR: claim unreadable ({type(exc).__name__}) "
                "— ALLOWING (fails open by design)\n"
            )
            return None, None
        return str(data.get("holder") or "unknown"), str(data.get("reason") or "")

    # ── Unified model listing ─────────────────────────────────────────────

    def list_models(self) -> dict[str, Any]:
        out: list[dict[str, Any]] = []

        # 1. Local Ollama models (served context: live /api/ps > measured table > absent)
        live_ctx = self.ollama_live_ctx()
        for tag in self.ollama_tags():
            caps = self.ollama_caps(tag)
            entry: dict[str, Any] = {
                "id": tag,
                "object": "model",
                "owned_by": "ollama",
                "backend": "ollama",
                "capabilities": caps,
                "starves": "thinking" in caps,
                "vision": "vision" in caps,
                "exclusive": False,
            }
            ctx = live_ctx.get(tag) or self.config.measured_context.get(tag)
            if ctx:
                entry["context_length"] = ctx
                entry["context_length_source"] = (
                    "live (/api/ps)" if tag in live_ctx else "measured table (config)"
                )
            out.append(entry)

        # 2. Local vLLM / llama.cpp / SGLang models (deduplicated per-port SWR probes)
        vmodels = self.vllm_models()
        port_primary: dict[int, str] = {}
        for port, mid, _ in vmodels:
            port_primary.setdefault(port, mid)

        caps_by_port: dict[int, list[bool | None]] = {}
        cold: list[tuple[str, Callable[[int, str], bool], int, str]] = []
        for port, pmid in port_primary.items():
            t_val = self._probe_cap_swr("tools", self._vllm_tools_cache, self.probe_vllm_tools, port, pmid)
            v_val = self._probe_cap_swr("vision", self._vllm_vision_cache, self.probe_vllm_vision, port, pmid)
            caps_by_port[port] = [t_val, v_val]
            if t_val is None:
                cold.append(("tools", self.probe_vllm_tools, port, pmid))
            if v_val is None:
                cold.append(("vision", self.probe_vllm_vision, port, pmid))

        if cold:
            to_run: list[tuple[tuple[str, int, str], tuple[str, Callable[[int, str], bool], int, str]]] = []
            with self._probe_lock:
                for item in cold:
                    tag_key = (item[0], item[2], item[3])
                    if tag_key not in self._probe_inflight:
                        self._probe_inflight.add(tag_key)
                        to_run.append((tag_key, item))
            if to_run:
                def _run_cold(
                    tag_key: tuple[str, int, str],
                    fn: Callable[[int, str], bool],
                    p: int,
                    m: str,
                ) -> bool:
                    try:
                        return fn(p, m)
                    finally:
                        with self._probe_lock:
                            self._probe_inflight.discard(tag_key)

                pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(to_run))
                futs = {
                    (item[0], item[2]): pool.submit(_run_cold, tag_key, item[1], item[2], item[3])
                    for tag_key, item in to_run
                }
                try:
                    done, _ = concurrent.futures.wait(futs.values(), timeout=self.config.probe_timeout)
                    for (kind, port), fut in futs.items():
                        idx = 0 if kind == "tools" else 1
                        if fut in done:
                            try:
                                caps_by_port[port][idx] = bool(fut.result())
                            except Exception:  # noqa: BLE001
                                caps_by_port[port][idx] = False
                        else:
                            caps_by_port[port][idx] = False
                finally:
                    pool.shutdown(wait=False)
            for kind, _, port, _ in cold:
                idx = 0 if kind == "tools" else 1
                if caps_by_port[port][idx] is None:
                    caps_by_port[port][idx] = False

        for port, mid, ctx in vmodels:
            has_tools, has_vision = caps_by_port[port]
            v_entry: dict[str, Any] = {
                "id": "vllm/" + mid,
                "object": "model",
                "owned_by": "vllm",
                "backend": "vllm",
                "capabilities": ["tools"] if has_tools else [],
                "port": port,
                "max_model_len": ctx,
                "starves": False,
                "vision": bool(has_vision),
                "exclusive": True,
            }
            if ctx:
                v_entry["context_length"] = ctx
                v_entry["context_length_source"] = "live (vllm /v1/models)"
            out.append(v_entry)

        # 3. Configured cloud models (never exclusive)
        for mid, spec in self.config.cloud_models.items():
            c_entry: dict[str, Any] = {
                "id": mid,
                "object": "model",
                "owned_by": spec["base_url"],
                "backend": "cloud",
                "capabilities": ["tools"] if spec.get("tools") else [],
                "starves": bool(spec.get("starves")),
                "vision": bool(spec.get("vision")),
                "exclusive": False,
            }
            if spec.get("context_length"):
                c_entry["context_length"] = spec["context_length"]
                c_entry["context_length_source"] = spec.get("context_length_source", "published (config)")
            out.append(c_entry)

        return {"object": "list", "data": out}

    # ── Optional Egress Redactor helpers ──────────────────────────────────

    def redact_json_bytes(self, body: bytes, *, model: str, path: str) -> bytes:
        redactor = self.egress_redactor
        if redactor is None or not hasattr(redactor, "redact_response_obj"):
            return body
        try:
            obj = json.loads(body)
        except ValueError:
            return body
        clean_obj, _ = redactor.redact_response_obj(obj, model=model, path=path)
        return json.dumps(clean_obj).encode("utf-8")

    def make_sse_redactor(self, *, model: str, path: str) -> Any | None:
        redactor = self.egress_redactor
        if redactor is None or not hasattr(redactor, "SSERedactor"):
            return None
        return redactor.SSERedactor(model=model, path=path)


# ── HTTP Server & Handler ─────────────────────────────────────────────────────


class SwitchboardHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], switchboard: Switchboard) -> None:
        self.switchboard = switchboard
        super().__init__(server_address, SwitchboardHandler)


class SwitchboardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: SwitchboardHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _send(
        self,
        code: int,
        obj: Any,
        *,
        ctype: str = "application/json",
        raised: tuple[Any, int] | None = None,
        extra_headers: dict[str, str] | None = None,
        close: bool = False,
    ) -> None:
        payload = obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")
        self.send_response(code)
        if raised:
            self.send_header(
                "X-Switchboard-Max-Tokens-Raised",
                f"{raised[0]}->{raised[1]} (starves model would return empty)",
            )
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _require_auth(self, *, close_on_reject: bool = False) -> bool:
        if self.server.switchboard.check_auth(self.headers.get("Authorization")):
            return True
        self._send(
            401,
            {"error": {"message": "missing or invalid bearer token", "type": "unauthorized"}},
            extra_headers={"WWW-Authenticate": "Bearer"},
            close=close_on_reject,
        )
        return False

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        sb = self.server.switchboard
        if path == "/health":
            self._send(
                200,
                {
                    "service": SERVICE,
                    "version": VERSION,
                    "kind": "llm-switchboard",
                    "host": socket.gethostname().split(".")[0],
                    "backends": ["ollama", "vllm", "cloud"],
                    "auth_required": bool(sb.config.api_key),
                    "ready": True,
                },
            )
            return
        if path == "/v1/models":
            if not self._require_auth():
                return
            self._send(200, sb.list_models())
            return
        self._send(404, {"error": {"message": f"no such route {path}", "type": "not_found"}})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/chat/completions", "/v1/responses"):
            self._send(
                404,
                {"error": {"message": f"no such route {path}", "type": "not_found"}},
                close=True,
            )
            return
        if not self._require_auth(close_on_reject=True):
            return

        sb = self.server.switchboard
        responses_mode = path == "/v1/responses"
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send(400, {"error": {"message": "invalid Content-Length", "type": "bad_request"}})
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._send(400, {"error": {"message": "body is not JSON", "type": "bad_request"}})
            return
        if not isinstance(body, dict):
            self._send(400, {"error": {"message": "body must be a JSON object", "type": "bad_request"}})
            return

        model = body.get("model")
        if not model or not isinstance(model, str):
            self._send(400, {"error": {"message": "model is required", "type": "bad_request"}})
            return

        # Classify FIRST so cloud requests never touch local GPU state.
        klass, base, upstream, spec = sb.classify(model)

        suffix = (
            spec.get("responses_suffix", "/v1/responses")
            if responses_mode
            else spec.get("chat_suffix", "/v1/chat/completions")
        )
        raised: tuple[Any, int] | None = None
        if not responses_mode:
            want = body.get("max_tokens")
            if want is not None and (isinstance(want, bool) or not isinstance(want, (int, float))):
                self._send(
                    400,
                    {
                        "error": {
                            "message": f"max_tokens must be a number, got {type(want).__name__}",
                            "type": "bad_request",
                        }
                    },
                )
                return
            if sb.starves(klass, upstream, spec):
                if want is None or want < sb.config.starve_floor:
                    body = dict(body, max_tokens=sb.config.starve_floor)
                    raised = (want, sb.config.starve_floor)

        # ── CLOUD PATH: forward and RETURN before local GPU state is reachable ──
        if klass == "cloud":
            key_name = spec["api_key_env"]
            provider_alias = spec.get("provider") or None
            try:
                api_key = sb.key_store.get(key_name, alias=provider_alias)
            except Exception as exc:  # noqa: BLE001
                self._send(
                    503,
                    {
                        "error": {
                            "message": (
                                f"cannot obtain key {key_name!r}: {exc}. "
                                f"This is a LOCAL configuration fault — no request was sent to {base}."
                            ),
                            "type": "key_unavailable",
                        }
                    },
                )
                return
            self._forward(
                (base or "") + suffix,
                dict(body, model=upstream),
                path=path,
                public_model=model,
                key=api_key,
                keyname=key_name,
                provider_alias=provider_alias,
                raised=raised,
            )
            return

        # ── LOCAL PATH ONLY below this line ──
        if klass == "vllm" and base is None:
            ports_str = ", ".join(map(str, sb.config.vllm_ports)) or "none"
            self._send(
                503,
                {
                    "error": {
                        "message": (
                            f"vllm/{upstream} is not being served right now — no configured "
                            f"vLLM port ({ports_str}) lists it. Refresh /v1/models."
                        ),
                        "type": "model_not_served",
                    }
                },
            )
            return

        holder, reason = sb.local_gpu_claim()
        if holder:
            caller = (self.headers.get("X-GPU-Holder") or "").strip()
            if caller != holder:
                detail = (
                    f". Caller identified as {caller!r}, which is not the holder."
                    if caller
                    else ". If you ARE the holder, send header X-GPU-Holder: <your claim name>."
                )
                self._send(
                    503,
                    {
                        "error": {
                            "message": (
                                f"local model refused: {holder} holds the local GPU"
                                + (f" — {reason}" if reason else "")
                                + detail
                                + " Cloud models are unaffected and still route normally."
                            ),
                            "type": "gpu_claimed",
                            "holder": holder,
                        }
                    },
                )
                return

        # ── Ollama graded reasoning_effort -> native /api/chat translation ──
        effort: str | None = None
        if klass == "ollama" and not responses_mode:
            raw_effort = body.get("reasoning_effort") or (
                body.get("think") if isinstance(body.get("think"), str) else None
            )
            if isinstance(raw_effort, str) and raw_effort.lower() in ("low", "medium", "high"):
                effort = raw_effort.lower()

        if effort:
            native: dict[str, Any] = {
                "model": upstream,
                "messages": tool_msgs_to_native(body.get("messages") or []),
                "stream": bool(body.get("stream")),
                "think": effort,
                "options": {},
            }
            if body.get("tools"):
                native["tools"] = body["tools"]
            if isinstance(body.get("max_tokens"), (int, float)) and not isinstance(body.get("max_tokens"), bool):
                native["options"]["num_predict"] = int(body["max_tokens"])
            if isinstance(body.get("temperature"), (int, float)) and not isinstance(body.get("temperature"), bool):
                native["options"]["temperature"] = body["temperature"]
            if isinstance(body.get("seed"), (int, float)) and not isinstance(body.get("seed"), bool):
                native["options"]["seed"] = int(body["seed"])

            if native["stream"]:
                self._effort_stream(native, effort, raised, path=path, public_model=model)
                return
            self._effort_non_stream(native, upstream, effort, raised, path=path, public_model=model)
            return

        self._forward(
            (base or "") + suffix,
            dict(body, model=upstream),
            path=path,
            public_model=model,
            raised=raised,
            strip_think=(klass == "vllm" and not responses_mode),
        )

    def _effort_non_stream(
        self,
        native: dict[str, Any],
        upstream: str,
        effort: str,
        raised: tuple[Any, int] | None,
        *,
        path: str,
        public_model: str,
    ) -> None:
        sb = self.server.switchboard
        try:
            req = urllib.request.Request(
                sb.config.ollama_url + "/api/chat",
                data=json.dumps(native).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=sb.config.native_timeout) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read()[:300].decode("utf-8", "replace")
            finally:
                exc.close()
            self._send(
                exc.code,
                {
                    "error": {
                        "message": f"upstream {exc.code} on native think leg: {err_body}",
                        "type": "upstream_error",
                    }
                },
            )
            return
        except Exception as exc:  # noqa: BLE001
            self._send(
                502,
                {
                    "error": {
                        "message": f"native think leg unreachable: {type(exc).__name__}: {exc}",
                        "type": "upstream_unreachable",
                    }
                },
            )
            return

        msg = data.get("message") or {}
        out_msg: dict[str, Any] = {
            "role": "assistant",
            "content": msg.get("content") or "",
            "reasoning": msg.get("thinking") or "",
        }
        if msg.get("tool_calls"):
            out_msg["tool_calls"] = tool_calls_to_openai(msg["tool_calls"])
        out_obj = {
            "id": "effort-translated",
            "object": "chat.completion",
            "model": data.get("model", upstream),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": (
                        "tool_calls" if msg.get("tool_calls") else data.get("done_reason")
                    ),
                    "message": out_msg,
                }
            ],
            "usage": {
                "prompt_tokens": data.get("prompt_eval_count"),
                "completion_tokens": data.get("eval_count"),
            },
        }
        payload = sb.redact_json_bytes(
            json.dumps(out_obj).encode("utf-8"),
            model=public_model,
            path=path,
        )
        self._send(
            200,
            payload,
            raised=raised,
            extra_headers={
                "X-Switchboard-Effort-Translated": f"{effort} (reasoning_effort->native think)"
            },
        )

    def _effort_stream(
        self,
        native: dict[str, Any],
        effort: str,
        raised: tuple[Any, int] | None,
        *,
        path: str,
        public_model: str,
    ) -> None:
        """Translate native Ollama `/api/chat` NDJSON stream into OpenAI SSE."""
        sb = self.server.switchboard
        try:
            req = urllib.request.Request(
                sb.config.ollama_url + "/api/chat",
                data=json.dumps(native).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = urllib.request.urlopen(req, timeout=sb.config.native_timeout)
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read()[:300].decode("utf-8", "replace")
            finally:
                exc.close()
            self._send(
                exc.code,
                {
                    "error": {
                        "message": f"upstream {exc.code} on native think leg: {err_body}",
                        "type": "upstream_error",
                    }
                },
            )
            return
        except Exception as exc:  # noqa: BLE001
            self._send(
                502,
                {
                    "error": {
                        "message": f"native think leg unreachable: {type(exc).__name__}: {exc}",
                        "type": "upstream_unreachable",
                    }
                },
            )
            return

        self.send_response(200)
        self.send_header(
            "X-Switchboard-Effort-Translated",
            f"{effort} (reasoning_effort->native think)",
        )
        if raised:
            self.send_header(
                "X-Switchboard-Max-Tokens-Raised",
                f"{raised[0]}->{raised[1]} (starves model would return empty)",
            )
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

        sse_redactor = sb.make_sse_redactor(model=public_model, path=path)

        def emit(chunk_bytes: bytes) -> None:
            out_bytes = sse_redactor.feed(chunk_bytes) if sse_redactor else chunk_bytes
            if out_bytes:
                self.wfile.write(out_bytes)
                self.wfile.flush()

        try:
            for line in resp:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                msg = data.get("message") or {}
                delta: dict[str, Any] = {}
                if msg.get("content"):
                    delta["content"] = msg["content"]
                if msg.get("thinking"):
                    delta["reasoning"] = msg["thinking"]
                had_tools = bool(msg.get("tool_calls"))
                if had_tools:
                    delta["tool_calls"] = [
                        dict(tc, index=idx)
                        for idx, tc in enumerate(tool_calls_to_openai(msg["tool_calls"]))
                    ]
                chunk: dict[str, Any] = {
                    "id": "effort-translated",
                    "object": "chat.completion.chunk",
                    "model": data.get("model", native["model"]),
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": (
                                ("tool_calls" if had_tools else data.get("done_reason"))
                                if data.get("done")
                                else None
                            ),
                        }
                    ],
                }
                if data.get("done"):
                    chunk["usage"] = {
                        "prompt_tokens": data.get("prompt_eval_count"),
                        "completion_tokens": data.get("eval_count"),
                    }
                emit(b"data: " + json.dumps(chunk).encode("utf-8") + b"\n\n")
                if data.get("done"):
                    break
            emit(b"data: [DONE]\n\n")
            if sse_redactor:
                tail = sse_redactor.finish()
                if tail:
                    self.wfile.write(tail)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

    def _forward(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        path: str,
        public_model: str,
        key: str | None = None,
        keyname: str | None = None,
        provider_alias: str | None = None,
        _retried: bool = False,
        raised: tuple[Any, int] | None = None,
        strip_think: bool = False,
    ) -> None:
        sb = self.server.switchboard
        hdrs = {"Content-Type": "application/json"}
        if key:
            hdrs["Authorization"] = "Bearer " + key
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        streaming = False
        try:
            with urllib.request.urlopen(req, timeout=sb.config.upstream_timeout) as resp:
                if payload.get("stream"):
                    self.send_response(200)
                    if raised:
                        self.send_header(
                            "X-Switchboard-Max-Tokens-Raised",
                            f"{raised[0]}->{raised[1]} (starves model would return empty)",
                        )
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.end_headers()
                    streaming = True

                    sse_redactor = sb.make_sse_redactor(model=public_model, path=path)

                    def write_out(data_bytes: bytes) -> None:
                        out_bytes = sse_redactor.feed(data_bytes) if sse_redactor else data_bytes
                        if out_bytes:
                            self.wfile.write(out_bytes)
                            self.wfile.flush()

                    filt = ThinkStreamFilter(write_out) if strip_think else None
                    for chunk in resp:
                        if filt is not None:
                            filt.feed(chunk)
                        else:
                            write_out(chunk)
                    if filt is not None:
                        filt.close()
                    if sse_redactor is not None:
                        tail = sse_redactor.finish()
                        if tail:
                            self.wfile.write(tail)
                            self.wfile.flush()
                    return

                body = resp.read()
                if strip_think:
                    try:
                        parsed = json.loads(body)
                        for ch in parsed.get("choices") or []:
                            msg = ch.get("message") or {}
                            if isinstance(msg.get("content"), str):
                                msg["content"] = strip_empty_think(msg["content"])
                        body = json.dumps(parsed).encode("utf-8")
                    except (ValueError, AttributeError, TypeError):
                        pass
                body = sb.redact_json_bytes(body, model=public_model, path=path)
                self._send(
                    200,
                    body,
                    raised=raised,
                    ctype=resp.headers.get("Content-Type") or "application/json",
                )
                return
        except urllib.error.HTTPError as exc:
            try:
                if streaming:
                    self._stream_abort(f"upstream {exc.code} mid-stream")
                    return
                if exc.code in (401, 403) and keyname and not _retried:
                    sys.stderr.write(
                        f"[{SERVICE}] {exc.code} from provider — reloading key {keyname!r} and retrying once\n"
                    )
                    try:
                        fresh = sb.key_store.get(keyname, alias=provider_alias, force=True)
                    except Exception as key_exc:  # noqa: BLE001
                        self._send(
                            503,
                            {
                                "error": {
                                    "message": (
                                        f"cannot reload key {keyname!r} after provider {exc.code}: {key_exc}. "
                                        "This is a LOCAL configuration fault."
                                    ),
                                    "type": "key_unavailable",
                                }
                            },
                        )
                        return
                    exc.close()
                    self._forward(
                        url,
                        payload,
                        path=path,
                        public_model=public_model,
                        key=fresh,
                        keyname=keyname,
                        provider_alias=provider_alias,
                        _retried=True,
                        raised=raised,
                        strip_think=strip_think,
                    )
                    return
                err_body = exc.read()[:400].decode("utf-8", "replace")
            finally:
                exc.close()
            sys.stderr.write(f"[{SERVICE}] upstream {exc.code} passed through: {err_body[:200]}\n")
            self._send(
                exc.code,
                {"error": {"message": f"upstream {exc.code}: {err_body}", "type": "upstream_error"}},
            )
            return
        except Exception as exc:  # noqa: BLE001
            if streaming:
                self._stream_abort(f"{type(exc).__name__}: {exc}")
                return
            self._send(
                502,
                {
                    "error": {
                        "message": f"upstream unreachable: {type(exc).__name__}: {exc}",
                        "type": "upstream_unreachable",
                    }
                },
            )
            return

    def _stream_abort(self, reason: str) -> None:
        sys.stderr.write(f"[{SERVICE}] stream aborted: {reason}\n")
        try:
            self.wfile.write(
                (
                    "data: "
                    + json.dumps(
                        {"error": {"message": f"stream aborted: {reason}", "type": "upstream_error"}}
                    )
                    + "\n\n"
                ).encode("utf-8")
            )
            self.wfile.flush()
        except Exception:  # noqa: BLE001
            pass


# ── Server factory & CLI ──────────────────────────────────────────────────────


def create_server(
    config: SwitchboardConfig | None = None,
    *,
    switchboard: Switchboard | None = None,
) -> SwitchboardHTTPServer:
    sb = switchboard or Switchboard(config or load_config())
    return SwitchboardHTTPServer((sb.config.host, sb.config.port), sb)


def selftest(sb: Switchboard) -> int:
    """Offline sanity check: verifies classification and claim-file readability."""
    ok = True
    sample_cloud = next(iter(sb.config.cloud_models), None)
    if sample_cloud:
        klass, _, upstream, _ = sb.classify(sample_cloud)
        ok &= klass == "cloud"
        print(f"  classify cloud model  -> {klass} (upstream={upstream})  {'OK' if klass == 'cloud' else 'FAIL'}")
    else:
        print("  classify cloud model  -> SKIPPED (no cloud models configured)")

    klass_local, _, _, _ = sb.classify("example-local:latest")
    ok &= klass_local == "ollama"
    print(f"  classify local model  -> {klass_local}  {'OK' if klass_local == 'ollama' else 'FAIL'}")

    holder, _ = sb.local_gpu_claim()
    claim_state = f"holder={holder}" if holder else ("disabled" if not sb.config.local_gpu_claim_file else "none")
    print(f"  local GPU claim gate  -> {claim_state} (fails open on unreadable)")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="switchboard.py",
        description="Lightweight local + cloud OpenAI-compatible LLM switchboard.",
    )
    parser.add_argument("--config", help="Path to JSON configuration file (or set SWITCHBOARD_CONFIG)")
    parser.add_argument("--host", help="Bind address (default: 127.0.0.1 or SWITCHBOARD_HOST)")
    parser.add_argument("--port", type=int, help="Listen port (default: 8330 or SWITCHBOARD_PORT)")
    parser.add_argument("--selftest", action="store_true", help="Run offline classification check and exit")
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip background /v1/models capability warmup thread at startup",
    )
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config)
    if args.host:
        cfg.host = args.host
    if args.port is not None:
        cfg.port = args.port

    sb = Switchboard(cfg)
    if args.selftest:
        return selftest(sb)

    if cfg.host not in ("127.0.0.1", "localhost", "::1") and not cfg.api_key:
        sys.stderr.write(
            f"[{SERVICE}] WARNING: binding to {cfg.host}:{cfg.port} without SWITCHBOARD_API_KEY "
            "exposes upstream provider credentials to anyone who can reach this port.\n"
        )

    srv = create_server(switchboard=sb)
    print(
        f"[{SERVICE}] v{VERSION} listening on http://{cfg.host}:{cfg.port} — "
        f"ollama={cfg.ollama_url} vllm_ports={cfg.vllm_ports} "
        f"cloud={len(cfg.cloud_models)} auth={'on' if cfg.api_key else 'off'}",
        flush=True,
    )
    if not args.no_warmup:
        threading.Thread(target=sb.list_models, daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
