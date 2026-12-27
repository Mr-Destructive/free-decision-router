"""Generic endpoint provider: any decision or OpenAI-compatible API.

One class serves two purposes:

* **Caller endpoints** – a caller sends ``X-Provider-Base-URL`` (+ key); the
  router lists the endpoint's models, detects which dialect it speaks and picks
  a model.
* **Registry entries** – every provider in ``registry/providers.json`` is an
  instance with a fixed name, dialect and model list, so new providers are added
  as data, without code changes.

Dialects:
    jev               POST {base}/decisions   Jev / Clef shape (OpenRouter, AIML…)
    jev-systemone     POST {base}/systemone   Jev shape at TypeSafe's path
    openai-decisions  POST {base}/decisions   input + questions[] (predicate/choice/score)
    chat              POST {base}/chat/completions, emulated as a decision model
"""
from __future__ import annotations

import hashlib
import ipaddress
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .models import DecisionRequest
from .providers import (
    CallerHeaderError,
    Decision,
    EmulatedProvider,
    OVHClefProvider,
    Provider,
    ProviderError,
    check_answers,
)

DIALECTS = ("jev", "jev-systemone", "openai-decisions", "chat")
NATIVE_DIALECTS = ("jev", "jev-systemone", "openai-decisions")
CANONICAL = ("jev", "jev-1.14", "jev-1.13", "clef", "clef-flash", "clef-2", "clef-omni")

# Prefixes that name exactly one issuer. A key is only sent to the issuer its
# prefix names, never sprayed across providers. Plain "sk-..." keys (OpenAI,
# DeepSeek, Moonshot, DashScope, most new labs) are ambiguous: send a base URL.
KEY_PRESETS: list[tuple[str, str, str]] = [
    ("sk-ant-", "anthropic", "https://api.anthropic.com/v1"),
    ("gsk_", "groq", "https://api.groq.com/openai/v1"),
    ("xai-", "xai", "https://api.x.ai/v1"),
    ("hf_", "huggingface", "https://router.huggingface.co/v1"),
    ("AIza", "google", "https://generativelanguage.googleapis.com/v1beta/openai"),
    ("pplx-", "perplexity", "https://api.perplexity.ai"),
    ("nvapi-", "nvidia", "https://integrate.api.nvidia.com/v1"),
    ("csk-", "cerebras", "https://api.cerebras.ai/v1"),
]


def model_matches(model_id: str, canonical: str) -> bool:
    """Does a provider's model id serve a canonical name?

    "typesafe/jev-1.14" and "jev-1.13-free" serve "jev"; "jev-1.13-free" serves
    "jev-1.13"; "cloudflare/clef-flash" serves "clef-flash" but not "clef".
    """
    segment = model_id.lower().rsplit("/", 1)[-1].lstrip("~")
    segment = re.sub(r"(:free|-free|:latest)$", "", segment)
    if canonical == "jev":
        return segment.startswith("jev")
    if canonical == "clef":
        return segment in ("clef", "clef-latest")
    return segment == canonical or segment.startswith(canonical + "-") or segment.startswith(canonical + ".")


def preset_for_key(key: str) -> tuple[str, str] | None:
    for prefix, label, base_url in KEY_PRESETS:
        if key.startswith(prefix):
            return label, base_url
    return None


_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home", ".corp")


def check_base_url(raw: str) -> str:
    """Accept a base URL (or a full .../chat/completions or .../decisions URL); refuse internal hosts."""
    parts = urlsplit(raw.strip())
    if parts.scheme != "https":
        raise CallerHeaderError("X-Provider-Base-URL must use https")
    if parts.username or parts.password:
        raise CallerHeaderError("X-Provider-Base-URL must not contain credentials")
    host = (parts.hostname or "").lower()
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if not ip.is_global:
            raise CallerHeaderError("X-Provider-Base-URL must be a public host")
    elif host == "localhost" or host.endswith(_BLOCKED_SUFFIXES) or "." not in host:
        raise CallerHeaderError("X-Provider-Base-URL must be a public host")
    path = re.sub(r"/(chat/completions|decisions|systemone|models)/*$", "", parts.path.rstrip("/"))
    return urlunsplit(("https", parts.netloc, path, "", "")).rstrip("/")


DECISION_MODEL = re.compile(r"(jev|clef|decide|decision)", re.IGNORECASE)
NOT_CHAT = re.compile(
    r"(embed|tts|whisper|transcri|speech|audio|image|dall-e|diffusion|sdxl|flux|rerank|guard|moderation|"
    r"ocr|translate|summari[sz]|realtime|search|-vl-|vision)",
    re.IGNORECASE,
)
FLAGSHIP = re.compile(
    r"(gpt-5|gpt-4\.1|claude|gemini-[23]|deepseek|qwen3|kimi|glm-[45]|minimax|grok|llama-4|mistral-large|"
    r"nemotron-3-(super|ultra))",
    re.IGNORECASE,
)


def chat_model_score(model_id: str, prefer_free: bool = False) -> float:
    sizes = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)b(?![a-z])", model_id, re.IGNORECASE)]
    score = max(sizes) if sizes else 0.0
    if FLAGSHIP.search(model_id):
        score += 500
    if re.search(r"(mini|nano|lite|tiny|small)(?![a-z])", model_id, re.IGNORECASE):
        score -= 50
    if prefer_free and re.search(r"[:-]free$", model_id, re.IGNORECASE):
        score += 10_000
    return score


def rank_chat_models(ids: list[str], prefer_free: bool = False) -> list[str]:
    """Best guess at the strongest general chat models in a /models list.
    Without a key, ":free"/"-free" models go first: the others will refuse."""
    usable = [(i, m) for i, m in enumerate(ids) if not NOT_CHAT.search(m) and not DECISION_MODEL.search(m)]
    usable.sort(key=lambda pair: (-chat_model_score(pair[1], prefer_free), pair[0]))
    return [m for _, m in usable]


@dataclass
class Discovery:
    models: list[str]
    dialect: str | None
    expires: float = field(default=0.0)


DISCOVERY_TTL = 3600.0
_discovery_cache: dict[str, Discovery] = {}


def _ruled_out(error: ProviderError) -> bool:
    """A native try that failed for a lasting reason (route missing, shape refused)."""
    return error.status in (400, 404, 405, 415, 422, 501)


class CustomProvider(Provider):
    """Any endpoint. See the module docstring."""

    supports_box = True
    supports_images = True
    timeout = 60

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        dialect: str | None = None,
        label: str | None = None,
        *,
        name: str = "custom",
        models: list[str] | None = None,
        smartness: int = 125,  # a caller endpoint: the caller pointed at it on purpose
        shared: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.dialect_hint = dialect
        self.label = label
        self.name = name
        self.static_models = list(models) if models else None
        self.smartness = smartness
        self.shared = shared
        self.extra_headers = dict(headers or {})
        self.host = urlsplit(self.base_url).netloc
        self.emulated = dialect == "chat"

    # --- identity -----------------------------------------------------------

    @property
    def default_model(self) -> str:  # type: ignore[override]
        return self.static_models[0] if self.static_models else "auto-detect"

    @property
    def who(self) -> str:
        return self.label or (self.name if self.name != "custom" else self.host)

    def serves(self, canonical: str) -> bool:
        if self.name == "custom":
            return canonical == "custom" or canonical in CANONICAL
        if self.dialect_hint == "chat":
            return canonical == "emulated"
        return any(model_matches(m, canonical) for m in self.static_models or [])

    def resolve(self, model: str | None) -> str:
        return model or self.default_model

    def _headers(self) -> dict[str, str]:
        headers = dict(self.extra_headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    # --- discovery ----------------------------------------------------------

    def _cache_key(self) -> str:
        digest = hashlib.sha256(self.api_key.encode()).hexdigest()[:16] if self.api_key else "anon"
        return f"{self.base_url}|{digest}"

    async def list_models(self) -> list[str]:
        payload = await self._request_json("GET", f"{self.base_url}/models", headers=self._headers(), timeout=15)
        items = payload if isinstance(payload, list) else (payload.get("data") or payload.get("models") or [])
        ids = []
        for item in items:
            model_id = item if isinstance(item, str) else (item.get("id") or item.get("name")) if isinstance(item, dict) else None
            if isinstance(model_id, str):
                ids.append(model_id)
        return ids

    async def discover(self) -> Discovery:
        if self.static_models is not None:
            return Discovery(self.static_models, self.dialect_hint, float("inf"))
        key = self._cache_key()
        cached = _discovery_cache.get(key)
        if cached and cached.expires > time.monotonic():
            return cached
        models: list[str] = []
        try:
            models = await self.list_models()
        except ProviderError as error:
            if error.status in (401, 403):
                raise ProviderError(f"{self.host} rejected the key: {error}", status=error.status) from error
        discovery = Discovery(models, self.dialect_hint or (cached.dialect if cached else None), time.monotonic() + DISCOVERY_TTL)
        _discovery_cache[key] = discovery
        return discovery

    async def inspect(self) -> dict[str, Any]:
        discovery = await self.discover()
        return {
            "base_url": self.base_url,
            "preset": self.label,
            "dialect": discovery.dialect or "not yet detected (found on first decision)",
            "decision_models": [m for m in discovery.models if DECISION_MODEL.search(m)],
            "best_chat_models": rank_chat_models(discovery.models, prefer_free=not self.api_key)[:5],
            "model_count": len(discovery.models),
        }

    # --- calls ----------------------------------------------------------------

    async def _native(self, request: DecisionRequest, dialect: str, model: str) -> Decision:
        if dialect == "openai-decisions":
            ovh = OVHClefProvider()
            ovh.check_supported(request)
            payload = await self._request_json("POST", f"{self.base_url}/decisions", ovh._translate(request, model), self._headers())
            answers = ovh._answers(request, payload)
            usage = payload.get("usage", {}) if isinstance(payload, dict) else {}
            return Decision(answers, str(payload.get("model", model)), self.who, usage=usage)
        path = "systemone" if dialect == "jev-systemone" else "decisions"
        body: dict[str, Any] = {
            "model": model,
            "state": request.state,
            "questions": {qid: q.model_dump(exclude_none=True) for qid, q in request.questions.items()},
        }
        if request.images:
            body["images"] = request.images
        payload = await self._request_json("POST", f"{self.base_url}/{path}", body, self._headers())
        result = payload.get("result", payload) if isinstance(payload, dict) else {}
        if not isinstance(result, dict):
            result = {}
        answers = check_answers(request, result.get("answers"), self.who)
        return Decision(answers, str(result.get("model", model)), self.who, usage=result.get("usage") or {})

    async def _chat(self, request: DecisionRequest, model: str) -> Decision:
        if request.images:
            raise ProviderError(f"{self.who}: images need a native decision endpoint", unsupported=True)
        if any(q.type == "box" for q in request.questions.values()):
            raise ProviderError(f"{self.who}: box questions need a native decision endpoint", unsupported=True)
        emulator = EmulatedProvider()
        emulator.name = self.who
        emulator.endpoint = f"{self.base_url}/chat/completions"
        emulator.fallback_models = [model]
        emulator.extra_headers = self._headers()
        return await emulator.try_model(request, model)

    def _attempts(self, discovery: Discovery, wanted: str | None) -> list[tuple[str, str]]:
        ids = discovery.models
        decision_ids = [m for m in ids if DECISION_MODEL.search(m)]
        known = discovery.dialect
        attempts: list[tuple[str, str]] = []
        if known in NATIVE_DIALECTS:
            model = wanted or (decision_ids[0] if decision_ids else (ids[0] if self.static_models else None))
            if model:
                attempts.append((known, model))
            return attempts
        if known is None:
            model = wanted or (decision_ids[0] if decision_ids else None)
            if model:
                attempts += [(d, model) for d in NATIVE_DIALECTS]
        chat_ids = [wanted] if wanted else (ids if self.static_models else rank_chat_models(ids, not self.api_key))
        attempts += [("chat", m) for m in chat_ids[:3]]
        return attempts

    async def decide(self, request: DecisionRequest, model: str | None = None) -> Decision:
        discovery = await self.discover()
        wanted = model if model and model not in ("custom", "emulated") else None
        if wanted in CANONICAL:
            ids = discovery.models
            match = next((m for m in ids if model_matches(m, wanted)), None)
            if not match:
                raise ProviderError(f"{self.who} does not list a {wanted} model", unsupported=True)
            wanted = match
        attempts = self._attempts(discovery, wanted)
        if not attempts:
            raise ProviderError(f'{self.who}: could not list models; name one with "model": "custom:<model-id>"', unsupported=True)
        errors: list[str] = []
        all_rate_limited = True
        native_ruled_out = True
        for dialect, candidate in attempts:
            try:
                decision = await (self._chat(request, candidate) if dialect == "chat" else self._native(request, dialect, candidate))
            except ProviderError as error:
                errors.append(f"{dialect}/{candidate}: {error}")
                # With a key, 401/403 means the key is bad: stop. Without one, it
                # only means this model needs a key: try the next.
                if error.status in (401, 403) and self.api_key:
                    raise ProviderError(f"{self.who} rejected the key: {error}", status=error.status) from error
                all_rate_limited = all_rate_limited and error.rate_limited
                if dialect != "chat" and not _ruled_out(error):
                    native_ruled_out = False
                continue
            # Remember what works; only settle on "chat" when native is truly absent.
            if self.static_models is None and (dialect != "chat" or native_ruled_out):
                discovery.dialect = dialect
            via = {"base_url": self.base_url, "dialect": dialect}
            return Decision(decision.answers, decision.model, self.who, decision.emulated, decision.usage, via)
        raise ProviderError(f"{self.who} failed: {' | '.join(errors)}", rate_limited=all_rate_limited)
