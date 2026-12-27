"""Decision backends.

Three kinds of provider:

* **Native, anonymous** – a real decision model served with no key
  (OVHcloud AI Endpoints' anonymous ``clef-flash``).
* **Native, keyed** – real Jev / Clef through TypeSafe, OpenRouter,
  Cloudflare Workers AI or AIML API, enabled only when their env key is set.
* **Emulated, anonymous** – a free, key-less chat LLM prompted to answer the
  questions as JSON probabilities, then normalised into the exact Jev answer
  shape. Lower fidelity (the probabilities are self-reported), but always
  there when the native backends are throttled.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any

import httpx

from .models import DecisionRequest, Question


MAX_RESPONSE_BYTES = 4 * 1024 * 1024


class CallerHeaderError(ValueError):
    """The caller's key headers cannot be used as sent (answered with HTTP 400)."""


class ProviderError(RuntimeError):
    """A provider did not produce a usable decision."""

    def __init__(self, message: str, *, rate_limited: bool = False, unsupported: bool = False, status: int = 0) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited
        self.unsupported = unsupported
        self.status = status


@dataclass(frozen=True)
class Decision:
    answers: dict[str, dict[str, Any]]
    model: str
    provider: str
    emulated: bool = False
    usage: dict[str, Any] = field(default_factory=dict)
    via: dict[str, str] | None = None  # custom endpoint: base_url and detected dialect


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _nonneg(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if number != number or number in (float("inf"), float("-inf")):
        return 0.0
    return max(0.0, number)


def _clamp01(value: Any) -> float:
    return min(1.0, _nonneg(value))


def _normalise_distribution(raw: dict[str, Any], keys: list[str], fallback: str | None = None) -> dict[str, float]:
    # Raw weights need not sum to 1 (or be <= 1); only negatives are dropped.
    probs = {key: _nonneg(raw.get(key, 0)) for key in keys}
    total = sum(probs.values())
    if total <= 0:
        if fallback in probs:
            return {key: (1.0 if key == fallback else 0.0) for key in keys}
        return {key: round(1 / len(keys), 4) for key in keys}
    return {key: round(value / total, 4) for key, value in probs.items()}


def choice_answer(question: Question, raw_probs: dict[str, Any], picked: str | None = None) -> dict[str, Any]:
    keys = list(question.criteria or {})
    probs = _normalise_distribution(raw_probs, keys, picked)
    choice = max(probs, key=probs.get)
    return {"type": "choice", "choice": choice, "confidence": probs[choice], "probabilities": probs}


def score_answer(question: Question, raw_probs: dict[str, Any], picked: Any = None) -> dict[str, Any]:
    levels = list(question.criteria or [])
    keys = [str(i) for i in range(len(levels))]
    fallback = None
    if picked is not None:
        try:
            fallback = str(min(len(levels) - 1, max(0, round(float(picked)))))
        except (TypeError, ValueError):
            fallback = None
    probs = _normalise_distribution({str(k): v for k, v in raw_probs.items()}, keys, fallback)
    score = round(sum(int(k) * p for k, p in probs.items()), 4)
    return {
        "type": "score",
        "score": score,
        "confidence": max(probs.values()),
        "legend": {str(i): _text(level) for i, level in enumerate(levels)},
        "probabilities": probs,
    }


def noul_answer(p_yes: Any) -> dict[str, Any]:
    return {"type": "noul", "noul": round(_clamp01(p_yes), 4)}


def check_answers(request: DecisionRequest, answers: Any, provider: str) -> dict[str, dict[str, Any]]:
    """Make sure a native backend answered every question with the right type."""
    if not isinstance(answers, dict):
        raise ProviderError(f"{provider} returned no answers object")
    missing = [qid for qid in request.questions if qid not in answers]
    if missing:
        raise ProviderError(f"{provider} did not answer: {', '.join(missing)}")
    for qid, question in request.questions.items():
        answer = answers[qid]
        if not isinstance(answer, dict):
            raise ProviderError(f"{provider} answered {qid} with a non-object")
        answer.setdefault("type", question.type)
    return {qid: answers[qid] for qid in request.questions}


# ---------------------------------------------------------------------------
# base classes
# ---------------------------------------------------------------------------

class Provider:
    """A decision backend.

    ``smartness`` ranks providers: higher runs first; lower ones are fallbacks.
    ``models`` maps the router's canonical model names (``jev``, ``clef-flash``,
    ...) to the id this backend expects.
    """
    name: str
    default_model: str
    smartness: int = 0
    emulated: bool = False
    # False for a provider built from the caller's own key: its 429s must not
    # put the provider on cooldown for everyone else.
    shared: bool = True
    models: dict[str, str] = {}
    supports_images: bool = False
    supports_box: bool = False
    timeout: float = 90

    def resolve(self, model: str | None) -> str:
        """Canonical name or raw backend id → backend id."""
        if not model:
            return self.models.get(self.default_model, self.default_model)
        return self.models.get(model, model)

    def serves(self, canonical: str) -> bool:
        return canonical in self.models

    def check_supported(self, request: DecisionRequest) -> None:
        if request.images and not self.supports_images:
            raise ProviderError(f"{self.name} does not accept images", unsupported=True)
        if not self.supports_box and any(q.type == "box" for q in request.questions.values()):
            raise ProviderError(f"{self.name} does not support box questions", unsupported=True)

    async def decide(self, request: DecisionRequest, model: str | None = None) -> Decision:
        raise NotImplementedError

    async def probe(self) -> tuple[bool, float, str, str]:
        """Health check: one yes/no and one choice question. Returns (alive, latency_ms, model, error)."""
        start = time.monotonic()
        try:
            request = DecisionRequest(
                state="The customer writes: my card was charged twice, please refund me.",
                questions={
                    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
                    "team": {"type": "choice", "instructions": "Which team should handle this?",
                             "criteria": {"billing": "payments and refunds", "tech": "bugs and outages"}},
                },
            )
            decision = await self.decide(request)
            return True, (time.monotonic() - start) * 1000, decision.model, ""
        except Exception as error:  # noqa: BLE001 - a probe reports every failure
            return False, (time.monotonic() - start) * 1000, "", str(error)

    async def _request_json(
        self, method: str, url: str, body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None, timeout: float | None = None,
    ) -> Any:
        all_headers = dict(headers or {})
        if body is not None:
            all_headers["Content-Type"] = "application/json"
        try:
            # httpx does not follow redirects by default, so a key never leaves the named host.
            async with httpx.AsyncClient(timeout=timeout or self.timeout) as client:
                response = await client.request(method, url, json=body, headers=all_headers)
        except httpx.HTTPError as error:
            raise ProviderError(f"{self.name} request failed: {error!r}") from error
        status = response.status_code
        if status == 429:
            raise ProviderError(f"{self.name} is rate limited (429)", rate_limited=True, status=429)
        if 300 <= status < 400:
            raise ProviderError(f"{self.name} redirected (HTTP {status}); redirects are not followed", status=status)
        if len(response.content) > MAX_RESPONSE_BYTES:
            raise ProviderError(f"{self.name} response too large")
        if status >= 400:
            raise ProviderError(f"{self.name} HTTP {status}: {response.text[:300]}", status=status)
        try:
            return response.json()
        except ValueError as error:
            raise ProviderError(f"{self.name} returned non-JSON: {response.text[:200]}") from error

    async def _post_json(self, url: str, body: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
        return await self._request_json("POST", url, body, headers)


class KeyedProvider(Provider):
    env_key: str
    api_key: str | None = None

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv(self.env_key) or None
        if api_key:
            self.shared = False

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _auth(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}


# ---------------------------------------------------------------------------
# native decision models
# ---------------------------------------------------------------------------

class OVHClefProvider(Provider):
    """OVHcloud AI Endpoints' anonymous ``clef-flash``.

    ``/v1/decisions`` on the anonymous OVH endpoint serves Cloudflare's
    open-weight Clef-flash with no key. It speaks an OpenAI-style decisions
    dialect (``input`` + a ``questions`` array of ``predicate`` / ``choice`` /
    ``score``), so requests and answers are translated to and from Jev's shape.
    The shared pool allows about 2 requests a minute.
    """
    name = "ovh"
    endpoint = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/decisions"
    default_model = "clef-flash"
    models = {"clef-flash": "clef-flash"}
    smartness = 80

    def _translate(self, request: DecisionRequest, model: str) -> dict[str, Any]:
        questions: list[dict[str, Any]] = []
        for qid, question in request.questions.items():
            instructions = _text(question.instructions)
            if question.type == "noul":
                if isinstance(question.criteria, dict):
                    hints = "; ".join(f"{k} = {_text(v)}" for k, v in question.criteria.items())
                    instructions = f"{instructions}\n({hints})"
                questions.append({"id": qid, "type": "predicate", "instructions": instructions})
            elif question.type == "choice":
                choices = []
                for key, description in (question.criteria or {}).items():
                    item: dict[str, Any] = {"value": key}
                    if description is not None:
                        item["description"] = _text(description)
                    choices.append(item)
                questions.append({"id": qid, "type": "choice", "instructions": instructions, "choices": choices})
            elif question.type == "score":
                levels = [{"label": _text(level)} for level in question.criteria or []]
                questions.append({"id": qid, "type": "score", "instructions": instructions, "levels": levels})
        return {"model": model, "input": _text(request.state), "questions": questions}

    def _answers(self, request: DecisionRequest, payload: Any) -> dict[str, dict[str, Any]]:
        if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
            payload = payload["result"]
        raw = payload.get("answers") if isinstance(payload, dict) else None
        if raw is None and isinstance(payload, dict):
            raw = payload.get("decisions")
        # Answers may come back keyed by id or as a list of {"id": ...}.
        if isinstance(raw, list):
            raw = {item.get("id"): item for item in raw if isinstance(item, dict)}
        if not isinstance(raw, dict):
            raise ProviderError(f"ovh returned an unexpected shape: {json.dumps(payload)[:300]}")
        answers: dict[str, dict[str, Any]] = {}
        for qid, question in request.questions.items():
            item = raw.get(qid)
            if not isinstance(item, dict):
                raise ProviderError(f"ovh did not answer {qid}")
            answers[qid] = self._answer(question, item)
        return answers

    @staticmethod
    def _probabilities(item: dict[str, Any], key_field: str) -> dict[str, Any]:
        probs = item.get("probabilities")
        if isinstance(probs, dict):
            return probs
        if isinstance(probs, list):  # [{"value": "billing", "probability": 0.9}, ...]
            return {
                str(entry.get(key_field, entry.get("value", entry.get("label", index)))): entry.get("probability", 0)
                for index, entry in enumerate(probs) if isinstance(entry, dict)
            }
        return {}

    def _answer(self, question: Question, item: dict[str, Any]) -> dict[str, Any]:
        if question.type == "noul":
            for key in ("noul", "probability", "p", "score", "confidence"):
                if key in item and not isinstance(item[key], bool):
                    return noul_answer(item[key])
            value = item.get("value", item.get("answer"))
            if isinstance(value, bool):
                return noul_answer(1.0 if value else 0.0)
            raise ProviderError(f"ovh predicate answer unreadable: {item}")
        if question.type == "choice":
            picked = item.get("choice", item.get("value", item.get("answer")))
            return choice_answer(question, self._probabilities(item, "value"), picked)
        levels = [_text(level) for level in question.criteria or []]
        probs = self._probabilities(item, "level")
        # Map label-keyed probabilities back to level indexes.
        probs = {str(levels.index(k)) if k in levels else k: v for k, v in probs.items()}
        return score_answer(question, probs, item.get("score", item.get("level", item.get("value"))))

    async def decide(self, request: DecisionRequest, model: str | None = None) -> Decision:
        self.check_supported(request)
        backend_model = self.resolve(model)
        payload = await self._post_json(self.endpoint, self._translate(request, backend_model))
        answers = self._answers(request, payload)
        usage = payload.get("usage", {}) if isinstance(payload, dict) else {}
        return Decision(answers, str(payload.get("model", backend_model)), self.name, usage=usage)


class TypeSafeProvider(KeyedProvider):
    """TypeSafe's own Jev endpoint (``TYPESAFE_API_KEY``)."""
    name = "typesafe"
    endpoint = "https://api.typesafe.ai/v1/systemone"
    env_key = "TYPESAFE_API_KEY"
    default_model = "jev"
    models = {"jev": "jev-latest", "jev-1.14": "jev-1.14", "jev-1.13": "jev-1.13"}
    supports_box = True
    smartness = 100

    async def decide(self, request: DecisionRequest, model: str | None = None) -> Decision:
        self.check_supported(request)
        backend_model = self.resolve(model)
        body = {"model": backend_model, "state": request.state, "questions": _native_questions(request)}
        payload = await self._post_json(self.endpoint, body, self._auth())
        answers = check_answers(request, payload.get("answers"), self.name)
        return Decision(answers, str(payload.get("model", backend_model)), self.name, usage=payload.get("usage", {}))


class OpenRouterProvider(KeyedProvider):
    """OpenRouter's Decisions API (``OPENROUTER_API_KEY``): Jev and Clef."""
    name = "openrouter"
    endpoint = "https://openrouter.ai/api/v1/decisions"
    env_key = "OPENROUTER_API_KEY"
    default_model = "jev"
    models = {
        "jev": "~typesafe/jev-latest",
        "jev-1.14": "typesafe/jev-1.14",
        "jev-1.13": "typesafe/jev-1.13",
        "clef": "cloudflare/clef",
        "clef-flash": "cloudflare/clef-flash",
        "clef-omni": "cloudflare/clef-omni",
    }
    supports_images = True
    supports_box = True
    smartness = 95

    async def decide(self, request: DecisionRequest, model: str | None = None) -> Decision:
        self.check_supported(request)
        backend_model = self.resolve(model)
        state: Any = request.state
        if request.images:
            # OpenRouter takes images as image_url parts inside a state array.
            state = [state, *({"type": "image_url", "image_url": {"url": url}} for url in request.images)]
        body = {"model": backend_model, "state": state, "questions": _native_questions(request)}
        payload = await self._post_json(self.endpoint, body, self._auth())
        answers = check_answers(request, payload.get("answers"), self.name)
        return Decision(answers, str(payload.get("model", backend_model)), self.name, usage=payload.get("usage", {}))


class AIMLProvider(KeyedProvider):
    """AIML API's decisions endpoint (``AIMLAPI_KEY``): Jev."""
    name = "aimlapi"
    endpoint = "https://api.aimlapi.com/v1/decisions"
    env_key = "AIMLAPI_KEY"
    default_model = "jev"
    models = {"jev": "typesafe/jev-1.14", "jev-1.14": "typesafe/jev-1.14", "jev-1.13": "typesafe/jev-1.13"}
    smartness = 85

    async def decide(self, request: DecisionRequest, model: str | None = None) -> Decision:
        self.check_supported(request)
        backend_model = self.resolve(model)
        body = {"model": backend_model, "state": request.state, "questions": _native_questions(request)}
        payload = await self._post_json(self.endpoint, body, self._auth())
        answers = check_answers(request, payload.get("answers"), self.name)
        return Decision(answers, str(payload.get("model", backend_model)), self.name, usage=payload.get("usage", {}))


class CloudflareProvider(KeyedProvider):
    """Cloudflare Workers AI (``CLOUDFLARE_API_TOKEN`` + ``CLOUDFLARE_ACCOUNT_ID``): Clef family.

    The free plan includes 10,000 Neurons a day. The REST response wraps the
    body in ``result``.
    """
    name = "cloudflare"
    env_key = "CLOUDFLARE_API_TOKEN"
    default_model = "clef"
    models = {"clef": "clef", "clef-flash": "clef-flash", "clef-2": "clef-2", "clef-omni": "clef-omni"}
    supports_images = True
    smartness = 90

    def __init__(self, api_key: str | None = None, account_id: str | None = None) -> None:
        super().__init__(api_key)
        self.account_id = account_id or os.getenv("CLOUDFLARE_ACCOUNT_ID", "")

    @property
    def enabled(self) -> bool:
        return bool(self.api_key and self.account_id)

    async def decide(self, request: DecisionRequest, model: str | None = None) -> Decision:
        self.check_supported(request)
        backend_model = self.resolve(model)
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/ai/run/@cf/cloudflare/{backend_model}"
        # The body's model must match the model in the URL.
        body: dict[str, Any] = {"model": backend_model, "state": request.state, "questions": _native_questions(request)}
        if request.images:
            body["images"] = request.images
        payload = await self._post_json(url, body, self._auth())
        result = payload.get("result", payload) if isinstance(payload, dict) else {}
        if isinstance(payload, dict) and payload.get("success") is False:
            raise ProviderError(f"cloudflare error: {payload.get('errors')}")
        answers = check_answers(request, result.get("answers"), self.name)
        return Decision(answers, str(result.get("model", backend_model)), self.name, usage=result.get("usage", {}))


def _native_questions(request: DecisionRequest) -> dict[str, Any]:
    return {qid: q.model_dump(exclude_none=True) for qid, q in request.questions.items()}


# ---------------------------------------------------------------------------
# emulated decisions on free chat LLMs
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a decision model. You never write prose. You read a STATE and answer "
    "every QUESTION with calibrated probabilities. Respond with a single JSON object "
    "and nothing else: no markdown, no explanation."
)


def build_emulation_prompt(request: DecisionRequest) -> tuple[str, dict[str, str]]:
    """Build the chat prompt. Question ids are replaced by q1, q2, ... so the id
    itself never carries meaning (as with Jev, only instructions and criteria do)."""
    aliases: dict[str, str] = {}
    lines = ["STATE:", _text(request.state) or "(empty)", "", "QUESTIONS (answer every one):"]
    example: dict[str, Any] = {}
    for index, (qid, question) in enumerate(request.questions.items(), start=1):
        alias = f"q{index}"
        aliases[alias] = qid
        instructions = _text(question.instructions)
        if question.type == "noul":
            lines.append(f'- "{alias}" (yes/no): {instructions}')
            if isinstance(question.criteria, dict):
                for key, value in question.criteria.items():
                    lines.append(f"    {key}: {_text(value)}")
            lines.append('    Answer as {"p_yes": <probability 0..1 that the answer is yes/true>}')
            example[alias] = {"p_yes": 0.0}
        elif question.type == "choice":
            lines.append(f'- "{alias}" (pick one option): {instructions}')
            for key, description in (question.criteria or {}).items():
                lines.append(f'    "{key}"' + (f": {_text(description)}" if description is not None else ""))
            lines.append('    Answer as {"probabilities": {<option>: <p>, ...}} over exactly these options, summing to 1')
            example[alias] = {"probabilities": {key: 0.0 for key in question.criteria or {}}}
        elif question.type == "score":
            lines.append(f'- "{alias}" (score on a scale): {instructions}')
            for level, description in enumerate(question.criteria or []):
                lines.append(f"    {level}: {_text(description)}")
            lines.append('    Answer as {"probabilities": {"0": <p>, "1": <p>, ...}} over every level, summing to 1')
            example[alias] = {"probabilities": {str(i): 0.0 for i in range(len(question.criteria or []))}}
    lines += ["", "Return JSON shaped exactly like this (with real probabilities):", json.dumps(example)]
    return "\n".join(lines), aliases


def _extract_json(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])


def parse_emulated(request: DecisionRequest, reply: str, aliases: dict[str, str]) -> dict[str, dict[str, Any]]:
    data = _extract_json(reply)
    answers: dict[str, dict[str, Any]] = {}
    for alias, qid in aliases.items():
        item = data.get(alias, data.get(qid))
        if item is None:
            raise ValueError(f"reply skipped {alias}")
        question = request.questions[qid]
        if question.type == "noul":
            value = item.get("p_yes", item.get("noul")) if isinstance(item, dict) else item
            if isinstance(value, bool):
                value = 1.0 if value else 0.0
            answers[qid] = noul_answer(value)
        else:
            probs = item.get("probabilities", item) if isinstance(item, dict) else {}
            if not isinstance(probs, dict):
                raise ValueError(f"reply for {alias} has no probabilities")
            build = choice_answer if question.type == "choice" else score_answer
            answers[qid] = build(question, probs)
    return answers


_REPAIR_PROMPT = (
    "That reply was not usable: {error}. Reply again with only the JSON object, shaped exactly "
    "like the example, with every question id present."
)

# (endpoint, model) pairs that refused response_format=json_object.
_NO_JSON_MODE: set[tuple[str, str]] = set()


class EmulatedProvider(Provider):
    """An OpenAI-compatible chat endpoint used as a decision model.

    Asks for JSON mode where the endpoint supports it (dropped automatically
    when refused), and gives a model one repair turn when its reply does not
    parse. Tries each model in ``fallback_models`` until one works.
    """
    emulated = True
    name = "emulated"
    endpoint: str = ""
    fallback_models: list[str] = []
    api_key: str | None = None
    user_agent: str | None = None
    extra_headers: dict[str, str] = {}
    timeout = 60

    @property
    def default_model(self) -> str:  # type: ignore[override]
        return self.fallback_models[0] if self.fallback_models else "auto"

    def serves(self, canonical: str) -> bool:
        return canonical == "emulated"

    def resolve(self, model: str | None) -> str:
        return model if model and model != "emulated" else self.default_model

    def _headers(self) -> dict[str, str]:
        headers = dict(self.extra_headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.user_agent:
            headers["User-Agent"] = self.user_agent
        return headers

    async def _complete(self, model: str, messages: list[dict[str, str]]) -> tuple[str, str]:
        body: dict[str, Any] = {"model": model, "temperature": 0, "stream": False, "messages": messages}
        json_mode = (self.endpoint, model) not in _NO_JSON_MODE
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            payload = await self._post_json(self.endpoint, body, self._headers())
        except ProviderError as error:
            if not (json_mode and error.status in (400, 422)):
                raise
            # The endpoint refused JSON mode: remember, and ask again without it.
            _NO_JSON_MODE.add((self.endpoint, model))
            body.pop("response_format")
            payload = await self._post_json(self.endpoint, body, self._headers())
        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError(f"{self.name} returned no message") from error
        content = message.get("content") or message.get("reasoning") or message.get("reasoning_content") or ""
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        return str(content), str(payload.get("model", model))

    async def try_model(self, request: DecisionRequest, model: str) -> Decision:
        prompt, aliases = build_emulation_prompt(request)
        messages = [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        reply, served_model = await self._complete(model, messages)
        try:
            answers = parse_emulated(request, reply, aliases)
        except (ValueError, AttributeError, TypeError) as error:
            # One repair turn: show the model its reply and what was wrong.
            messages += [
                {"role": "assistant", "content": reply[:4000]},
                {"role": "user", "content": _REPAIR_PROMPT.format(error=error)},
            ]
            reply, served_model = await self._complete(model, messages)
            try:
                answers = parse_emulated(request, reply, aliases)
            except (ValueError, AttributeError, TypeError) as error2:
                raise ProviderError(f"{self.name}/{model} gave unusable JSON: {error2}") from error2
        return Decision(answers, served_model, self.name, emulated=True)

    async def decide(self, request: DecisionRequest, model: str | None = None) -> Decision:
        self.check_supported(request)
        candidates = [model] if model and model != "emulated" else list(self.fallback_models)
        last_error: ProviderError | None = None
        all_rate_limited = True
        for candidate in candidates:
            try:
                return await self.try_model(request, candidate)
            except ProviderError as error:
                all_rate_limited &= error.rate_limited
                last_error = error
            await asyncio.sleep(0.2)
        raise ProviderError(f"{self.name} failed: {last_error}", rate_limited=all_rate_limited) from last_error


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

def keyed_provider_classes() -> list[type[KeyedProvider]]:
    return [TypeSafeProvider, OpenRouterProvider, CloudflareProvider, AIMLProvider]


def configured_providers() -> list[Provider]:
    """Registry providers (registry/providers.json) plus the keyed native classes,
    which join when their env key is set."""
    from .registry import registry_providers

    providers: list[Provider] = list(registry_providers())
    for cls in keyed_provider_classes():
        instance = cls()
        if instance.enabled:
            providers.append(instance)
    return providers


# Callers' own keys outrank everything: they pay for them.
_CALLER_BOOST = 20


def caller_providers(headers: Mapping[str, str], notes: list[str] | None = None) -> list[Provider]:
    """Providers built from keys the caller sent with this request (never stored).

    X-TypeSafe-Key, X-OpenRouter-Key, X-AIML-Key,
    X-Cloudflare-Token + X-Cloudflare-Account-Id,
    or Authorization: Bearer sk-or-... (OpenRouter, so its SDK works unchanged).
    """
    lower = {k.lower(): v for k, v in headers.items()}
    bearer = None
    match = re.match(r"^Bearer\s+(\S+)$", lower.get("authorization", ""), re.IGNORECASE)
    if match:
        bearer = match.group(1)
    openrouter_key = lower.get("x-openrouter-key") or (bearer if bearer and bearer.startswith("sk-or-") else None)
    providers: list[Provider] = []
    if key := lower.get("x-typesafe-key"):
        providers.append(TypeSafeProvider(key))
    if openrouter_key:
        providers.append(OpenRouterProvider(openrouter_key))
    if (token := lower.get("x-cloudflare-token")) and (account := lower.get("x-cloudflare-account-id")):
        providers.append(CloudflareProvider(token, account))
    if key := lower.get("x-aiml-key"):
        providers.append(AIMLProvider(key))
    for provider in providers:
        provider.smartness += _CALLER_BOOST

    # Any other provider: key + base URL, or a key whose prefix names its issuer.
    from .custom import DIALECTS, CustomProvider, check_base_url, preset_for_key

    provider_key = lower.get("x-provider-key")
    base_url = lower.get("x-provider-base-url")
    dialect = lower.get("x-provider-dialect")
    if dialect and dialect not in DIALECTS:
        raise CallerHeaderError(f"X-Provider-Dialect must be one of: {', '.join(DIALECTS)}")
    if base_url:
        key = provider_key or (bearer if bearer and bearer != openrouter_key else None)
        providers.append(CustomProvider(check_base_url(base_url), key, dialect))
    else:
        key = provider_key or (bearer if bearer and not bearer.startswith("sk-or-") else None)
        preset = preset_for_key(key) if key else None
        if key and key.startswith("sk-or-") and not openrouter_key:
            provider = OpenRouterProvider(key)
            provider.smartness += _CALLER_BOOST
            providers.append(provider)
        elif key and preset:
            providers.append(CustomProvider(preset[1], key, dialect, label=preset[0]))
        elif provider_key:
            raise CallerHeaderError(
                "can't tell which provider issued X-Provider-Key (keys like sk-... are used by many). "
                "Send X-Provider-Base-URL too, e.g. https://api.deepseek.com/v1"
            )
        elif bearer and not bearer.startswith("sk-or-") and notes is not None:
            notes.append("ignored the Authorization key: unknown issuer. Send X-Provider-Base-URL to use it")
    return providers


def merge_providers(base: list[Provider], caller: list[Provider]) -> list[Provider]:
    """A caller's provider replaces the server's provider of the same name."""
    names = {p.name for p in caller}
    return sorted_providers([*caller, *(p for p in base if p.name not in names)])


def sorted_providers(providers: list[Provider]) -> list[Provider]:
    return sorted(providers, key=lambda p: p.smartness, reverse=True)


@dataclass(frozen=True)
class ProbeResult:
    name: str
    alive: bool
    latency_ms: float
    model: str
    error: str
    emulated: bool


async def probe_providers(providers: list[Provider]) -> list[ProbeResult]:
    async def one(provider: Provider) -> ProbeResult:
        alive, latency, model, error = await provider.probe()
        return ProbeResult(provider.name, alive, latency, model, error, provider.emulated)

    ordered = sorted_providers(providers)
    return list(await asyncio.gather(*(one(p) for p in ordered)))
