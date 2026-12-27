import json

import pytest
from fastapi.testclient import TestClient

from free_decision_router.app import create_app
from free_decision_router.custom import CustomProvider, check_base_url, rank_chat_models
from free_decision_router.models import DecisionRequest
from free_decision_router.providers import (
    CallerHeaderError,
    EmulatedProvider,
    ProviderError,
    _NO_JSON_MODE,
    caller_providers,
)
from free_decision_router.registry import (
    load_registry,
    registry_path,
    registry_providers,
    validate_entry,
    validate_registry,
)
from free_decision_router.router import DecisionRouter

QUESTIONS = {
    "refund": {"type": "noul", "instructions": "Is this a refund request?"},
    "team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": None, "tech": None}},
}
REQUEST = DecisionRequest(state="charged twice", questions=QUESTIONS)

GOOD_ENTRY = {
    "name": "example",
    "base_url": "https://api.example.com/v1",
    "dialect": "chat",
    "models": ["m1", "m2"],
    "smartness": 30,
    "auth": "none",
    "status": "active",
}

NATIVE_ANSWERS = {
    "refund": {"type": "noul", "noul": 0.9},
    "team": {"type": "choice", "choice": "billing", "confidence": 0.9, "probabilities": {"billing": 0.9, "tech": 0.1}},
}
CHAT_REPLY = {"choices": [{"message": {"content": json.dumps({"q1": {"p_yes": 0.9}, "q2": {"probabilities": {"billing": 1, "tech": 0}}})}}]}


def scripted(responses):
    """Replace _request_json with a script: {(method, url_suffix): response or exception}.
    Records every call."""
    calls = []

    async def fake(self, method, url, body=None, headers=None, timeout=None):
        calls.append((method, url, body, headers))
        for (m, suffix), result in responses.items():
            if m == method and url.endswith(suffix):
                outcome = result(body) if callable(result) else result
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome
        raise ProviderError(f"HTTP 404 {url}", status=404)

    return fake, calls


# --- registry file ----------------------------------------------------------------

def test_shipped_registry_is_valid():
    data = json.loads(registry_path().read_text())
    assert validate_registry(data) == []


def test_entry_validation_catches_mistakes():
    assert validate_entry(GOOD_ENTRY) == []
    assert validate_entry({**GOOD_ENTRY, "name": "custom"})  # reserved
    assert validate_entry({**GOOD_ENTRY, "base_url": "http://api.example.com"})
    assert validate_entry({**GOOD_ENTRY, "dialect": "soap"})
    assert validate_entry({**GOOD_ENTRY, "models": []})
    assert validate_entry({**GOOD_ENTRY, "headers": {"Authorization": "Bearer x"}})
    assert validate_entry({**GOOD_ENTRY, "auth": {"env": 1}})


def test_duplicate_names_rejected():
    assert any("duplicate" in e for e in validate_registry({"providers": [GOOD_ENTRY, GOOD_ENTRY]}))


def test_registry_skips_bad_disabled_and_keyless_entries():
    data = {"providers": [
        GOOD_ENTRY,
        {**GOOD_ENTRY, "name": "broken", "dialect": "soap"},
        {**GOOD_ENTRY, "name": "off", "status": "disabled"},
        {**GOOD_ENTRY, "name": "needs-key", "auth": {"env": "SOME_KEY"}},
        {**GOOD_ENTRY, "name": "has-key", "auth": {"env": "OTHER_KEY"}},
    ]}
    providers = registry_providers(data, env={"OTHER_KEY": "secret"})
    assert [p.name for p in providers] == ["example", "has-key"]
    assert providers[1].api_key == "secret"
    assert all(p.shared for p in providers)


def test_unreadable_registry_falls_back_to_empty(tmp_path):
    bad = tmp_path / "providers.json"
    bad.write_text("{not json")
    assert load_registry(bad) == {"version": 1, "providers": []}


def test_registry_entry_serves_by_kind():
    chat = registry_providers({"providers": [GOOD_ENTRY]}, env={})[0]
    native = registry_providers({"providers": [{**GOOD_ENTRY, "name": "n", "dialect": "jev", "models": ["typesafe/jev-1.14"]}]}, env={})[0]
    assert chat.emulated and chat.serves("emulated") and not chat.serves("jev")
    assert not native.emulated and native.serves("jev-1.14") and not native.serves("emulated")


# --- base URLs and model ranking ----------------------------------------------------

@pytest.mark.parametrize("url", [
    "http://api.example.com/v1", "https://192.168.1.4/v1", "https://127.0.0.1", "https://[::1]/v1",
    "https://printer.local/v1", "https://localhost/v1", "https://intranet/v1", "https://u:p@api.example.com",
])
def test_unsafe_base_urls_refused(url):
    with pytest.raises(CallerHeaderError):
        check_base_url(url)


def test_base_url_strips_endpoint_paths():
    assert check_base_url("https://api.example.com/v1/chat/completions") == "https://api.example.com/v1"
    assert check_base_url("https://api.example.com/v1/") == "https://api.example.com/v1"


def test_rank_prefers_free_without_key_and_skips_non_chat():
    ids = ["text-embedding-3", "big-model-405b", "small-8b:free", "whisper-1", "clef-flash"]
    assert rank_chat_models(ids, prefer_free=True)[0] == "small-8b:free"
    assert rank_chat_models(ids)[0] == "big-model-405b"
    assert "whisper-1" not in rank_chat_models(ids) and "clef-flash" not in rank_chat_models(ids)


# --- dialect detection --------------------------------------------------------------

async def test_detects_openai_decisions_after_jev_shape_refused(monkeypatch):
    def decisions(body):
        if "input" not in body:
            return ProviderError("HTTP 422 missing field `input`", status=422)
        return {"model": "clef-flash", "answers": [
            {"id": "refund", "probability": 0.9},
            {"id": "team", "probabilities": {"billing": 0.8, "tech": 0.2}},
        ]}
    fake, calls = scripted({("GET", "/models"): {"data": [{"id": "clef-flash"}, {"id": "llama-70b"}]},
                            ("POST", "/decisions"): decisions})
    monkeypatch.setattr(CustomProvider, "_request_json", fake)
    provider = CustomProvider("https://detect-a.example.com/v1")
    decision = await provider.decide(REQUEST)
    assert decision.via == {"base_url": "https://detect-a.example.com/v1", "dialect": "openai-decisions"}
    assert decision.answers["team"]["choice"] == "billing"
    calls.clear()
    await provider.decide(REQUEST)  # dialect cached: straight to the right shape
    assert [c[0] for c in calls] == ["POST"] and "input" in calls[0][2]


async def test_falls_back_to_chat_and_does_not_cache_it_after_429(monkeypatch):
    fake, calls = scripted({
        ("GET", "/models"): {"data": [{"id": "clef-x"}, {"id": "chat-70b"}]},
        ("POST", "/decisions"): ProviderError("429", rate_limited=True, status=429),
        ("POST", "/chat/completions"): CHAT_REPLY,
    })
    monkeypatch.setattr(CustomProvider, "_request_json", fake)
    monkeypatch.setattr(EmulatedProvider, "_request_json", fake)
    provider = CustomProvider("https://detect-b.example.com/v1")
    decision = await provider.decide(REQUEST)
    assert decision.emulated and decision.via["dialect"] == "chat"
    assert (await provider.discover()).dialect is None  # native may come back


async def test_bad_key_stops_but_keyless_401_tries_next_model(monkeypatch):
    def chat(body):
        return ProviderError("HTTP 401", status=401) if body["model"] == "paid-70b" else CHAT_REPLY
    fake, _ = scripted({("GET", "/models"): {"data": [{"id": "paid-70b"}, {"id": "other-8b"}]},
                        ("POST", "/chat/completions"): chat})
    monkeypatch.setattr(CustomProvider, "_request_json", fake)
    monkeypatch.setattr(EmulatedProvider, "_request_json", fake)
    keyless = CustomProvider("https://detect-c.example.com/v1")
    assert (await keyless.decide(REQUEST)).model == "other-8b"
    keyed = CustomProvider("https://detect-d.example.com/v1", api_key="sk-x")
    with pytest.raises(ProviderError, match="rejected the key"):
        await keyed.decide(REQUEST)


async def test_static_registry_entry_skips_model_listing(monkeypatch):
    fake, calls = scripted({("POST", "/chat/completions"): CHAT_REPLY})
    monkeypatch.setattr(CustomProvider, "_request_json", fake)
    monkeypatch.setattr(EmulatedProvider, "_request_json", fake)
    provider = registry_providers({"providers": [GOOD_ENTRY]}, env={})[0]
    decision = await provider.decide(REQUEST)
    assert decision.provider == "example" and not any(c[0] == "GET" for c in calls)


# --- emulation quality --------------------------------------------------------------

def _emulator():
    e = EmulatedProvider()
    e.name, e.endpoint, e.fallback_models = "t", "https://emu.example.com/v1/chat/completions", ["m"]
    return e


async def test_json_mode_dropped_when_refused(monkeypatch):
    _NO_JSON_MODE.clear()
    seen = []

    async def fake(self, url, body, headers=None):
        seen.append("response_format" in body)
        if "response_format" in body:
            raise ProviderError("HTTP 400 response_format unsupported", status=400)
        return CHAT_REPLY
    monkeypatch.setattr(EmulatedProvider, "_post_json", fake)
    await _emulator().try_model(REQUEST, "m")
    await _emulator().try_model(REQUEST, "m")
    assert seen == [True, False, False]  # remembered after the first refusal


async def test_repair_turn_fixes_bad_json(monkeypatch):
    replies = iter([{"choices": [{"message": {"content": "sure! refund yes, billing"}}]}, CHAT_REPLY])
    sent = []

    async def fake(self, url, body, headers=None):
        sent.append(body["messages"])
        return next(replies)
    monkeypatch.setattr(EmulatedProvider, "_post_json", fake)
    decision = await _emulator().try_model(REQUEST, "m")
    assert decision.answers["refund"]["noul"] == 0.9
    assert sent[1][-1]["role"] == "user" and "not usable" in sent[1][-1]["content"]


# --- caller headers ---------------------------------------------------------------

def test_ambiguous_provider_key_is_refused():
    with pytest.raises(CallerHeaderError, match="Base-URL"):
        caller_providers({"X-Provider-Key": "sk-abc"})


def test_unknown_bearer_is_noted_not_used():
    notes = []
    assert caller_providers({"Authorization": "Bearer not-used"}, notes) == []
    assert notes and "ignored" in notes[0]


def test_key_prefix_routes_to_its_issuer_only():
    [provider] = caller_providers({"X-Provider-Key": "gsk_abc"})
    assert isinstance(provider, CustomProvider)
    assert provider.base_url == "https://api.groq.com/openai/v1" and provider.api_key == "gsk_abc"


def test_base_url_header_builds_custom_provider():
    [provider] = caller_providers({"X-Provider-Base-URL": "https://api.deepseek.com/v1", "X-Provider-Key": "sk-abc"})
    assert provider.name == "custom" and provider.api_key == "sk-abc" and not provider.shared


def test_http_400_for_bad_caller_headers():
    client = TestClient(create_app(DecisionRouter([])))
    response = client.post("/v1/decisions", json={"questions": QUESTIONS}, headers={"X-Provider-Base-URL": "http://x.example.com"})
    assert response.status_code == 400 and "https" in response.json()["detail"]


@pytest.mark.parametrize("model_id,canonical,expected", [
    ("jev-1.13-free", "jev", True), ("typesafe/jev-1.14", "jev", True), ("~typesafe/jev-latest", "jev", True),
    ("jev-1.13-free", "jev-1.13", True), ("jev-1.13-free", "jev-1.14", False),
    ("cloudflare/clef-flash", "clef-flash", True), ("cloudflare/clef-flash", "clef", False),
    ("clef", "clef", True), ("clef-2", "clef-2", True), ("clef-2", "clef", False),
])
def test_model_family_matching(model_id, canonical, expected):
    from free_decision_router.custom import model_matches
    assert model_matches(model_id, canonical) is expected
