import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from free_decision_router.app import create_app
from free_decision_router.models import DecisionRequest
from free_decision_router.providers import (
    Decision,
    OVHClefProvider,
    Provider,
    ProviderError,
    build_emulation_prompt,
    configured_providers,
    parse_emulated,
    sorted_providers,
)
from free_decision_router.router import DecisionRouter, NoProviderAvailable

QUESTIONS = {
    "urgent": {"type": "noul", "instructions": "Is this urgent?"},
    "team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "payments", "tech": None}},
    "anger": {"type": "score", "instructions": "How angry?", "criteria": ["calm", "annoyed", "furious"]},
}


def make_request(**kwargs) -> DecisionRequest:
    return DecisionRequest(state="my card was charged twice", questions=QUESTIONS, **kwargs)


class Fake(Provider):
    def __init__(self, name, smartness, models=(), fail=None, emulated=False):
        self.name, self.smartness, self.emulated = name, smartness, emulated
        self.default_model = (list(models) or ["m"])[0]
        self.models = {m: m for m in models}
        self.fail = fail
        self.calls = 0

    async def decide(self, request, model=None):
        self.calls += 1
        if self.fail:
            raise self.fail
        answers = {qid: {"type": q.type} for qid, q in request.questions.items()}
        return Decision(answers, model or self.default_model, self.name, self.emulated)


# --- request validation ----------------------------------------------------

def test_choice_requires_criteria_object():
    with pytest.raises(ValidationError):
        DecisionRequest(questions={"x": {"type": "choice", "instructions": "?"}})


def test_score_requires_2_to_10_levels():
    with pytest.raises(ValidationError):
        DecisionRequest(questions={"x": {"type": "score", "instructions": "?", "criteria": ["only one"]}})


def test_box_rejects_criteria():
    with pytest.raises(ValidationError):
        DecisionRequest(questions={"x": {"type": "box", "instructions": "?", "criteria": {"a": 1}}})


# --- routing -----------------------------------------------------------------

async def test_auto_tries_smartest_first_and_falls_back():
    smart = Fake("smart", 90, fail=ProviderError("down"))
    weak = Fake("weak", 10)
    routed = await DecisionRouter([weak, smart]).decide(make_request())
    assert routed.decision.provider == "weak"
    assert smart.calls == 1 and routed.fallback is False


async def test_family_name_routes_to_serving_providers():
    clef = Fake("clefhost", 50, models=["clef-flash"])
    other = Fake("other", 99)
    routed = await DecisionRouter([clef, other]).decide(make_request(model="clef-flash"))
    assert routed.decision.provider == "clefhost"
    assert other.calls == 0


async def test_provider_prefix_pins_backend_and_model():
    p = Fake("kilo", 10)
    routed = await DecisionRouter([p, Fake("x", 99)]).decide(make_request(model="kilo:minimax/minimax-m3:free"))
    assert routed.decision.model == "minimax/minimax-m3:free"


async def test_unserved_model_falls_back_unless_strict():
    free = Fake("free", 10)
    router = DecisionRouter([free])
    routed = await router.decide(make_request(model="jev"))
    assert routed.fallback is True and routed.decision.provider == "free"
    with pytest.raises(NoProviderAvailable):
        await router.decide(make_request(model="jev", strict=True))


async def test_rate_limited_provider_cools_down():
    limited = Fake("limited", 90, fail=ProviderError("429", rate_limited=True))
    ok = Fake("ok", 10)
    router = DecisionRouter([limited, ok])
    await router.decide(make_request())
    await router.decide(make_request())
    assert limited.calls == 1  # skipped on the second call
    assert ok.calls == 2


def test_sorted_by_smartness():
    assert [p.name for p in sorted_providers([Fake("a", 1), Fake("b", 3), Fake("c", 2)])] == ["b", "c", "a"]


def test_anonymous_providers_always_configured():
    names = {p.name for p in configured_providers()}
    assert names >= {"ovh", "kilo", "zen", "ovh-chat", "llm7"}


# --- OVH clef-flash translation -----------------------------------------------

def test_ovh_translates_jev_questions():
    body = OVHClefProvider()._translate(make_request(), "clef-flash")
    assert body["input"] == "my card was charged twice"
    by_id = {q["id"]: q for q in body["questions"]}
    assert by_id["urgent"]["type"] == "predicate"
    assert by_id["team"]["choices"] == [{"value": "billing", "description": "payments"}, {"value": "tech"}]
    assert by_id["anger"]["levels"] == [{"label": "calm"}, {"label": "annoyed"}, {"label": "furious"}]


def test_ovh_parses_list_answers_into_jev_shape():
    payload = {"model": "clef-flash", "answers": [
        {"id": "urgent", "probability": 0.91},
        {"id": "team", "probabilities": [{"value": "billing", "probability": 0.8}, {"value": "tech", "probability": 0.2}]},
        {"id": "anger", "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6}},
    ]}
    answers = OVHClefProvider()._answers(make_request(), payload)
    assert answers["urgent"] == {"type": "noul", "noul": 0.91}
    assert answers["team"]["choice"] == "billing" and answers["team"]["confidence"] == 0.8
    assert answers["anger"]["score"] == pytest.approx(1.5)
    assert answers["anger"]["legend"] == {"0": "calm", "1": "annoyed", "2": "furious"}


def test_ovh_rejects_images():
    with pytest.raises(ProviderError):
        OVHClefProvider().check_supported(make_request(images=["data:image/png;base64,AA=="]))


# --- emulation ------------------------------------------------------------------

def test_emulation_prompt_hides_question_ids():
    prompt, aliases = build_emulation_prompt(make_request())
    assert aliases == {"q1": "urgent", "q2": "team", "q3": "anger"}
    assert "urgent" not in prompt.replace("Is this urgent?", "")


def test_parse_emulated_normalises_probabilities():
    request = make_request()
    _, aliases = build_emulation_prompt(request)
    reply = "```json\n" + json.dumps({
        "q1": {"p_yes": 0.7},
        "q2": {"probabilities": {"billing": 3, "tech": 1}},
        "q3": {"probabilities": {"0": 0, "1": 0, "2": 1}},
    }) + "\n```"
    answers = parse_emulated(request, reply, aliases)
    assert answers["urgent"]["noul"] == 0.7
    assert answers["team"]["probabilities"] == {"billing": 0.75, "tech": 0.25}
    assert answers["anger"]["score"] == 2


def test_parse_emulated_rejects_missing_answer():
    request = make_request()
    _, aliases = build_emulation_prompt(request)
    with pytest.raises(ValueError):
        parse_emulated(request, '{"q1": {"p_yes": 1}}', aliases)


# --- HTTP ----------------------------------------------------------------------

def test_http_decision_endpoint_and_alias():
    client = TestClient(create_app(DecisionRouter([Fake("free", 10, emulated=True)])))
    body = {"state": "hi", "questions": QUESTIONS}
    for path in ("/v1/decisions", "/v1/systemone"):
        response = client.post(path, json=body)
        assert response.status_code == 200
        data = response.json()
        assert set(data["answers"]) == set(QUESTIONS)
        assert data["free_decision_router"]["provider"] == "free"
        assert data["free_decision_router"]["emulated"] is True


def test_http_503_when_everything_fails():
    client = TestClient(create_app(DecisionRouter([Fake("x", 1, fail=ProviderError("down"))])))
    response = client.post("/v1/decisions", json={"questions": QUESTIONS})
    assert response.status_code == 503
    assert "down" in response.json()["detail"]


async def test_bare_provider_name_pins_backend():
    routed = await DecisionRouter([Fake("llm7", 10), Fake("x", 99)]).decide(make_request(model="llm7"))
    assert routed.decision.provider == "llm7"


# --- caller-supplied keys --------------------------------------------------------

def test_caller_headers_build_keyed_providers():
    from free_decision_router.providers import caller_providers
    providers = caller_providers({
        "Authorization": "Bearer sk-or-v1-abc",
        "X-TypeSafe-Key": "ts",
        "X-Cloudflare-Token": "cf",  # ignored without an account id
    })
    by_name = {p.name: p for p in providers}
    assert set(by_name) == {"openrouter", "typesafe"}
    assert by_name["openrouter"].api_key == "sk-or-v1-abc"
    assert all(not p.shared for p in providers)
    assert by_name["typesafe"].smartness > 100


def test_non_openrouter_bearer_is_ignored():
    from free_decision_router.providers import caller_providers
    assert caller_providers({"Authorization": "Bearer something-else"}) == []


async def test_caller_provider_outranks_and_replaces_server_one():
    server = Fake("openrouter", 95, models=["jev"])
    caller = Fake("openrouter", 115, models=["jev"])
    caller.shared = False
    routed = await DecisionRouter([server, Fake("free", 10)]).decide(make_request(model="jev"), [caller])
    assert caller.calls == 1 and server.calls == 0


async def test_rejected_caller_key_falls_back_and_reports_error():
    bad = Fake("typesafe", 120, models=["jev"], fail=ProviderError("typesafe HTTP 401"))
    bad.shared = False
    routed = await DecisionRouter([Fake("free", 10)]).decide(make_request(model="jev"), [bad])
    assert routed.fallback and routed.decision.provider == "free"
    assert routed.errors == ["typesafe HTTP 401"]


async def test_caller_429_does_not_cool_down_provider_for_others():
    limited = Fake("openrouter", 115, fail=ProviderError("429", rate_limited=True))
    limited.shared = False
    router = DecisionRouter([Fake("free", 10)])
    await router.decide(make_request(), [limited])
    await router.decide(make_request(), [limited])
    assert limited.calls == 2


def test_http_passes_caller_keys_and_reports_errors():
    from free_decision_router.providers import OpenRouterProvider

    async def reject(self, request, model=None):
        raise ProviderError("openrouter HTTP 401")

    original = OpenRouterProvider.decide
    OpenRouterProvider.decide = reject
    try:
        client = TestClient(create_app(DecisionRouter([Fake("free", 10)])))
        response = client.post("/v1/decisions", json={"model": "jev", "questions": QUESTIONS},
                               headers={"X-OpenRouter-Key": "sk-or-bad"})
    finally:
        OpenRouterProvider.decide = original
    meta = response.json()["free_decision_router"]
    assert meta["fallback"] is True and meta["errors"] == ["openrouter HTTP 401"]
