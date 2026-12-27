"""Merge rules of scripts/discover.py: what discovery may change in the registry."""
import copy
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("discover", Path(__file__).resolve().parent.parent / "scripts" / "discover.py")
discover = importlib.util.module_from_spec(spec)
sys.modules["discover"] = discover  # dataclasses look their module up here
spec.loader.exec_module(discover)

EntryResult, ScanResult, merge = discover.EntryResult, discover.ScanResult, discover.merge

CHAT = {"name": "kilo", "base_url": "https://api.kilo.ai/api/gateway/v1", "dialect": "chat",
        "models": ["a", "b", "c"], "smartness": 40, "auth": "none", "status": "active", "source": "seed"}


def registry(*entries):
    return {"providers": [copy.deepcopy(e) for e in entries]}


def test_rate_limits_never_drop_models_or_disable():
    reg, state = registry(CHAT), {}
    for _ in range(10):
        merge(reg, state, [EntryResult("kilo", busy=True, errors=["429"])], [])
    entry = reg["providers"][0]
    assert entry["models"] == ["a", "b", "c"] and entry["status"] == "busy"


def test_entry_disabled_after_repeated_hard_failures_and_revived():
    reg, state = registry(CHAT), {}
    for _ in range(discover.DISABLE_AFTER):
        merge(reg, state, [EntryResult("kilo", hard_failed=["a"], errors=["404"])], [])
    assert reg["providers"][0]["status"] == "disabled"
    merge(reg, state, [EntryResult("kilo", ok_models=["b"])], [])
    assert reg["providers"][0]["status"] == "active" and "kilo" not in state["fail_streak"]


def test_chat_model_dropped_only_after_repeated_hard_failures():
    reg, state = registry(CHAT), {}
    for run in range(discover.DROP_MODEL_AFTER):
        merge(reg, state, [EntryResult("kilo", ok_models=["b"], hard_failed=["a"])], [])
        if run < discover.DROP_MODEL_AFTER - 1:
            assert "a" in reg["providers"][0]["models"]
    assert reg["providers"][0]["models"] == ["b", "c"]  # verified first, untested kept


def test_pinned_models_untouched():
    reg, state = registry({**CHAT, "pin_models": True}), {}
    merge(reg, state, [EntryResult("kilo", ok_models=["c"], hard_failed=["a", "b"])] * 1, [])
    assert reg["providers"][0]["models"] == ["a", "b", "c"]


def test_skipped_entry_unchanged():
    reg, state = registry({**CHAT, "auth": {"env": "X"}}), {}
    merge(reg, state, [EntryResult("kilo", skipped="no X secret")], [])
    assert reg["providers"][0] == {**CHAT, "auth": {"env": "X"}}


def test_new_native_find_added_with_env_auth_and_valid():
    reg, state = registry(CHAT), {}
    scan = ScanResult("nvidia", "https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", used_key=True,
                      native_ok=[("jev", "nvidia/nemotron-3.5-decision-8b")])
    changes = merge(reg, state, [], [scan])
    new = reg["providers"][-1]
    assert new["name"] == "nvidia-decisions" and new["auth"] == {"env": "NVIDIA_API_KEY"}
    assert new["dialect"] == "jev" and new["source"] == "discovered" and changes
    from free_decision_router.registry import validate_registry
    assert validate_registry(reg) == []


def test_chat_find_on_known_host_extends_existing_entry():
    reg, state = registry(CHAT), {}
    scan = ScanResult("kilo", CHAT["base_url"], None, used_key=False, chat_ok=["d", "a"])
    merge(reg, state, [], [scan])
    assert len(reg["providers"]) == 1 and reg["providers"][0]["models"] == ["a", "b", "c", "d"]


def test_sanity_gate():
    good = {"refund": {"noul": 0.9}, "team": {"choice": "billing"}, "mood": {"score": 1.6}}
    assert discover.sanity_failure(good) is None
    assert discover.sanity_failure({**good, "team": {"choice": "tech"}})
    assert discover.sanity_failure({**good, "refund": {"noul": 0.2}})
    assert discover.sanity_failure({"refund": {}})


def test_catalog_adds_unknown_providers_and_notes_moved_urls():
    candidates = [{"name": "deepseek", "base_url": "https://api.deepseek.com/v1", "auth_env": "DEEPSEEK_API_KEY"}]
    catalog = [
        {"name": "deepseek", "base_url": "https://api.deepseek.com", "auth_env": "DEEPSEEK_API_KEY"},
        {"name": "newlab", "base_url": "https://api.newlab.ai/v1", "auth_env": "NEWLAB_API_KEY"},
        {"name": "dup-url", "base_url": "https://api.deepseek.com/v1", "auth_env": None},
    ]
    changes = discover.expand_candidates(candidates, catalog)
    assert [c["name"] for c in candidates] == ["deepseek", "newlab"]
    assert candidates[0]["alt_base_url"] == "https://api.deepseek.com"
    assert candidates[1] == {"name": "newlab", "base_url": "https://api.newlab.ai/v1", "source": "models.dev",
                             "auth_env": "NEWLAB_API_KEY"}
    assert len(changes) == 1


def test_moved_provider_rewrites_candidate_and_registry():
    candidates = [{"name": "kilo", "base_url": CHAT["base_url"], "alt_base_url": "https://new.kilo.ai/v1"}]
    reg = registry(CHAT)
    scan = ScanResult("kilo", "https://new.kilo.ai/v1", None, used_key=False, moved_from=CHAT["base_url"])
    changes = discover.apply_moves(candidates, reg, [scan])
    assert candidates[0]["base_url"] == "https://new.kilo.ai/v1" and "alt_base_url" not in candidates[0]
    assert reg["providers"][0]["base_url"] == "https://new.kilo.ai/v1" and len(changes) == 2


async def test_scan_falls_back_to_catalog_url(monkeypatch):
    from free_decision_router.custom import CustomProvider
    from free_decision_router.providers import ProviderError

    async def list_models(self):
        if "old" in self.base_url:
            raise ProviderError("HTTP 410 gone", status=410)
        return []
    monkeypatch.setattr(CustomProvider, "list_models", list_models)
    result = await discover.scan_candidate(
        {"name": "x", "base_url": "https://old.example.com/v1", "alt_base_url": "https://new.example.com/v1"}, {})
    assert result.moved_from == "https://old.example.com/v1" and result.base_url == "https://new.example.com/v1"
