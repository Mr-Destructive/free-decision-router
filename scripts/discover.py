#!/usr/bin/env python3
"""Find, verify and retire decision providers; keep registry/providers.json current.

Sources
  1. every entry already in registry/providers.json (re-verified)
  2. registry/candidates.json: gateways, labs and platforms. Lists /models
     (anonymous, or with the key named by auth_env, sent only to that host),
     probes decision models in each dialect and the best free chat models
  3. Hugging Face Hub search: open-weight decision models (report only)

Quality gate
  An endpoint is added or kept active only if it answers a sanity decision
  with obvious answers correctly (refund? yes; team: billing; mood: upset-ish).

Merge rules
  pass -> active; 429 -> busy (not a failure); other failures raise a fail
  streak and disable the entry after DISABLE_AFTER runs; a later pass revives it.
  Entries are never deleted. Chat entries refresh their model list from what
  verified (unless "pin_models": true). New finds are added as
  <candidate>-decisions (native) or <candidate>-chat (emulated).

Files
  registry/providers.json         rewritten only when its content changes
  reports/discovery-state.json    fail streaks (changes only on transitions)
  reports/discovery.md            human report (also printed for CI summaries)

Usage
  python scripts/discover.py [--dry-run] [--only kilo,ovh] [--no-scan]
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from free_decision_router.custom import (
    DECISION_MODEL,
    NATIVE_DIALECTS,
    CustomProvider,
    chat_model_score,
    rank_chat_models,
)
from free_decision_router.models import DecisionRequest
from free_decision_router.providers import ProviderError
from free_decision_router.registry import validate_registry

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "registry" / "providers.json"
CANDIDATES = ROOT / "registry" / "candidates.json"
STATE = ROOT / "reports" / "discovery-state.json"
REPORT = ROOT / "reports" / "discovery.md"

DISABLE_AFTER = 5         # consecutive failing runs before an entry is disabled
DROP_MODEL_AFTER = 3      # consecutive hard failures before a chat model is dropped (429s never count)
MAX_DECISION_MODELS = 5   # decision models probed per endpoint
MAX_CHAT_PROBES = 6       # chat models probed per endpoint
KEEP_CHAT = 4             # working chat models kept per endpoint
CONCURRENCY = 10
SCAN_TIMEOUT = 150        # seconds per candidate, so one slow host can't stall the run
CATALOG_URL = "https://models.dev/api.json"   # community catalog of ~300 providers with base URLs
HF_SEARCHES = ["clef", "jev", "decision-model", "decision model"]

SANITY = DecisionRequest(
    state="Order #4411. Customer: 'You charged my card twice for the same order. Refund the duplicate charge now, this is unacceptable.'",
    questions={
        "refund": {"type": "noul", "instructions": "Is the customer asking for money back?"},
        "team": {"type": "choice", "instructions": "Which team should handle this?",
                 "criteria": {"billing": "payments, charges and refunds", "shipping": "deliveries and tracking",
                              "tech": "bugs, logins and outages"}},
        "mood": {"type": "score", "instructions": "How upset is the customer?",
                 "criteria": ["calm", "mildly annoyed", "very upset"]},
    },
)


def sanity_failure(answers: dict[str, dict[str, Any]]) -> str | None:
    """None when the answers are well formed and obviously right."""
    try:
        if not answers["refund"]["noul"] > 0.6:
            return f"refund={answers['refund']['noul']} (expected > 0.6)"
        if answers["team"]["choice"] != "billing":
            return f"team={answers['team']['choice']} (expected billing)"
        if not answers["mood"]["score"] >= 1:
            return f"mood={answers['mood']['score']} (expected >= 1)"
    except (KeyError, TypeError) as error:
        return f"malformed answers: {error!r}"
    return None


@dataclass
class Probe:
    ok: bool
    busy: bool = False
    status: int = 0
    error: str = ""

    @property
    def needs_key(self) -> bool:
        return self.status in (401, 402, 403)

    @property
    def ruled_out(self) -> bool:
        return self.status in (400, 404, 405, 415, 422, 501)


async def probe(provider: CustomProvider, dialect: str, model: str) -> Probe:
    try:
        if dialect == "chat":
            decision = await provider._chat(SANITY, model)
        else:
            decision = await provider._native(SANITY, dialect, model)
    except ProviderError as error:
        return Probe(False, error.rate_limited, error.status, str(error)[:200])
    except Exception as error:  # noqa: BLE001 - a probe reports every failure
        return Probe(False, error=f"{type(error).__name__}: {error}"[:200])
    reason = sanity_failure(decision.answers)
    return Probe(reason is None, error=reason or "")


# ---------------------------------------------------------------------------
# verifying registry entries
# ---------------------------------------------------------------------------

@dataclass
class EntryResult:
    name: str
    skipped: str = ""                       # e.g. "no GROQ_API_KEY"
    ok_models: list[str] = field(default_factory=list)
    hard_failed: list[str] = field(default_factory=list)   # failed for a reason other than a 429
    busy: bool = False
    errors: list[str] = field(default_factory=list)


def _entry_key(entry: dict[str, Any], env: dict[str, str]) -> tuple[str | None, str]:
    auth = entry.get("auth", "none")
    if auth == "none":
        return None, ""
    if "bearer" in auth:
        return auth["bearer"], ""
    value = env.get(auth["env"])
    return (value, "") if value else (None, f"no {auth['env']} secret")


async def verify_entry(entry: dict[str, Any], env: dict[str, str]) -> EntryResult:
    result = EntryResult(entry["name"])
    key, missing = _entry_key(entry, env)
    if missing:
        result.skipped = missing
        return result
    provider = CustomProvider(entry["base_url"], key, entry["dialect"], name=entry["name"],
                              models=entry["models"], headers=entry.get("headers"))
    limit = MAX_CHAT_PROBES if entry["dialect"] == "chat" else MAX_DECISION_MODELS
    for model in entry["models"][:limit]:
        outcome = await probe(provider, entry["dialect"], model)
        if outcome.ok:
            result.ok_models.append(model)
        else:
            result.busy |= outcome.busy
            if not outcome.busy:
                result.hard_failed.append(model)
            result.errors.append(f"{model}: {outcome.error}")
    return result


# ---------------------------------------------------------------------------
# scanning candidates
# ---------------------------------------------------------------------------

@dataclass
class ScanResult:
    name: str
    base_url: str
    auth_env: str | None
    used_key: bool
    bearer: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    model_count: int = 0
    decision_ids: list[str] = field(default_factory=list)
    native_ok: list[tuple[str, str]] = field(default_factory=list)   # (dialect, model)
    native_busy: bool = False
    chat_ok: list[str] = field(default_factory=list)
    needs_key: bool = False
    moved_from: str | None = None   # old base_url, when the catalog's new URL answered instead
    note: str = ""


async def scan_candidate(candidate: dict[str, Any], env: dict[str, str]) -> ScanResult:
    auth_env = candidate.get("auth_env")
    key = (env.get(auth_env) if auth_env else None) or candidate.get("bearer")
    result = ScanResult(candidate["name"], candidate["base_url"].rstrip("/"), auth_env,
                        used_key=bool(auth_env and env.get(auth_env)), bearer=candidate.get("bearer"),
                        headers=candidate.get("headers", {}))
    provider = CustomProvider(result.base_url, key, None, headers=result.headers)
    try:
        ids = await provider.list_models()
    except ProviderError as error:
        alt = (candidate.get("alt_base_url") or "").rstrip("/")
        moved = None
        if alt and alt != result.base_url and error.status not in (401, 402, 403, 429):
            # The old URL is gone or broken; the catalog lists a new one. Try it.
            try:
                alt_provider = CustomProvider(alt, key, None, headers=result.headers)
                ids = await alt_provider.list_models()
                moved, provider = alt, alt_provider
            except ProviderError:
                pass
        if moved is None:
            result.needs_key = error.status in (401, 402, 403)
            result.note = "needs a key" if result.needs_key else f"/models failed: {str(error)[:120]}"
            return result
        result.moved_from, result.base_url = result.base_url, moved
    result.model_count = len(ids)
    result.decision_ids = [m for m in ids if DECISION_MODEL.search(m)]
    if not key:  # anonymous: "-free"/":free" variants are the ones that can answer
        result.decision_ids.sort(key=lambda m: not re.search(r"[:-]free$", m, re.IGNORECASE))

    # Native decision models, in each dialect until one works.
    dialects = [candidate["dialect"]] if candidate.get("dialect") else list(NATIVE_DIALECTS)
    for model in result.decision_ids[:MAX_DECISION_MODELS]:
        for dialect in dialects:
            outcome = await probe(provider, dialect, model)
            if outcome.ok:
                result.native_ok.append((dialect, model))
                dialects = [dialect]  # the endpoint's dialect is now known
                break
            if outcome.busy:
                result.native_busy = True
                break
            if outcome.needs_key:
                result.needs_key = True
                break
            if not outcome.ruled_out:
                break

    # Free (or keyed) chat models for emulation.
    refusals = 0
    for model in rank_chat_models(ids, prefer_free=not key)[:MAX_CHAT_PROBES]:
        outcome = await probe(provider, "chat", model)
        if outcome.ok:
            result.chat_ok.append(model)
            if len(result.chat_ok) >= KEEP_CHAT:
                break
        elif outcome.needs_key:
            refusals += 1
            if refusals >= 2 and not result.chat_ok:
                result.needs_key = True
                break
    if not result.note:
        result.note = f"{len(result.native_ok)} native, {len(result.chat_ok)} chat verified of {len(ids)} models"
    return result


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", value.lower()).strip("-")[:40] or "provider"


async def catalog_providers() -> list[dict[str, Any]]:
    """Providers from models.dev: id, https base URL and the env var for its key."""
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(CATALOG_URL)
        data = response.json() if response.status_code == 200 else {}
    except (httpx.HTTPError, ValueError):
        return []
    found = []
    for provider_id, info in (data.items() if isinstance(data, dict) else []):
        api = info.get("api") if isinstance(info, dict) else None
        if not isinstance(api, str) or not api.startswith("https://"):
            continue
        env_names = [e for e in info.get("env") or [] if isinstance(e, str) and re.fullmatch(r"[A-Z][A-Z0-9_]*", e)]
        found.append({"name": _slug(str(provider_id)), "base_url": api.rstrip("/"),
                      "auth_env": env_names[0] if env_names else None})
    return found


def expand_candidates(candidates: list[dict[str, Any]], catalog: list[dict[str, Any]]) -> list[str]:
    """Add catalog providers we don't know yet; note new URLs for ones we do.

    New providers are saved (source "models.dev") so they survive the catalog
    going away. A known provider whose catalog URL differs gets alt_base_url,
    tried only if its current URL stops answering.
    """
    changes: list[str] = []
    by_name = {c["name"]: c for c in candidates}
    known_urls = {c["base_url"].rstrip("/") for c in candidates}
    for item in catalog:
        existing = by_name.get(item["name"])
        if existing:
            if existing["base_url"].rstrip("/") != item["base_url"]:
                existing["alt_base_url"] = item["base_url"]
            continue
        if item["base_url"] in known_urls:
            continue
        entry = {"name": item["name"], "base_url": item["base_url"], "source": "models.dev"}
        if item["auth_env"]:
            entry["auth_env"] = item["auth_env"]
        candidates.append(entry)
        by_name[entry["name"]] = entry
        known_urls.add(entry["base_url"])
        changes.append(f"new candidate {entry['name']} ({entry['base_url']}) from models.dev")
    return changes


def apply_moves(candidates: list[dict[str, Any]], registry: dict[str, Any], scans: list[ScanResult]) -> list[str]:
    """A candidate answered at its catalog URL: move it, and registry entries on the old URL."""
    changes: list[str] = []
    for scan in scans:
        if not scan.moved_from:
            continue
        for candidate in candidates:
            if candidate["name"] == scan.name:
                candidate["base_url"] = scan.base_url
                candidate.pop("alt_base_url", None)
        for entry in registry["providers"]:
            if entry["base_url"].rstrip("/") == scan.moved_from:
                entry["base_url"] = scan.base_url
                changes.append(f"{entry['name']}: moved {scan.moved_from} -> {scan.base_url}")
        changes.append(f"candidate {scan.name}: moved {scan.moved_from} -> {scan.base_url}")
    return changes


async def hugging_face_finds() -> list[str]:
    found: list[str] = []
    async with httpx.AsyncClient(timeout=20) as client:
        for term in HF_SEARCHES:
            try:
                response = await client.get("https://huggingface.co/api/models",
                                            params={"search": term, "limit": 20, "sort": "downloads"})
                items = response.json() if response.status_code == 200 else []
            except (httpx.HTTPError, ValueError):
                continue
            for item in items:
                model_id = item.get("id") if isinstance(item, dict) else None
                if model_id and DECISION_MODEL.search(model_id) and model_id not in found:
                    found.append(model_id)
    return found


# ---------------------------------------------------------------------------
# merging
# ---------------------------------------------------------------------------

ENTRY_ORDER = ["name", "base_url", "dialect", "models", "smartness", "auth", "headers", "status", "source",
               "pin_models", "note"]


def _ordered(entry: dict[str, Any]) -> dict[str, Any]:
    keys = [k for k in ENTRY_ORDER if k in entry] + sorted(k for k in entry if k not in ENTRY_ORDER)
    return {k: entry[k] for k in keys}


def _unique_name(base: str, taken: set[str]) -> str:
    name, n = base, 2
    while name in taken:
        name, n = f"{base}-{n}", n + 1
    return name


def _auth_for(scan: ScanResult) -> Any:
    if scan.used_key and scan.auth_env:
        return {"env": scan.auth_env}
    if scan.bearer:
        return {"bearer": scan.bearer}
    return "none"


def chat_smartness(model: str) -> int:
    score = chat_model_score(model)
    return 45 if score >= 500 else 20 + min(20, int(score / 10))


def merge(registry: dict[str, Any], state: dict[str, Any], entries: list[EntryResult],
          scans: list[ScanResult]) -> list[str]:
    """Apply results to registry and state in place; return human-readable changes."""
    changes: list[str] = []
    providers: list[dict[str, Any]] = registry["providers"]
    by_name = {e["name"]: e for e in providers}
    streaks: dict[str, int] = state.setdefault("fail_streak", {})
    model_streaks: dict[str, dict[str, int]] = state.setdefault("model_fail_streak", {})

    for result in entries:
        entry = by_name.get(result.name)
        if entry is None or result.skipped:
            continue
        old_status = entry.get("status", "active")
        if result.ok_models:
            streaks.pop(result.name, None)
            new_status = "active"
            if entry["dialect"] == "chat" and not entry.get("pin_models"):
                # Verified models first; others stay until they fail hard DROP_MODEL_AFTER runs in a row.
                counts = model_streaks.setdefault(result.name, {})
                for model in result.ok_models:
                    counts.pop(model, None)
                for model in result.hard_failed:
                    counts[model] = counts.get(model, 0) + 1
                dropped = [m for m in entry["models"] if counts.get(m, 0) >= DROP_MODEL_AFTER]
                models = result.ok_models + [m for m in entry["models"] if m not in result.ok_models and m not in dropped]
                for model in dropped:
                    counts.pop(model, None)
                if not counts:
                    model_streaks.pop(result.name, None)
                if models != entry["models"]:
                    changes.append(f"{entry['name']}: models {entry['models']} -> {models}" + (f" (dropped {dropped})" if dropped else ""))
                    entry["models"] = models
        elif result.busy:
            new_status = "busy" if old_status != "disabled" else "disabled"
        else:
            streaks[result.name] = streaks.get(result.name, 0) + 1
            new_status = "disabled" if streaks[result.name] >= DISABLE_AFTER else old_status
        if new_status != old_status:
            changes.append(f"{entry['name']}: {old_status} -> {new_status}")
            entry["status"] = new_status

    taken = set(by_name)
    for scan in scans:
        same_host = [e for e in providers if e["base_url"].rstrip("/") == scan.base_url]
        if scan.native_ok:
            dialect = scan.native_ok[0][0]
            models = [m for d, m in scan.native_ok if d == dialect]
            native = next((e for e in same_host if e["dialect"] != "chat"), None)
            if native is None:
                name = _unique_name(f"{scan.name}-decisions", taken)
                taken.add(name)
                providers.append({"name": name, "base_url": scan.base_url, "dialect": dialect, "models": models,
                                  "smartness": 75, "auth": _auth_for(scan), "headers": scan.headers or None,
                                  "status": "active", "source": "discovered"})
                changes.append(f"NEW native {name}: {dialect} {models}")
            elif not native.get("pin_models"):
                added = [m for m in models if m not in native["models"]]
                if added:
                    native["models"] += added
                    changes.append(f"{native['name']}: added decision models {added}")
        if scan.chat_ok:
            chat = next((e for e in same_host if e["dialect"] == "chat"), None)
            if chat is None:
                name = _unique_name(f"{scan.name}-chat", taken)
                taken.add(name)
                providers.append({"name": name, "base_url": scan.base_url, "dialect": "chat", "models": scan.chat_ok,
                                  "smartness": chat_smartness(scan.chat_ok[0]), "auth": _auth_for(scan),
                                  "headers": scan.headers or None, "status": "active", "source": "discovered"})
                changes.append(f"NEW emulated {name}: {scan.chat_ok}")
            elif not chat.get("pin_models"):
                added = [m for m in scan.chat_ok if m not in chat["models"]][: max(0, 8 - len(chat["models"]))]
                if added:
                    chat["models"] += added
                    changes.append(f"{chat['name']}: added chat models {added}")
                if chat.get("status") == "disabled":
                    chat["status"] = "active"
                    streaks.pop(chat["name"], None)
                    changes.append(f"{chat['name']}: disabled -> active (found working models)")

    for i, entry in enumerate(providers):
        providers[i] = _ordered({k: v for k, v in entry.items() if v is not None})
    return changes


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def report(registry: dict[str, Any], entries: list[EntryResult], scans: list[ScanResult],
           changes: list[str], hf: list[str], seconds: float) -> str:
    lines = ["# Decision provider discovery", "",
             f"_Run: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} · {seconds:.0f}s_", ""]
    usable = [e for e in registry["providers"] if e.get("status", "active") in ("active", "busy")]
    native = [e for e in usable if e["dialect"] != "chat"]
    lines += [f"**{len(usable)} usable entries** ({len(native)} native decision, {len(usable) - len(native)} emulated), "
              f"{len(registry['providers'])} total.", ""]
    lines += ["## Changes", ""] + ([f"- {c}" for c in changes] or ["- none"]) + [""]

    lines += ["## Registry health", "", "| Entry | Dialect | Status | Verified models | Last error |", "|---|---|---|---|---|"]
    by_name = {e["name"]: e for e in registry["providers"]}
    for result in entries:
        entry = by_name.get(result.name, {})
        verified = result.skipped or (", ".join(result.ok_models) or "—")
        error = (result.errors[0] if result.errors and not result.ok_models else "").replace("|", "\\|")[:110]
        lines.append(f"| {result.name} | {entry.get('dialect', '?')} | {entry.get('status', '?')} | {verified} | {error} |")

    found_native = [s for s in scans if s.native_ok]
    keyed_decisions = [s for s in scans if s.decision_ids and not s.native_ok]
    lines += ["", "## Decision models seen", ""]
    if found_native:
        lines += [f"- **{s.name}**: verified {', '.join(f'{m} ({d})' for d, m in s.native_ok)}" for s in found_native]
    for s in keyed_decisions:
        hint = f"set `{s.auth_env}` to verify" if s.auth_env and not s.used_key else ("busy" if s.native_busy else "did not pass")
        shown = ", ".join(s.decision_ids[:8]) + (" …" if len(s.decision_ids) > 8 else "")
        lines.append(f"- {s.name}: {shown} ({hint})")
    if not found_native and not keyed_decisions:
        lines.append("- none")

    interesting = [s for s in scans if s.native_ok or s.chat_ok or s.decision_ids or s.moved_from or s.used_key]
    keyless = [s for s in scans if s.needs_key and s not in interesting]
    failing = [s for s in scans if not s.needs_key and s not in interesting and s.note.startswith("/models failed")]
    quiet = len(scans) - len(interesting) - len(keyless) - len(failing)
    lines += ["", f"## Candidates ({len(scans)} scanned)", "", "| Candidate | Key used | Result |", "|---|---|---|"]
    for s in interesting:
        result = s.note + (f"; moved from {s.moved_from}" if s.moved_from else "")
        lines.append(f"| {s.name} | {'yes' if s.used_key else 'no'} | {result.replace('|', '/')} |")
    if keyless:
        lines += ["", f"**Need a key ({len(keyless)})**, add the secret to scan them: "
                  + ", ".join(f"{s.name} (`{s.auth_env}`)" if s.auth_env else s.name for s in keyless)]
    if failing:
        lines += ["", f"**Unreachable ({len(failing)}):** " + ", ".join(f"{s.name} ({s.note[16:60]})" for s in failing)]
    if quiet:
        lines += ["", f"{quiet} more answered but had nothing usable without a key."]

    if hf:
        lines += ["", "## Open-weight decision models on Hugging Face", "",
                  "Not callable until someone hosts them; listed so new releases are noticed.", ""]
        lines += [f"- [{m}](https://huggingface.co/{m})" for m in hf[:30]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _dump(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


async def run(args: argparse.Namespace) -> int:
    started = time.monotonic()
    env = dict(os.environ)
    registry = json.loads(REGISTRY.read_text())
    original = copy.deepcopy(registry)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    candidates_doc = json.loads(CANDIDATES.read_text())
    candidates_original = copy.deepcopy(candidates_doc)
    all_candidates: list[dict[str, Any]] = candidates_doc["candidates"]
    catalog_changes = [] if args.no_scan else expand_candidates(all_candidates, await catalog_providers())
    candidates = list(all_candidates)
    if args.only:
        wanted = set(args.only.split(","))
        candidates = [c for c in candidates if c["name"] in wanted]
        registry_entries = [e for e in registry["providers"] if e["name"] in wanted]
    else:
        registry_entries = list(registry["providers"])

    gate = asyncio.Semaphore(CONCURRENCY)

    async def limited(coro):
        async with gate:
            return await coro

    entry_jobs = [limited(verify_entry(e, env)) for e in registry_entries]
    async def bounded_scan(candidate: dict[str, Any]) -> ScanResult:
        try:
            return await asyncio.wait_for(scan_candidate(candidate, env), SCAN_TIMEOUT)
        except asyncio.TimeoutError:
            return ScanResult(candidate["name"], candidate["base_url"], candidate.get("auth_env"), False,
                              note="/models failed: scan timed out")

    scan_jobs = [] if args.no_scan else [limited(bounded_scan(c)) for c in candidates]
    results = await asyncio.gather(*entry_jobs, *scan_jobs, hugging_face_finds())
    entries: list[EntryResult] = list(results[: len(entry_jobs)])
    scans: list[ScanResult] = list(results[len(entry_jobs): len(entry_jobs) + len(scan_jobs)])
    hf: list[str] = results[-1]

    changes = apply_moves(all_candidates, registry, scans) + merge(registry, state, entries, scans)
    changes += catalog_changes[:20] + ([f"... and {len(catalog_changes) - 20} more new candidates"] if len(catalog_changes) > 20 else [])
    errors = validate_registry(registry)
    if errors:
        print("refusing to write an invalid registry:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1

    text = report(registry, entries, scans, changes, hf, time.monotonic() - started)
    print(text)
    if args.dry_run:
        return 0
    if registry != original:
        REGISTRY.write_text(_dump(registry))
    for candidate in all_candidates:
        candidate.pop("alt_base_url", None)  # per-run hint, not saved
    if candidates_doc != candidates_original:
        CANDIDATES.write_text(_dump(candidates_doc))
    STATE.parent.mkdir(exist_ok=True)
    new_state = _dump(state)
    if not STATE.exists() or STATE.read_text() != new_state:
        STATE.write_text(new_state)
    REPORT.write_text(text)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    parser.add_argument("--only", help="comma-separated candidate/entry names")
    parser.add_argument("--no-scan", action="store_true", help="only re-verify registry entries")
    sys.exit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
