from __future__ import annotations

import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from .models import DecisionRequest
from .custom import CustomProvider
from .providers import CallerHeaderError, caller_providers, configured_providers
from .router import CANONICAL_MODELS, DecisionRouter, NoProviderAvailable


def create_app(router: DecisionRouter | None = None) -> FastAPI:
    app = FastAPI(
        title="free-decision-router",
        version="0.1.0",
        description="Jev/Clef-compatible decision API backed by free, key-less providers.",
    )
    # No keys, no accounts: let browsers call it directly too.
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.state.router = router or DecisionRouter(configured_providers())

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True, "providers": [
            {"name": p.name, "emulated": p.emulated, "default_model": p.default_model}
            for p in app.state.router.providers
        ]}

    def _caller(http: Request, notes: list[str]) -> list:
        try:
            return caller_providers(http.headers, notes)
        except CallerHeaderError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.get("/v1/models")
    async def models(http: Request) -> dict:
        notes: list[str] = []
        caller = _caller(http, notes)
        providers = app.state.router.providers
        data = [{"id": "auto", "object": "model", "owned_by": "free-decision-router", "providers": [p.name for p in providers]}]
        for canonical in CANONICAL_MODELS:
            serving = [p.name for p in providers if p.serves(canonical)]
            if serving:
                data.append({"id": canonical, "object": "model", "owned_by": "free-decision-router", "providers": serving})
        for p in providers:
            data.append({"id": f"{p.name}:{p.default_model}", "object": "model", "owned_by": p.name, "emulated": p.emulated})
        result: dict = {"object": "list", "data": data}
        # With X-Provider-* headers: show what the router found on that endpoint.
        custom = next((p for p in caller if isinstance(p, CustomProvider)), None)
        if custom:
            try:
                result["custom"] = await custom.inspect()
            except Exception as error:  # noqa: BLE001 - report, don't fail the listing
                result["custom"] = {"error": str(error)}
        if notes:
            result["notes"] = notes
        return result

    async def _decide(request: DecisionRequest, http: Request) -> dict:
        # Optional per-request keys (see caller_providers); used once, never stored.
        notes: list[str] = []
        caller = _caller(http, notes)
        try:
            routed = await app.state.router.decide(request, caller)
        except NoProviderAvailable as error:
            detail = f"{error}" + (f" (notes: {'; '.join(notes)})" if notes else "")
            raise HTTPException(status_code=503, detail=detail) from error
        decision = routed.decision
        return {
            "id": f"dec-{uuid.uuid4().hex}",
            "object": "decision",
            "created": int(time.time()),
            "model": decision.model,
            "answers": decision.answers,
            "usage": decision.usage,
            "free_decision_router": {
                "provider": decision.provider,
                "emulated": decision.emulated,
                "requested_model": routed.requested,
                "fallback": routed.fallback,
                **({"via": decision.via} if decision.via else {}),
                **({"errors": routed.errors} if routed.errors else {}),
                **({"notes": notes} if notes else {}),
            },
        }

    # /v1/decisions is OpenRouter/AIML's path; /v1/systemone is TypeSafe's.
    app.post("/v1/decisions")(_decide)
    app.post("/v1/systemone")(_decide)
    return app


app = create_app()
