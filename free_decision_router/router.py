from __future__ import annotations

import time
from dataclasses import dataclass

from .models import DecisionRequest
from .providers import Decision, Provider, ProviderError, merge_providers, sorted_providers

# Canonical model names the router understands without a provider prefix.
CANONICAL_MODELS = ["jev", "jev-1.14", "jev-1.13", "clef", "clef-flash", "clef-2", "clef-omni", "emulated"]


class NoProviderAvailable(RuntimeError):
    pass


@dataclass(frozen=True)
class RoutedDecision:
    decision: Decision
    requested: str
    fallback: bool  # True when the requested model had no working backend
    errors: list[str]  # what failed before the answer, e.g. a rejected caller key


class DecisionRouter:
    def __init__(self, providers: list[Provider], cooldown_seconds: float = 60) -> None:
        # Smartest first; weaker providers are fallbacks.
        self.providers = sorted_providers(providers)
        self.cooldown_seconds = cooldown_seconds
        self._cooling_until: dict[str, float] = {}

    def plan(self, model: str, providers: list[Provider] | None = None) -> list[tuple[Provider, str | None]]:
        """Which (provider, model) pairs serve the requested model, in order."""
        providers = self.providers if providers is None else providers
        model = (model or "auto").strip()
        if model == "auto":
            return [(p, None) for p in providers]

        def by_name(name: str) -> Provider | None:
            return next((p for p in providers if p.name == name), None)

        if provider := by_name(model):  # bare provider name, e.g. "llm7"
            return [(provider, None)]
        prefix, sep, rest = model.partition(":")
        if sep and (provider := by_name(prefix)):
            return [(provider, rest or None)]
        return [(p, model) for p in providers if p.serves(model)]

    def _cooling(self, provider: Provider) -> bool:
        return provider.shared and self._cooling_until.get(provider.name, 0) > time.monotonic()

    async def _try(
        self, request: DecisionRequest, pairs: list[tuple[Provider, str | None]], errors: list[str]
    ) -> Decision | None:
        # Skip providers cooling down after a 429, unless nothing else is left.
        ready = [pair for pair in pairs if not self._cooling(pair[0])] or pairs
        for provider, model in ready:
            try:
                return await provider.decide(request, model)
            except ProviderError as error:
                errors.append(str(error))
                if error.rate_limited and provider.shared:
                    self._cooling_until[provider.name] = time.monotonic() + self.cooldown_seconds
        return None

    async def decide(self, request: DecisionRequest, caller: list[Provider] | None = None) -> RoutedDecision:
        """``caller``: providers built from keys sent with this request only."""
        providers = merge_providers(self.providers, caller) if caller else self.providers
        errors: list[str] = []
        pairs = self.plan(request.model, providers)
        decision = await self._try(request, pairs, errors) if pairs else None
        if decision:
            return RoutedDecision(decision, request.model, fallback=False, errors=errors)
        if not pairs:
            errors.append(f"no enabled provider serves model '{request.model}'")
        is_auto = request.model in ("", "auto")
        if not request.strict and not is_auto:
            tried = {p.name for p, _ in pairs}
            rest = [(p, None) for p in providers if p.name not in tried]
            decision = await self._try(request, rest, errors)
            if decision:
                return RoutedDecision(decision, request.model, fallback=True, errors=errors)
        raise NoProviderAvailable("; ".join(errors))
