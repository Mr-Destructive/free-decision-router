"""Jev/Clef-compatible decision API router over free, key-less providers."""

__all__ = ["create_app"]


def __getattr__(name: str):
    # Lazy, so `python -m free_decision_router.registry` doesn't build the app first.
    if name == "create_app":
        from .app import create_app

        return create_app
    raise AttributeError(name)
