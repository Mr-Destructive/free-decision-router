"""Request schema: the Jev / Clef decision API.

A decision request carries a ``state`` (text or JSON) and a map of named,
typed ``questions``. Every question comes back as a typed answer with
probabilities, never as free text.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

QuestionType = Literal["noul", "choice", "score", "box"]


class Question(BaseModel):
    type: QuestionType
    instructions: str | dict[str, Any] | list[Any]
    # noul: optional {"true": ..., "false": ...}
    # choice: required {option_key: description | null}, 1..255 keys
    # score: required [level_0, level_1, ...], 2..10 levels, lowest first
    # box: not allowed
    criteria: dict[str, Any] | list[Any] | None = None

    @model_validator(mode="after")
    def _check_criteria(self) -> "Question":
        if self.type == "choice":
            if not isinstance(self.criteria, dict) or not 1 <= len(self.criteria) <= 255:
                raise ValueError("choice questions need criteria: an object of 1-255 option keys")
        elif self.type == "score":
            if not isinstance(self.criteria, list) or not 2 <= len(self.criteria) <= 10:
                raise ValueError("score questions need criteria: an array of 2-10 levels, lowest first")
        elif self.type == "noul":
            if self.criteria is not None and not isinstance(self.criteria, dict):
                raise ValueError('noul criteria must be an object like {"true": "...", "false": "..."}')
        elif self.type == "box" and self.criteria is not None:
            raise ValueError("box questions take no criteria")
        return self


class DecisionRequest(BaseModel):
    # "auto", a family name ("jev", "jev-1.14", "clef", "clef-flash", "clef-2",
    # "emulated"), or "provider:model" to pin one backend.
    model: str = "auto"
    state: str | dict[str, Any] | list[Any] | None = None
    questions: dict[str, Question] = Field(min_length=1, max_length=64)
    # data:image/...;base64,... URLs (Clef style). Only some backends accept them.
    images: list[str] | None = Field(default=None, max_length=32)
    # When the requested model has no free backend, fall back to the best free
    # one instead of failing. Set strict=true to fail instead.
    strict: bool = False
