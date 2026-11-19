import json
import re
from pydantic import BaseModel, field_validator
from typing import Literal

class LLMResponse(BaseModel):
    intent: Literal[
        "conversation",
        "clarification",
        "end_conversation",
        "human_handoff"
    ] = "conversation"
    response: str

    @field_validator("response")
    @classmethod
    def strip_embedded_json(cls, v: str) -> str:
        # Remove a trailing JSON object containing an "intent" field.
        cleaned = re.sub(
            r'\s*\{[^{}]*"intent"\s*:\s*"[^"]+"[^{}]*\}\s*$',
            '',
            v,
            flags=re.DOTALL,
        ).strip()

        return cleaned or v