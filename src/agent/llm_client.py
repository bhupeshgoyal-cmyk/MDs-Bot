"""
Thin Anthropic client wrapper for the MD Agent.

Two call shapes only, deliberately:

1. `extract_structured()` — fact extraction. Uses Anthropic tool-use with a
   FORCED tool call so the model's response is schema-validated structured
   data, not free text we'd have to regex a JSON blob out of. Every schema
   used against this method must allow `null` for any field that might not
   be present in the supplied context — the system prompt instructs the
   model to return null rather than infer, and callers (src/agent/extraction.py)
   treat null exactly like "still missing," never like "zero" or "n/a".

2. `draft_prose()` — free-text drafting (MIS commentary, announcement
   copy). The model has latitude over phrasing/tone here, never over which
   facts to state — callers only ever pass it facts that are already
   confirmed present.

Neither method decides whether something is "missing enough to block
generation" — that decision is made entirely by the mechanical
GroundingGate (src/agent/persona.py) before any of this is ever called.
"""

from __future__ import annotations

import os
from typing import Optional

from config.settings import MODEL_CONFIG, ModelConfig


class LLMConfigError(RuntimeError):
    """Raised when the client can't be constructed (e.g. no API key)."""


class LLMError(RuntimeError):
    """Raised when the Anthropic API call itself fails (network, rate
    limit, auth, etc.) — callers should treat this as 'generation failed,
    no file written,' never as 'field is missing.'"""


class LLMMalformedOutputError(RuntimeError):
    """Raised when a tool-use call doesn't return the expected tool_use
    block. Callers should treat this the same as 'extraction found
    nothing' — surface a clarifying question, don't crash."""


class LLMClient:
    """
    Usage:
        client = LLMClient()  # raises LLMConfigError if ANTHROPIC_API_KEY is unset
        data = client.extract_structured(system_prompt, payload, tool_schema)
        prose = client.draft_prose(system_prompt, payload)
    """

    def __init__(self, config: ModelConfig = MODEL_CONFIG, api_key: Optional[str] = None):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise LLMConfigError(
                "ANTHROPIC_API_KEY is not set. Export it, or put it in a .env file "
                "in the project root, before attempting to generate anything."
            )

        try:
            import anthropic
        except ImportError as exc:
            raise LLMConfigError(
                "The 'anthropic' package is not installed. Run `pip install anthropic`."
            ) from exc

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=resolved_key)
        self.config = config
        # Some newer models (e.g. claude-opus-4-8) reject the `temperature`
        # parameter with a 400 "temperature is deprecated for this model".
        # We can't know that up front, so we send it, and on that specific
        # error retry once without it and remember to omit it thereafter for
        # this client — otherwise EVERY call to such a model fails and (since
        # callers swallow LLMError) silently produces empty output.
        self._send_temperature = True

    def _create(self, **kwargs):
        """Single chokepoint for messages.create — applies the model's decoding
        params and the temperature-compatibility self-heal, normalizing any SDK
        failure into LLMError."""
        if self._send_temperature:
            kwargs["temperature"] = self.config.temperature
        try:
            return self.client.messages.create(
                model=self.config.model_id, max_tokens=self.config.max_tokens, **kwargs
            )
        except Exception as exc:  # noqa: BLE001 - normalize every SDK failure mode
            if self._send_temperature and "temperature" in str(exc).lower():
                self._send_temperature = False
                kwargs.pop("temperature", None)
                try:
                    return self.client.messages.create(
                        model=self.config.model_id, max_tokens=self.config.max_tokens, **kwargs
                    )
                except Exception as exc2:  # noqa: BLE001
                    raise LLMError(f"Anthropic API call failed: {exc2}") from exc2
            raise LLMError(f"Anthropic API call failed: {exc}") from exc

    def extract_structured(
        self,
        system_prompt: str,
        user_payload: str,
        tool_schema: dict,
        tool_name: str = "extract",
    ) -> dict:
        """
        Forces the model to call a single tool named `tool_name` whose
        `input_schema` is `tool_schema`, and returns its `.input` dict.
        `tool_schema` should mark every field nullable and the system
        prompt should already instruct "return null, don't guess" — this
        method does not add that instruction itself, since the exact
        wording belongs with the caller's domain-specific prompt.
        """
        response = self._create(
            system=system_prompt,
            messages=[{"role": "user", "content": user_payload}],
            tools=[
                {
                    "name": tool_name,
                    "description": "Record the extracted fields.",
                    "input_schema": tool_schema,
                }
            ],
            tool_choice={"type": "tool", "name": tool_name},
        )

        for block in response.content:
            if getattr(block, "type", None) == "tool_use" and block.name == tool_name:
                return dict(block.input)

        raise LLMMalformedOutputError(
            f"Expected a '{tool_name}' tool_use block in the response but found none."
        )

    def draft_prose(self, system_prompt: str, user_payload: str) -> str:
        """Plain free-text completion. Returns concatenated text blocks."""
        response = self._create(
            system=system_prompt,
            messages=[{"role": "user", "content": user_payload}],
        )

        text_blocks = [block.text for block in response.content if getattr(block, "type", None) == "text"]
        if not text_blocks:
            raise LLMMalformedOutputError("Response contained no text content.")
        return "\n".join(text_blocks).strip()
