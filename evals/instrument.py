"""
Runtime instrumentation of the system under test — installed by
monkeypatching, removed on teardown, so no production file changes.

Captures two things the eval report needs:
  * per-request LLM call count (for the Phase-2 1.5x call-count budget), and
  * model quirks — every time a call self-heals/retries (today: the Opus
    "temperature is deprecated" 400 that LLMClient silently recovers from).
    Surfacing these is a hard requirement: model-specific quirks must be
    visible, not papered over.
"""

from __future__ import annotations

import contextlib

from src.agent.llm_client import LLMClient


class Instrumentation:
    def __init__(self) -> None:
        self.total_calls = 0
        self.quirks: list[dict] = []
        self.current_label: str | None = None
        self._orig_create = None

    def install(self) -> None:
        self._orig_create = LLMClient._create
        orig = self._orig_create
        inst = self

        def wrapped(client_self, **kwargs):
            inst.total_calls += 1
            temp_before = client_self._send_temperature
            try:
                return orig(client_self, **kwargs)
            finally:
                # LLMClient flips _send_temperature True->False the first time a
                # model rejects `temperature` and it retries without it.
                if temp_before and not client_self._send_temperature:
                    inst.quirks.append(
                        {
                            "type": "temperature_deprecated_self_heal",
                            "model": client_self.config.model_id,
                            "request": inst.current_label,
                            "detail": "model rejected `temperature`; retried without it",
                        }
                    )

        LLMClient._create = wrapped

    def uninstall(self) -> None:
        if self._orig_create is not None:
            LLMClient._create = self._orig_create
            self._orig_create = None

    @contextlib.contextmanager
    def request(self, label: str):
        """Scope a block to one golden run; returns nothing, but callers read
        `snapshot()` before/after to get calls used by this request."""
        self.current_label = label
        try:
            yield
        finally:
            self.current_label = None

    def snapshot(self) -> int:
        return self.total_calls
