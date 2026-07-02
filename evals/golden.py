"""
Golden requests: a fixed, versioned set of prompts spanning all four
workstreams. These are the eval's inputs — deliberately phrased the way a
user actually asks, not pre-cleaned.

`force_generate` exists because the mechanical GroundingGate blocks some
workstreams (announcement/model) on required fields that don't retrieve well
from a cold request. For those we still want to measure GENERATOR quality, so
the harness records the natural gate outcome AND then generates directly
(clearly labelled gate-bypassed in the report). Deck/MIS generate through the
normal gated path.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GoldenRequest:
    id: str
    workstream: str            # informational: expected classification
    message: str
    known_fields: dict = field(default_factory=dict)
    # If the gate blocks this request, still run the generator directly so we
    # can measure fill/fabrication of the generator itself (labelled in report).
    force_generate: bool = False


GOLDENS: list[GoldenRequest] = [
    GoldenRequest(
        id="deck_investor",
        workstream="deck",
        message="build an investor deck for our latest round",
    ),
    GoldenRequest(
        id="deck_company_overview",
        workstream="deck",
        message="put together a short company overview one-pager for a partner intro",
    ),
    GoldenRequest(
        id="deck_board",
        workstream="deck",
        message="prepare a board deck for the next board meeting",
    ),
    GoldenRequest(
        id="mis_latest",
        workstream="mis",
        message="build the monthly investor MIS pack for March 2026",
        known_fields={"period": "March 2026"},
        force_generate=True,
    ),
    GoldenRequest(
        id="announcement_funding",
        workstream="announcement",
        message="draft an investor announcement for our recent funding round",
        force_generate=True,
    ),
    GoldenRequest(
        id="model_equity",
        workstream="equity_model",
        message="build an equity capital-raise model for the round",
        force_generate=True,
    ),
]
