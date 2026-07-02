"""
Global configuration for the MD Agent framework.

Centralizes every path, model parameter, and brand constant so that no
generator module ever hardcodes a magic string. If you rebrand, re-point
the data folder, or swap LLM providers, this is the only file that should
need to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Drop all client-provided source material here: historical MIS, models,
# decks, brand guidelines, meeting notes, board packs, etc. The ingestion
# engine treats this as the single source of truth and the agent is
# forbidden from inventing facts that aren't traceable to a file in here.
DATA_SOURCE_DIR = PROJECT_ROOT / "data_source"

# Sub-folders the ingestion engine expects (created on demand, not enforced).
DATA_SOURCE_MIS_DIR = DATA_SOURCE_DIR / "mis"
DATA_SOURCE_MODELS_DIR = DATA_SOURCE_DIR / "models"
DATA_SOURCE_DECKS_DIR = DATA_SOURCE_DIR / "decks"
# Visual identity (logo, hex colors, fonts) AND structural/layout
# conventions (prior deck outlines, MIS section ordering, model tab
# layout) live together here — both answer "what should this look/be
# organized like," as opposed to "what are the facts."
DATA_SOURCE_BRAND_DIR = DATA_SOURCE_DIR / "brand"
DATA_SOURCE_NOTES_DIR = DATA_SOURCE_DIR / "notes"

# Where the agent writes finished artifacts (decks, models, MIS, announcements).
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Local vector/keyword index persistence (chroma or faiss + a pickled BM25 store).
INDEX_DIR = PROJECT_ROOT / ".index"

for _dir in (
    DATA_SOURCE_DIR,
    DATA_SOURCE_MIS_DIR,
    DATA_SOURCE_MODELS_DIR,
    DATA_SOURCE_DECKS_DIR,
    DATA_SOURCE_BRAND_DIR,
    DATA_SOURCE_NOTES_DIR,
    OUTPUT_DIR,
    INDEX_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# LLM / model configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    """Anthropic model + decoding parameters used by the agent layer."""

    provider: str = "anthropic"
    model_id: str = "claude-sonnet-4-6"
    # Use a deliberately low temperature: this agent drafts capital-markets
    # and regulatory-facing material, where creative drift is a liability,
    # not a feature.
    temperature: float = 0.15
    max_tokens: int = 4096
    # Hard ceiling on how many retrieved chunks get stuffed into context per
    # query, to keep grounding tight and auditable.
    max_context_chunks: int = 12


MODEL_CONFIG = ModelConfig()


# ---------------------------------------------------------------------------
# Brand style guide
# ---------------------------------------------------------------------------
# These are FALLBACK defaults only. The ingestion engine should always
# attempt to parse an authoritative brand guideline document out of
# data_source/brand/ first; persona.py and orchestrator.py must flag to the
# user when no such document exists and these defaults are being used
# instead, since a wrong color/font on an investor deck is a real error.

@dataclass(frozen=True)
class BrandStyle:
    """Hex codes, fonts, and layout constants for generated collateral."""

    # Color palette (hex, no '#') -------------------------------------------------
    primary_hex: str = "0B2545"      # deep navy - headers, title slides
    secondary_hex: str = "13315C"    # secondary navy - section dividers
    accent_hex: str = "D4AF37"       # gold - callouts, highlights, KPIs
    background_hex: str = "FFFFFF"   # slide / sheet background
    text_dark_hex: str = "1A1A1A"    # body copy
    text_light_hex: str = "FFFFFF"   # text on dark backgrounds
    positive_hex: str = "1E7B34"     # favorable variance / growth
    negative_hex: str = "B00020"     # unfavorable variance / decline
    neutral_grid_hex: str = "D9D9D9" # table borders, gridlines

    # Typography --------------------------------------------------------------
    heading_font: str = "Georgia"
    body_font: str = "Calibri"
    monospace_font: str = "Consolas"

    heading_size_title: int = 32
    heading_size_section: int = 24
    body_size_default: int = 12
    body_size_footnote: int = 8

    # Layout --------------------------------------------------------------
    slide_width_in: float = 13.333  # 16:9 widescreen
    slide_height_in: float = 7.5
    slide_margin_in: float = 0.5

    logo_path: Path = field(default_factory=lambda: DATA_SOURCE_BRAND_DIR / "logo.png")


BRAND_STYLE = BrandStyle()


# ---------------------------------------------------------------------------
# Zero-hallucination / guardrail thresholds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GuardrailConfig:
    """Knobs that control how aggressively the agent refuses to guess."""

    # Minimum retrieval similarity score (0-1) for a fact to be considered
    # "grounded." Below this, the fact is treated as missing.
    min_grounding_score: float = 0.55
    # Required fields per workstream. The orchestrator cross-checks these
    # against retrieved context before allowing a generator to run.
    required_fields_mis: tuple = ("period", "revenue", "ebitda", "cash_balance")
    # Decks are narrative/soft-fact deliverables, not hard financial figures:
    # audience and narrative purpose are inferred from the corpus + the
    # user's own request rather than gated on a literal retrieval match (see
    # extraction.extract_deck_data) — only company_name is a hard
    # requirement there. The deck's own "DATA MISSING" placeholder callouts
    # (src/generators/deck_builder.py) remain the backstop against silently
    # fabricated numbers.
    required_fields_deck: tuple = ()
    required_fields_announcement: tuple = ("event_type", "headline_facts")
    required_fields_equity_model: tuple = (
        "base_revenue", "growth_assumptions", "margin_assumptions", "raise_amount", "use_of_proceeds",
    )
    required_fields_debt_model: tuple = (
        "ebitda", "facility_size", "tenor_years", "interest_rate", "amortization_profile",
    )
    # Balance-sheet check tolerance (in absolute currency units) before the
    # model audit trips a warning instead of saving.
    balance_check_tolerance: float = 1.0


GUARDRAILS = GuardrailConfig()
