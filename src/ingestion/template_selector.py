"""
Deck template selection.

Inspects prior decks ingested from data_source/decks/ and builds a
structural profile of each one — its slide count and ordered slide
titles — so the agent can mirror the most relevant prior deck's layout
for a new request, or surface candidates to the user when more than one
is a plausible match.

This module never guesses semantic intent ("this is THE board deck
template") from a filename alone; selection is driven by retrieval
similarity between the user's stated purpose and the deck's actual slide
content, via the same VectorStore used everywhere else in the framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config.settings import DATA_SOURCE_DECKS_DIR
from src.ingestion.parser import Document
from src.ingestion.vector_store import VectorStore


@dataclass
class DeckTemplateProfile:
    source_path: Path
    slide_count: int
    slide_titles: list[str] = field(default_factory=list)

    @property
    def structure_summary(self) -> str:
        return " -> ".join(self.slide_titles) if self.slide_titles else "(no slide titles extracted)"


@dataclass
class TemplateSelectionResult:
    best_match: Optional[DeckTemplateProfile]
    candidates: list[tuple[DeckTemplateProfile, float]]  # (profile, score), sorted descending
    is_ambiguous: bool

    def to_clarifying_question(self) -> Optional[str]:
        """None means: proceed, the choice is clear (or there's nothing to choose between)."""
        if self.best_match is None:
            return (
                "No prior deck in data_source/decks/ resembles this request closely enough "
                "to mirror its structure. Should I use the default problem / solution / "
                "market / financials / ask structure, or is there a specific prior deck "
                "I should match instead?"
            )
        if self.is_ambiguous:
            options = "; ".join(
                f"{profile.source_path.name} ({profile.slide_count} slides: "
                f"{profile.structure_summary[:80]}{'...' if len(profile.structure_summary) > 80 else ''})"
                for profile, _ in self.candidates[:3]
            )
            return f"Multiple prior decks are similarly relevant here — which structure should I mirror? {options}"
        return None


class DeckTemplateSelector:
    """
    Usage:
        selector = DeckTemplateSelector(store)
        profiles = selector.build_profiles(documents)
        result = selector.select(profiles, "investor update on our Series B")
        if result.to_clarifying_question():
            ... surface to user ...
        else:
            mirror result.best_match.slide_titles when building the new deck
    """

    # If the top match's score doesn't lead the second-best match by at
    # least this margin, treat the choice as ambiguous rather than picking
    # silently.
    AMBIGUITY_MARGIN = 0.08

    def __init__(self, store: VectorStore, decks_dir: Path = DATA_SOURCE_DECKS_DIR):
        self.store = store
        self.decks_dir = decks_dir

    def build_profiles(self, documents: list[Document]) -> list[DeckTemplateProfile]:
        profiles = []
        for doc in documents:
            if doc.source_type != "pptx":
                continue
            if not self._is_deck_document(doc.path):
                continue
            titles = []
            for chunk in doc.chunks:
                first_line = chunk.text.split("\n", 1)[0].strip()
                if first_line:
                    titles.append(first_line)
            profiles.append(
                DeckTemplateProfile(
                    source_path=doc.path,
                    slide_count=len(doc.chunks),
                    slide_titles=titles,
                )
            )
        return profiles

    def _is_deck_document(self, path: Path) -> bool:
        try:
            path.relative_to(self.decks_dir)
            return True
        except ValueError:
            return False

    def select(self, profiles: list[DeckTemplateProfile], query: str) -> TemplateSelectionResult:
        if not profiles:
            return TemplateSelectionResult(best_match=None, candidates=[], is_ambiguous=False)

        by_path = {p.source_path: p for p in profiles}
        hits = self.store.query(query, top_k=max(len(profiles) * 3, 10))

        scored: dict[Path, float] = {}
        for hit in hits:
            path = hit.chunk.source_path
            if path in by_path:
                scored[path] = max(scored.get(path, 0.0), hit.score)

        ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
        candidates = [(by_path[path], score) for path, score in ranked]

        if not candidates:
            return TemplateSelectionResult(best_match=None, candidates=[], is_ambiguous=False)

        best_profile, best_score = candidates[0]
        is_ambiguous = (
            len(candidates) > 1 and (best_score - candidates[1][1]) < self.AMBIGUITY_MARGIN
        )
        return TemplateSelectionResult(
            best_match=best_profile,
            candidates=candidates,
            is_ambiguous=is_ambiguous,
        )
