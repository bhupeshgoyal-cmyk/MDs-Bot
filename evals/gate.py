"""
The merge gate — the four rules that decide whether a PR may proceed,
enforced mechanically against the committed baseline (evals/baseline_metrics.json)
so they hold by CI, not by memory.

Confirmed rules (see project brief):

  1. FABRICATION FLAGS — every deck must stay at 0 fabrication flags. This
     overrides everything: a PR that introduces a deck fab flag does NOT merge
     regardless of any fill-rate gain. (Grounding is the invariant we protect
     above all.)
  2. DECK FILL FLOOR — every deck's median fill rate must stay >= 0.89 (the
     lowest deck at baseline, company_overview). No regression.
  3. DECK CITATION COVERAGE — must not regress below baseline. Phase-1 target
     is any measurable improvement above 0.00.
  4. NON-DECK GENERATION — non-deck generation success must not regress below
     baseline. Phase-1 target is at least mis_latest generating on >= 2/3 runs.

Rules 1, 2, 3, 4 are blocking. The Phase-1 targets on 3 and 4 are reported as
progress, not enforced per-PR (a given PR may legitimately move only one).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

# Small tolerance so float rounding (0.889 vs 0.89) never trips a gate.
EPS = 1e-6
MIS_TARGET_RUNS = 2  # of 3


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    blocking: bool = True
    target_note: str = ""


@dataclass
class GateResult:
    passed: bool
    checks: list[Check]

    def render(self) -> str:
        lines = ["GATE vs baseline:"]
        for c in self.checks:
            mark = "PASS" if c.passed else "FAIL"
            block = "" if c.blocking else " (non-blocking)"
            lines.append(f"  [{mark}] {c.name}{block}: {c.detail}")
            if c.target_note:
                lines.append(f"         target: {c.target_note}")
        lines.append(f"  => {'PASS — PR may proceed' if self.passed else 'FAIL — PR must not merge'}")
        return "\n".join(lines)


def _decks(report: dict) -> list[dict]:
    return [g for g in report["goldens"] if g["workstream"] == "deck"]


def _nondecks(report: dict) -> list[dict]:
    return [g for g in report["goldens"] if g["workstream"] != "deck"]


def _mean_deck_citation(report: dict) -> float:
    vals = [g["median_citation_coverage"] for g in _decks(report)
            if isinstance(g["median_citation_coverage"], (int, float))]
    return round(statistics.mean(vals), 3) if vals else 0.0


def evaluate_gate(current: dict, baseline: dict) -> GateResult:
    checks: list[Check] = []

    # 1. Deck fabrication flags == 0 (hard, overrides everything)
    bad_fab = [g["id"] for g in _decks(current) if (g.get("median_fab_flags") or 0) > 0]
    checks.append(Check(
        "deck_fabrication_flags_zero",
        not bad_fab,
        "all decks 0 fab flags" if not bad_fab else f"fab flags appeared on: {bad_fab}",
    ))

    # 2. Deck fill floor: no deck may drop below the baseline's lowest deck
    #    (company_overview @ 0.889). Floor derived from baseline, not hardcoded,
    #    so the baseline passes its own gate and the floor tracks reality.
    base_deck_fills = [g["median_fill_rate"] for g in _decks(baseline)
                       if isinstance(g["median_fill_rate"], (int, float))]
    floor = min(base_deck_fills) if base_deck_fills else 0.0
    below = [(g["id"], g["median_fill_rate"]) for g in _decks(current)
             if isinstance(g["median_fill_rate"], (int, float)) and g["median_fill_rate"] < floor - EPS]
    checks.append(Check(
        "deck_fill_floor",
        not below,
        f"all decks >= {round(floor, 3)} (baseline floor)" if not below else f"below floor {round(floor,3)}: {below}",
    ))

    # 3. Deck citation coverage — no regression below baseline
    cur_cite, base_cite = _mean_deck_citation(current), _mean_deck_citation(baseline)
    checks.append(Check(
        "deck_citation_no_regression",
        cur_cite >= base_cite - 1e-9,
        f"deck citation coverage {cur_cite} (baseline {base_cite})",
        target_note=f"Phase-1 target > 0.00 (currently {cur_cite})",
    ))

    # 4. Non-deck generation — no regression below baseline
    cur_gen = sum(g["generation_success"] for g in _nondecks(current))
    base_gen = sum(g["generation_success"] for g in _nondecks(baseline))
    mis = next((g for g in _nondecks(current) if g["id"] == "mis_latest"), None)
    mis_gen = mis["generation_success"] if mis else 0
    checks.append(Check(
        "nondeck_generation_no_regression",
        cur_gen >= base_gen,
        f"non-deck generations {cur_gen} (baseline {base_gen})",
        target_note=f"Phase-1 target: mis_latest >= {MIS_TARGET_RUNS}/3 (currently {mis_gen}/3)",
    ))

    passed = all(c.passed for c in checks if c.blocking)
    return GateResult(passed, checks)
