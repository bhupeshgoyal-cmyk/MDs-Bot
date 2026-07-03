"""
The merge gate — the four rules that decide whether a PR may proceed,
enforced mechanically against the committed baseline (evals/baseline_metrics.json)
so they hold by CI, not by memory.

Confirmed rules (see project brief):

  1. FABRICATION FLAGS — every deck must stay at 0 fabrication flags. This
     overrides everything: a PR that introduces a deck fab flag does NOT merge
     regardless of any fill-rate gain. (Grounding is the invariant we protect
     above all.)
  2. DECK FILL FLOOR — PER-DECK floors, each deck must meet its OWN floor
     (DECK_FILL_FLOORS), not a single shared minimum. deck_board's floor is
     lower (0.857) because two of its sections — next_quarter_outlook and
     specific_board_approvals — are structurally forward-looking and have never
     been groundable from this corpus (retrieval ~0.12-0.15, far below the 0.55
     grounding threshold). Their DATA MISSING is CORRECT signal and stays in the
     fill denominator; the floor, not the denominator, is what accounts for it.
     Those two are a KNOWN CORPUS GAP (needs source material to fill legitimately),
     not a code gap. If future work adds outlook/approval source, board's floor
     should be raised accordingly.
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

# Per-deck fill floors (each deck must meet its own). Also mirrored into
# baseline_metrics.json as "deck_fill_floors"; the committed baseline is the
# source of record, this constant is the fallback default. deck_board's 0.857
# reflects its two forever-forward-looking sections (see rule 2).
DECK_FILL_FLOORS = {
    "deck_investor": 0.889,
    "deck_company_overview": 0.889,
    "deck_board": 0.857,
}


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

    # 2. Deck fill floor: PER-DECK — each deck must meet its OWN floor. Floors
    #    come from the committed baseline ("deck_fill_floors"), falling back to
    #    the DECK_FILL_FLOORS constant.
    floors = baseline.get("deck_fill_floors") or DECK_FILL_FLOORS
    below = []
    for g in _decks(current):
        fr = g["median_fill_rate"]
        floor = floors.get(g["id"])
        if floor is None or not isinstance(fr, (int, float)):
            continue
        if fr < floor - EPS:
            below.append(f"{g['id']}={fr} (floor {floor})")
    checks.append(Check(
        "deck_fill_floor",
        not below,
        "each deck >= its own floor" if not below else "below own floor: " + "; ".join(below),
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
