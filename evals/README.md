# Eval harness

Measures generated artifacts on fill rate, number-fabrication, and citation
coverage across fixed golden requests, run N times and aggregated on the
**median** to average out LLM non-determinism. Also records per-artifact LLM
call counts and model quirks (e.g. the Opus temperature self-heal).

## Run

```bash
python -m evals.run                 # all goldens, 3 runs each, default model
python -m evals.run --runs 1 --only deck_investor
python -m evals.run --model claude-opus-4-8
python -m evals.run --set-baseline  # write this run to the committed baseline
```

Runs at temperature 0 where the model allows. A full run writes:
- `evals/reports/<name>_<stamp>.json` — full report incl. fabrication examples (**gitignored**, carries corpus snippets)
- `evals/reports/latest_metrics.json` — sanitized metrics (gitignored, local diff)
- `evals/baseline_metrics.json` — the committed, corpus-text-free baseline the gate diffs against

## The merge gate (`evals/gate.py`)

Every PR is checked against `baseline_metrics.json`. Four blocking rules:

1. **deck_fabrication_flags_zero** — every deck stays at 0 fabrication flags.
   Overrides everything: a PR that introduces a deck fab flag does not merge,
   regardless of fill-rate gains. This is the grounding invariant.
2. **deck_fill_floor** — no deck drops below the baseline's lowest deck
   (currently company_overview @ 0.889).
3. **deck_citation_no_regression** — deck citation coverage never regresses.
   Phase-1 target: measurably above 0.00.
4. **nondeck_generation_no_regression** — non-deck generation success never
   regresses. Phase-1 target: `mis_latest` generating on ≥ 2/3 runs.

## Metrics

- **fill rate** — fraction of an artifact's content units (deck slides, MIS
  sections, announcement doc) that carry real content vs a `DATA MISSING` /
  empty placeholder.
- **fabrication flag** — a significant number in the output that does not
  appear verbatim in the retrieved corpus. Conservative (substring match
  against a normalized corpus), so it under-flags rather than over-flags;
  Python-computed numbers with no provenance will flag until Phase 2 adds
  provenance tags — that over-count is the safe direction for the gate.
- **citation coverage** — fraction of content units carrying a source
  citation (MIS KPI rows, deck metric-table Source columns).

## Golden requests (`evals/golden.py`)

Six requests across all four workstreams. `force_generate` bypasses the
GroundingGate for workstreams that block on required fields (announcement,
model), so generator quality is still measured; the report labels those runs.
