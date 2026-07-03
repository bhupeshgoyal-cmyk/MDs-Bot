"""
Eval entrypoint: `python -m evals.run [--runs N] [--model ID] [--only id,id]`.

Drives each golden request through the real system (Orchestrator ->
GroundingGate -> generation_pipeline), N times, at temperature 0 where the
model allows, then aggregates on the MEDIAN to average out LLM
non-determinism. Writes a JSON report to evals/reports/ and prints a summary
+ diff vs the previous report.

Gates (used from Phase 2 onward, reported from the baseline): a change must not
regress median fill rate by >2 points and must not increase fabrication flags.
"""

from __future__ import annotations

import argparse
import json
import statistics
import traceback
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from config.settings import MODEL_CONFIG
from src.agent import extraction, generation_pipeline
from src.agent.llm_client import LLMClient, LLMConfigError
from src.agent.orchestrator import Orchestrator, Workstream

from evals import checks
from evals.gate import DECK_FILL_FLOORS, evaluate_gate
from evals.golden import GOLDENS, GoldenRequest
from evals.instrument import Instrumentation

REPORTS_DIR = Path(__file__).parent / "reports"
# Committed, corpus-text-free metrics used as the merge-gate reference. The full
# reports/ tree is gitignored (it carries corpus snippets); this file is not.
BASELINE_PATH = Path(__file__).parent / "baseline_metrics.json"


def sanitized_metrics(report: dict) -> dict:
    """Metrics-only view safe to commit: numbers per golden, no fabrication
    examples, no sample messages, no file names — nothing corpus-derived."""
    return {
        "name": report["name"],
        "timestamp": report["timestamp"],
        "model": report["model"],
        "runs_per_golden": report["runs_per_golden"],
        "corpus": {
            "n_docs": report["corpus"]["n_docs"],
            "n_chunks": report["corpus"]["n_chunks"],
            "excluded_no_text_count": len(report["corpus"]["excluded_no_text"]),
            "near_empty_count": len(report["corpus"]["near_empty"]),
        },
        "totals": report["totals"],
        "deck_fill_floors": DECK_FILL_FLOORS,
        "goldens": [
            {
                k: g[k]
                for k in (
                    "id", "workstream", "runs", "generation_success", "gate_ready",
                    "gate_bypassed", "n_clarifying", "median_fill_rate",
                    "median_citation_coverage", "median_calls", "median_fab_flags",
                    "max_fab_flags", "outcomes",
                )
            }
            for g in report["goldens"]
        ],
    }


def _median(vals: list) -> float | None:
    nums = [v for v in vals if isinstance(v, (int, float))]
    return round(statistics.median(nums), 3) if nums else None


def _corpus_view(orch: Orchestrator) -> dict:
    docs = orch._documents
    text_parts = []
    excluded_no_text = []
    near_empty = []
    for d in docs:
        chars = sum(len(c.text) for c in d.chunks)
        text_parts.append(d.full_text)
        name = str(d.path.relative_to(orch.parser.root_dir))
        if chars == 0:
            excluded_no_text.append(name)
        elif chars < 1000:
            near_empty.append({"file": name, "chars": chars})
    joined = "\n".join(text_parts)
    return {
        "n_docs": len(docs),
        "n_chunks": len(orch.store._chunks),
        "excluded_no_text": excluded_no_text,
        "near_empty": near_empty,
        "_normalized": checks.normalize_corpus(joined),
        "_sig_keys": checks.build_corpus_number_index(joined),
    }


def _run_one(orch, llm, inst, golden: GoldenRequest, normalized_corpus: str, sig_keys: set, idx: int) -> dict:
    label = f"{golden.id}#{idx}"
    known = dict(golden.known_fields)
    rec: dict = {"gate_ready": None, "n_clarifying": 0, "gate_bypassed": False, "generated": False}
    with inst.request(label):
        start = inst.snapshot()
        try:
            decision = orch.handle_request(golden.message, known_fields=known, llm=llm)
            rec["gate_ready"] = decision.ready_to_generate
            rec["n_clarifying"] = len(decision.clarifying_questions)
            workstream = decision.workstream
            if workstream == Workstream.UNKNOWN:
                workstream = Workstream(golden.workstream)

            should_generate = (decision.ready_to_generate and not decision.clarifying_questions) or golden.force_generate
            rec["gate_bypassed"] = should_generate and not (
                decision.ready_to_generate and not decision.clarifying_questions
            )
            if not should_generate:
                rec["outcome"] = "blocked_by_gate"
                rec["calls"] = inst.snapshot() - start
                return rec

            result = generation_pipeline.run_generation(orch, llm, workstream, known, golden.message)
            rec["calls"] = inst.snapshot() - start
            rec["success"] = result.success
            rec["message"] = result.message[:200]
            if not result.success or result.output_path is None:
                rec["outcome"] = "generation_failed"
                return rec

            path = Path(result.output_path)
            rec["generated"] = True
            rec["artifact"] = path.name
            fill = checks.fill_for(golden.workstream, path)
            fab = checks.fabrication_scan(checks.artifact_text(path), normalized_corpus, sig_keys)
            rec["fill_rate"] = fill.get("fill_rate")
            rec["fill_detail"] = {k: v for k, v in fill.items() if k != "per_slide"}
            rec["citation_coverage"] = fill.get("citation_coverage")
            rec["n_numbers"] = fab["n_numbers"]
            rec["n_fab_flags"] = fab["n_flags"]
            rec["fab_examples"] = fab["flags"][:8]
            rec["outcome"] = "ok"
        except Exception as exc:  # noqa: BLE001
            rec["calls"] = inst.snapshot() - start
            rec["outcome"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()[-800:]
    return rec


def _aggregate(golden: GoldenRequest, runs: list[dict]) -> dict:
    generated = [r for r in runs if r.get("generated")]
    fab_flags = [r.get("n_fab_flags") for r in generated]
    all_examples: list[dict] = []
    for r in generated:
        all_examples.extend(r.get("fab_examples", []))
    # de-dup examples by value
    seen, uniq = set(), []
    for ex in all_examples:
        if ex["value"] not in seen:
            seen.add(ex["value"])
            uniq.append(ex)
    return {
        "id": golden.id,
        "workstream": golden.workstream,
        "runs": len(runs),
        "generation_success": len(generated),
        "gate_ready": runs[0].get("gate_ready"),
        "gate_bypassed": any(r.get("gate_bypassed") for r in runs),
        "n_clarifying": runs[0].get("n_clarifying"),
        "median_fill_rate": _median([r.get("fill_rate") for r in generated]),
        "median_citation_coverage": _median([r.get("citation_coverage") for r in generated]),
        "median_calls": _median([r.get("calls") for r in runs]),
        "median_fab_flags": _median(fab_flags),
        "max_fab_flags": max(fab_flags) if fab_flags else None,
        "fab_examples": uniq[:10],
        "outcomes": [r.get("outcome") for r in runs],
        "sample_message": next((r.get("message") for r in runs if r.get("message")), None),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3, help="runs per golden (median aggregated)")
    ap.add_argument("--model", default=MODEL_CONFIG.model_id)
    ap.add_argument("--only", default="", help="comma-separated golden ids to include")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--set-baseline", action="store_true",
                    help="write this run's metrics to the committed baseline_metrics.json")
    args = ap.parse_args()

    goldens = GOLDENS
    if args.only:
        wanted = set(args.only.split(","))
        goldens = [g for g in GOLDENS if g.id in wanted]

    print(f"[eval] loading corpus...", flush=True)
    orch = Orchestrator()
    orch.load_corpus()
    corpus = _corpus_view(orch)
    normalized_corpus = corpus.pop("_normalized")
    sig_keys = corpus.pop("_sig_keys")
    print(f"[eval] corpus: {corpus['n_docs']} docs, {corpus['n_chunks']} chunks; "
          f"{len(corpus['excluded_no_text'])} empty docs", flush=True)

    try:
        llm = LLMClient(config=replace(MODEL_CONFIG, model_id=args.model, temperature=0.0))
    except LLMConfigError as exc:
        print(f"[eval] no LLM: {exc}")
        return 1

    inst = Instrumentation()
    inst.install()
    per_golden = []
    try:
        for g in goldens:
            runs = []
            for i in range(args.runs):
                print(f"[eval] {g.id} run {i + 1}/{args.runs}...", flush=True)
                runs.append(_run_one(orch, llm, inst, g, normalized_corpus, sig_keys, i))
            agg = _aggregate(g, runs)
            per_golden.append(agg)
            print(f"       -> fill={agg['median_fill_rate']} "
                  f"fab_flags(med)={agg['median_fab_flags']} calls(med)={agg['median_calls']} "
                  f"gen={agg['generation_success']}/{args.runs} gate_ready={agg['gate_ready']}", flush=True)
    finally:
        inst.uninstall()

    fill_rates = [g["median_fill_rate"] for g in per_golden if isinstance(g["median_fill_rate"], (int, float))]
    deck_fill = [g["median_fill_rate"] for g in per_golden
                 if g["workstream"] == "deck" and isinstance(g["median_fill_rate"], (int, float))]
    total_fab = sum(g["median_fab_flags"] for g in per_golden if isinstance(g["median_fab_flags"], (int, float)))

    report = {
        "name": args.name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "runs_per_golden": args.runs,
        "corpus": corpus,
        "kpi_substitutions": extraction.MIS_KPI_SUBSTITUTIONS,
        "model_quirks": inst.quirks,
        "totals": {
            "overall_median_fill_rate": _median(fill_rates),
            "deck_median_fill_rate": _median(deck_fill),
            "total_median_fab_flags": total_fab,
            "total_llm_calls": inst.total_calls,
        },
        "goldens": per_golden,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = REPORTS_DIR / f"{args.name}_{stamp}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    metrics = sanitized_metrics(report)
    (REPORTS_DIR / "latest_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.set_baseline:
        BASELINE_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[eval] baseline set: {BASELINE_PATH}")

    baseline = json.loads(BASELINE_PATH.read_text()) if BASELINE_PATH.exists() else None
    _print_summary(report, baseline)
    if baseline is not None and not args.set_baseline:
        print("-" * 78)
        print(evaluate_gate(metrics, baseline).render())
    print(f"\n[eval] report written: {out}")
    return 0


def _print_summary(report: dict, prev: dict | None) -> None:
    t = report["totals"]
    print("\n" + "=" * 78)
    print(f"EVAL REPORT — {report['name']}  ({report['model']}, {report['runs_per_golden']} runs/golden)")
    print("=" * 78)
    print(f"corpus: {report['corpus']['n_docs']} docs / {report['corpus']['n_chunks']} chunks")
    if report["corpus"]["excluded_no_text"]:
        print(f"EXCLUDED_NO_TEXT ({len(report['corpus']['excluded_no_text'])}): "
              + ", ".join(report["corpus"]["excluded_no_text"]))
    if report["corpus"]["near_empty"]:
        print("near-empty: " + ", ".join(f"{n['file']}({n['chars']}c)" for n in report["corpus"]["near_empty"]))
    print("-" * 78)
    print(f"{'golden':26} {'fill':>6} {'cite':>6} {'fab':>5} {'calls':>6} {'gen':>5} {'gate':>6}")
    for g in report["goldens"]:
        fr = "n/a" if g["median_fill_rate"] is None else f"{g['median_fill_rate']:.2f}"
        cc = "n/a" if g["median_citation_coverage"] is None else f"{g['median_citation_coverage']:.2f}"
        fab = "n/a" if g["median_fab_flags"] is None else f"{g['median_fab_flags']:.0f}"
        calls = "-" if g["median_calls"] is None else f"{g['median_calls']:.0f}"
        gate = "ready" if g["gate_ready"] else ("bypass" if g["gate_bypassed"] else "BLOCK")
        print(f"{g['id']:26} {fr:>6} {cc:>6} {fab:>5} {calls:>6} {g['generation_success']}/{g['runs']:<3} {gate:>6}")
    print("-" * 78)
    print(f"OVERALL median fill: {t['overall_median_fill_rate']}   "
          f"DECK median fill: {t['deck_median_fill_rate']}   "
          f"total fab flags: {t['total_median_fab_flags']}   "
          f"total LLM calls: {t['total_llm_calls']}")
    if report["model_quirks"]:
        print(f"MODEL QUIRKS ({len(report['model_quirks'])}): "
              + "; ".join(f"{q['type']}[{q['model']}]@{q['request']}" for q in report["model_quirks"][:6]))
    else:
        print("MODEL QUIRKS: none")
    for s in report.get("kpi_substitutions", []):
        print(f"KPI SUBSTITUTION: {s['requested']} -> {s['used']} ({s['reason']})")

    if prev:
        pt = prev["totals"]
        print("-" * 78)
        print("DIFF vs previous report:")
        _delta("overall fill", pt["overall_median_fill_rate"], t["overall_median_fill_rate"])
        _delta("deck fill", pt["deck_median_fill_rate"], t["deck_median_fill_rate"])
        _delta("fab flags", pt["total_median_fab_flags"], t["total_median_fab_flags"], higher_bad=True)
    else:
        print("-" * 78)
        print("(no previous report — this is the baseline)")


def _delta(label: str, old, new, higher_bad: bool = False) -> None:
    if not isinstance(old, (int, float)) or not isinstance(new, (int, float)):
        print(f"  {label}: {old} -> {new}")
        return
    d = round(new - old, 3)
    arrow = "→" if d == 0 else ("↑" if d > 0 else "↓")
    print(f"  {label}: {old} -> {new}  ({arrow}{abs(d)})")


if __name__ == "__main__":
    raise SystemExit(main())
