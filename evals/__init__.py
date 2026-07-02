"""
Evaluation harness for the MD Agent.

Measures the agent's generated artifacts on three axes — fill rate,
number-fabrication, and (where present) source-citation coverage — across a
fixed set of golden requests, run multiple times to average out LLM
non-determinism. It also records per-artifact LLM call counts and any
model-specific quirks (e.g. the Opus temperature self-heal) so those are
visible rather than silently papered over.

`python -m evals.run` produces a JSON report under evals/reports/ and diffs
it against the previous run. See evals/README.md.

This package does NOT modify the system under test: instrumentation is
installed by monkeypatching LLMClient._create at runtime (evals/instrument.py)
and removed when the run finishes.
"""
