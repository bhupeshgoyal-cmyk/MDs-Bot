"""
Interactive CLI for the MD Agent.

Run with:
    python main.py

Loads the local data_source/ corpus, then drops you into a chat loop with
a persona that behaves like a Bulge Bracket Managing Director: it routes
your request to one of the four workstreams (MIS, Deck, Announcement,
Capital-Raise Model), audits whether the data folder actually supports
what you're asking for, and either asks you precise clarifying questions
or actually generates the deliverable into outputs/.

Answering clarifying questions: all outstanding questions are listed
up front, but answer them ONE AT A TIME — the agent re-prompts you with
the next question after each answer. This is a deliberately mechanical,
ordered queue — not free-form NLU — so the agent never has to guess which
answer maps to which question.

This is a thin rendering layer; the actual turn-by-turn conversation logic
(shared with the Streamlit UI in app.py) lives in src/agent/conversation.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from config.settings import DATA_SOURCE_DIR, MODEL_CONFIG
from src.agent import conversation
from src.agent.llm_client import LLMClient, LLMConfigError
from src.agent.orchestrator import Orchestrator

BANNER = r"""
================================================================
  MD AGENT — Institutional Investment Banking Workstream Agent
================================================================
Persona : Bulge Bracket Managing Director (zero-hallucination mode)
Data    : {data_dir}
Model   : {model_id}
----------------------------------------------------------------
Type a request (e.g. "build a deck for our latest round") or:
  /reload         - re-ingest data_source/ (after adding/changing files)
  /brand          - show extracted brand colors/fonts and any ambiguity
  /decktemplate Q - show which prior deck Q would be mirrored against
  /html2pptx P    - convert an (edited) HTML deck at path P into .pptx
  /help           - show this banner again
  /exit           - quit

When asked clarifying questions, answer one at a time — I'll re-prompt
you with each next question.
================================================================
"""


def print_banner() -> None:
    print(BANNER.format(data_dir=DATA_SOURCE_DIR, model_id=MODEL_CONFIG.model_id))


def print_brand_report(orch: Orchestrator) -> None:
    report = orch.audit_brand_guidelines()
    print(f"\nBrand documents scanned: {len(report.source_documents)}")
    if report.distinct_hex_codes():
        print("Colors found:")
        for role, codes in report.colors_by_role().items():
            print(f"  {role}: {', '.join('#' + c for c in sorted(codes))}")
        labeled = {c for codes in report.colors_by_role().values() for c in codes}
        unlabeled = sorted(set(report.distinct_hex_codes()) - labeled)
        if unlabeled:
            print(f"  (unlabeled): {', '.join('#' + c for c in unlabeled)}")
    if report.distinct_fonts():
        print(f"Fonts found: {', '.join(report.distinct_fonts())}")

    questions = report.to_clarifying_questions()
    if questions:
        print("\nMD: This is not resolved enough to use yet —")
        for i, q in enumerate(questions, start=1):
            print(f"  {i}. {q}")
    else:
        print("\nMD: Brand guidelines are unambiguous. Safe to use.")
    print()


def print_template_selection(orch: Orchestrator, query: str) -> None:
    result = orch.select_deck_template(query)
    print(f"\nQuery: \"{query}\"")
    if not result.candidates:
        print("No prior decks found in data_source/decks/.\n")
        return
    print("Candidates (best match first):")
    for profile, score in result.candidates[:5]:
        print(f"  [{score:.2f}] {profile.source_path.name} — {profile.slide_count} slides")

    question = result.to_clarifying_question()
    if question:
        print(f"\nMD: {question}")
    else:
        print(f"\nMD: I'd mirror {result.best_match.source_path.name}'s structure for this.")
    print()


def render_outcome(outcome: conversation.TurnOutcome) -> None:
    decision = outcome.decision
    if decision is not None:
        print(f"\n[workstream: {decision.workstream.value}]")
        if decision.clarifying_questions:
            print("MD: Before I draft anything, I need the following confirmed —")
            print("    (I don't guess. Unsupported numbers in investor-facing material are how careers end.)\n")
            for i, q in enumerate(decision.clarifying_questions, start=1):
                print(f"  {i}. {q}")
        elif decision.ready_to_generate:
            print("MD: Data supports this request. Generating now...")

    if outcome.blocked_no_llm:
        print(
            "MD: I'm ready to generate, but no ANTHROPIC_API_KEY is configured — "
            "see README for setup. No file written.\n"
        )
        return

    if outcome.generation_result is not None:
        result = outcome.generation_result
        if result.success:
            print(f"MD: Done. {result.message}")
            for extra in result.extra_output_paths:
                print(f"    Also written: {extra}")
            print()
        elif result.clarifying_questions:
            print("MD: I started generating but hit a gap — need this confirmed first:\n")
            for i, q in enumerate(result.clarifying_questions, start=1):
                print(f"  {i}. {q}")
        else:
            print(f"MD: {result.message or 'Generation did not complete.'}\n")

    if outcome.awaiting_answer and outcome.next_question:
        print(f"\nMD: Next:\n  {outcome.next_question}\n")
    elif decision is not None and decision.clarifying_questions:
        print()


def run_repl() -> None:
    orch = Orchestrator()
    print_banner()
    n_docs = orch.load_corpus()
    print(f"Ingested {n_docs} document(s) from {DATA_SOURCE_DIR}.\n")

    try:
        llm: Optional[LLMClient] = LLMClient()
    except LLMConfigError as exc:
        llm = None
        print(f"NOTE: {exc}")
        print("      /brand, /decktemplate, and routing/clarifying-questions still work without it.")
        print("      Generation will be blocked until a key is configured.\n")

    # Fields the user has confirmed verbally in this session — once
    # answered, we stop re-asking for them. A production build should
    # persist this per-session/per-engagement rather than in memory only.
    known_fields: dict[str, str] = {}
    pending: Optional[conversation.PendingQuestions] = None

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            break
        if user_input == "/help":
            print_banner()
            continue
        if user_input == "/reload":
            n_docs = orch.load_corpus()
            print(f"Re-ingested {n_docs} document(s).\n")
            continue
        if user_input == "/brand":
            print_brand_report(orch)
            continue
        if user_input.startswith("/decktemplate"):
            query = user_input[len("/decktemplate"):].strip() or "investor update deck"
            print_template_selection(orch, query)
            continue
        if user_input.startswith("/html2pptx"):
            arg = user_input[len("/html2pptx"):].strip()
            if not arg:
                print("MD: Usage: /html2pptx <path-to-deck.html>  "
                      "(re-converts an HTML deck — e.g. one you've edited — into .pptx)\n")
                continue
            try:
                from src.generators.html_deck_converter import html_deck_to_pptx
                out = html_deck_to_pptx(Path(arg).expanduser(), brand=orch.get_effective_brand_style())
                print(f"MD: Converted to {out}\n")
            except (FileNotFoundError, ValueError) as exc:
                print(f"MD: {exc}\n")
            continue

        outcome, pending = conversation.handle_turn(orch, llm, user_input, known_fields, pending)
        render_outcome(outcome)


def main() -> int:
    run_repl()
    return 0


if __name__ == "__main__":
    sys.exit(main())
