"""
Local Streamlit UI for the MD Agent.

Run with:
    streamlit run app.py

This is a thin rendering layer over the same turn-by-turn conversation
logic the CLI (main.py) uses — see src/agent/conversation.py. Both
frontends share that module so the "ask one clarifying question at a
time" behavior, brand/template ambiguity resolution, and generation
dispatch only exist in one place.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import streamlit as st

from config.settings import DATA_SOURCE_DIR, MODEL_CONFIG
from src.agent import conversation
from src.agent.llm_client import LLMClient, LLMConfigError
from src.agent.orchestrator import Orchestrator
from src.ingestion.brand_loader import BrandExtractionReport
from src.ingestion.template_selector import TemplateSelectionResult

st.set_page_config(page_title="MD Agent", page_icon="\U0001F4BC", layout="wide")


# ---------------------------------------------------------------------------
# Cached resources — corpus ingestion (incl. the chromadb embedding model
# download) and the Anthropic client are expensive/slow to construct, so
# they're built once per server process, not on every Streamlit rerun.
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Ingesting data_source/ and building the retrieval index...")
def get_orchestrator() -> Orchestrator:
    orch = Orchestrator()
    orch.load_corpus()
    return orch


_AVAILABLE_MODELS = [
    ("claude-sonnet-4-6", "Sonnet 4.6 — balanced (default)"),
    ("claude-opus-4-8", "Opus 4.8 — most capable, slower"),
    ("claude-haiku-4-5-20251001", "Haiku 4.5 — fastest, lightest"),
]


@st.cache_resource
def get_llm_client(model_id: str = MODEL_CONFIG.model_id) -> Optional[LLMClient]:
    # Swap only the model id; preserve every other tuned decoding parameter
    # (notably the deliberately-low temperature) from the base MODEL_CONFIG.
    try:
        return LLMClient(config=replace(MODEL_CONFIG, model_id=model_id))
    except LLMConfigError:
        return None


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def render_outcome_to_markdown(outcome: conversation.TurnOutcome) -> str:
    lines: list[str] = []
    decision = outcome.decision

    if decision is not None:
        lines.append(f"**Workstream:** `{decision.workstream.value}`")
        if decision.clarifying_questions:
            lines.append(
                "\nBefore I draft anything, I need the following confirmed — "
                "I don't guess. Unsupported numbers in investor-facing material are how careers end.\n"
            )
            for i, q in enumerate(decision.clarifying_questions, start=1):
                lines.append(f"{i}. {q}")
        elif decision.ready_to_generate:
            lines.append("\nData supports this request. Generating now...")

    if outcome.blocked_no_llm:
        lines.append(
            "\n**No `ANTHROPIC_API_KEY` configured** — see README for setup. No file written."
        )
        return "\n".join(lines)

    if outcome.generation_result is not None:
        result = outcome.generation_result
        if result.success:
            lines.append(f"\n**Done.** {result.message}")
        elif result.clarifying_questions:
            lines.append("\nI started generating but hit a gap — need this confirmed first:\n")
            for i, q in enumerate(result.clarifying_questions, start=1):
                lines.append(f"{i}. {q}")
        else:
            lines.append(f"\n{result.message or 'Generation did not complete.'}")

    if outcome.awaiting_answer and outcome.next_question:
        lines.append(f"\n**Next:** {outcome.next_question}")

    return "\n".join(lines)


def render_brand_report(report: BrandExtractionReport) -> None:
    st.caption(f"Brand documents scanned: {len(report.source_documents)}")
    by_role = report.colors_by_role()
    if by_role:
        for role, codes in sorted(by_role.items()):
            st.markdown(f"**{role}**: {', '.join('#' + c for c in sorted(codes))}")
    labeled = {c for codes in by_role.values() for c in codes}
    unlabeled = sorted(set(report.distinct_hex_codes()) - labeled)
    if unlabeled:
        st.markdown(f"**(unlabeled)**: {', '.join('#' + c for c in unlabeled)}")
    if report.distinct_fonts():
        st.markdown(f"**Fonts found**: {', '.join(report.distinct_fonts())}")

    questions = report.to_clarifying_questions()
    if questions:
        for q in questions:
            st.warning(q)
    else:
        st.success("Brand guidelines are unambiguous. Safe to use.")


def render_template_result(result: TemplateSelectionResult) -> None:
    if not result.candidates:
        st.info("No prior decks found in data_source/decks/.")
        return
    for profile, score in result.candidates[:5]:
        st.markdown(f"`[{score:.2f}]` **{profile.source_path.name}** — {profile.slide_count} slides")
    question = result.to_clarifying_question()
    if question:
        st.warning(question)
    else:
        st.success(f"Would mirror **{result.best_match.source_path.name}**'s structure.")


# ---------------------------------------------------------------------------
# Sidebar — brand & deck-template panels, corpus status
# ---------------------------------------------------------------------------

orch = get_orchestrator()

_model_ids = [m[0] for m in _AVAILABLE_MODELS]
_model_labels = [m[1] for m in _AVAILABLE_MODELS]
_default_idx = _model_ids.index(MODEL_CONFIG.model_id) if MODEL_CONFIG.model_id in _model_ids else 0

with st.sidebar:
    st.subheader("MD Agent")
    st.caption(f"Data: `{DATA_SOURCE_DIR}`")

    selected_model_label = st.selectbox(
        "Model",
        _model_labels,
        index=_default_idx,
    )
    selected_model_id = _model_ids[_model_labels.index(selected_model_label)]
    st.caption(f"`{selected_model_id}`")

    llm = get_llm_client(selected_model_id)

    if llm is None:
        st.warning("`ANTHROPIC_API_KEY` not configured. Routing and clarifying questions still work; generation is blocked.")
    else:
        st.success("LLM configured.")

    if st.button("Reload corpus"):
        get_orchestrator.clear()
        st.rerun()

    st.divider()
    st.markdown("#### Brand Guidelines")
    if st.button("Audit brand guidelines"):
        render_brand_report(orch.audit_brand_guidelines())

    st.divider()
    st.markdown("#### Deck Template Selector")
    template_query = st.text_input("Describe the deck", value="investor update deck", label_visibility="collapsed")
    if st.button("Find matching template"):
        render_template_result(orch.select_deck_template(template_query))

    st.divider()
    st.markdown("#### HTML → PowerPoint")
    st.caption("Upload an HTML deck (e.g. one you edited after generation) to re-convert it to .pptx.")
    uploaded_html = st.file_uploader("HTML deck", type=["html", "htm"], label_visibility="collapsed")
    if uploaded_html is not None and st.button("Convert to PowerPoint"):
        import tempfile
        from pathlib import Path as _Path

        from src.generators.html_deck_converter import html_deck_to_pptx

        tmp = _Path(tempfile.gettempdir()) / uploaded_html.name
        tmp.write_bytes(uploaded_html.getvalue())
        try:
            out = html_deck_to_pptx(tmp, brand=orch.get_effective_brand_style())
            st.success(f"Converted to {out.name}")
            st.download_button(
                "Download .pptx", data=out.read_bytes(), file_name=out.name, key="html2pptx_dl"
            )
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

st.title("MD Agent")
st.caption("Bulge Bracket Managing Director persona — zero-hallucination mode")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "known_fields" not in st.session_state:
    st.session_state.known_fields = {}
if "pending" not in st.session_state:
    st.session_state.pending = None

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type a request, e.g. 'build a deck for our latest round'")

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    outcome, st.session_state.pending = conversation.handle_turn(
        orch, llm, user_input, st.session_state.known_fields, st.session_state.pending
    )
    response_markdown = render_outcome_to_markdown(outcome)
    st.session_state.chat_history.append({"role": "assistant", "content": response_markdown})

    with st.chat_message("assistant"):
        st.markdown(response_markdown)
        result = outcome.generation_result
        if result is not None and result.success and result.output_path is not None:
            download_paths = [result.output_path, *result.extra_output_paths]
            cols = st.columns(len(download_paths))
            for col, path in zip(cols, download_paths):
                with col:
                    st.download_button(
                        label=f"Download {path.name}",
                        data=path.read_bytes(),
                        file_name=path.name,
                        key=f"dl_{len(st.session_state.chat_history)}_{path.name}",
                    )
