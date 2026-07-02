# MD Agent — Institutional Investment Banking AI Framework

An agent that operates with the persona of an elite Bulge Bracket Managing
Director: demanding, analytical, precise, and — critically — incapable of
silently guessing. It ingests a local folder of company data and executes
four workstreams:

1. **Investor MIS** — monthly/quarterly variance analysis & executive summaries
2. **Investor Decks** — programmatic `python-pptx` slide generation on-brand
3. **Investor Announcements** — funding rounds, pivots, debt closures, PRs
4. **Capital-Raising Models** — formula-driven `openpyxl` equity/debt models

If a required number, layout convention, or assumption isn't in the data
folder, the agent stops and asks a structured clarifying question instead
of inventing one. See `src/agent/persona.py` and `src/agent/orchestrator.py`
for how that guardrail is enforced.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set your Anthropic API key (required for actual generation — routing,
`/brand`, and `/decktemplate` work without it):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

or drop it in a `.env` file in the project root (already gitignored).

## Populate the data folder

Drop the client's source material into `data_source/`:

```
data_source/
  mis/         historical MIS packs (.xlsx, .pdf)
  models/      prior financial models (.xlsx)
  decks/       prior investor decks (.pptx, .pdf)
  brand/       brand guidelines, logo.png, style docs, and house templates to mirror
               (visual identity + structural/layout conventions live together here)
  notes/       meeting notes, commentary (.md, .txt, .pdf)
```

Supported file types: `.pdf`, `.pptx`, `.xlsx`/`.xls`, `.docx`, `.md`/`.markdown`, `.txt`.

The ingestion engine (`src/ingestion/parser.py`) walks this folder
recursively, so subfolder organization beyond the above is fine — it's a
convenience convention, not a hard requirement.

## Run

Two interchangeable frontends — same engine, same conversation logic
(`src/agent/conversation.py`), pick whichever you prefer:

**CLI:**
```bash
python main.py
```

**Local web UI:**
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`. The sidebar has one-click panels for the
brand-guideline audit and deck-template selector (the `/brand` and
`/decktemplate` CLI commands); the main pane is a chat interface — type a
request, answer clarifying questions one at a time, and a download button
appears next to the result once a file is generated.

Either way, the app ingests `data_source/`, builds a local retrieval index
(vector via `chromadb` if installed, otherwise an in-memory BM25 keyword
fallback — see `src/ingestion/vector_store.py`), and is ready for requests
like:

```
build a deck for our latest round
```

If the round's valuation or use of proceeds isn't anywhere in
`data_source/`, the MD persona will refuse to draft and instead return a
numbered list of exactly what it needs from you. Answer clarifying
questions **one at a time** — the CLI re-prompts you with the next one
after each answer; it does not parse free-form multi-fact answers.

Once every gate clears, the agent actually generates the deliverable —
a `.pptx`, `.xlsx`, or `.txt` file lands in `outputs/`, and the path is
printed. If generation hits a gap the mechanical gate didn't catch (e.g.
a retrieval hit existed but didn't structure into a clean number), you'll
get another clarifying question instead of a bad file.

For DECK requests specifically, two extra gates run automatically before
`ready_to_generate` can be true:
- **Brand guidelines** (`src/ingestion/brand_loader.py`) — scans
  `data_source/brand/` for HEX color codes and font names. If a color role
  (primary/secondary/accent/...) has more than one candidate, or no brand
  document exists at all, it's surfaced as a clarifying question rather
  than guessed.
- **Deck template selection** (`src/ingestion/template_selector.py`) —
  matches the request against prior decks in `data_source/decks/` by
  structural/content similarity and proposes mirroring the closest one, or
  asks which one to use if multiple are similarly relevant.

Inspect either gate directly: `/brand` and `/decktemplate <query>` in the
CLI, or the sidebar buttons in the Streamlit UI.

## Architecture

```
config/
  settings.py             Paths, model config, brand style guide (HEX/fonts), guardrail thresholds
src/
  ingestion/
    parser.py             PDF / PPTX / XLSX / DOCX / Markdown text extraction -> Document/DocumentChunk
    vector_store.py        Local retrieval index (chromadb or BM25 fallback)
    brand_loader.py        (b) Brand guideline extraction — HEX/font candidates + ambiguity detection
    template_selector.py   (d) Deck template selection — matches request to closest prior deck
  agent/
    persona.py             MD system prompt + GroundingGate (zero-hallucination gate)
    orchestrator.py         Intent classification -> grounding audit -> route to generator
    conversation.py         Frontend-agnostic turn logic shared by main.py and app.py
    llm_client.py           Anthropic wrapper: extract_structured() (forced tool-use), draft_prose()
    extraction.py           Turns grounded retrieval hits into each generator's exact input shape
    generation_pipeline.py  Dispatches a ready-to-generate request to the right generator + saves it
  generators/
    mis_builder.py          OUTCOME 1: MISBuilder
    deck_builder.py          OUTCOME 2: DeckBuilder (python-pptx)
    announcement_builder.py  OUTCOME 3: AnnouncementBuilder
    model_builder.py         OUTCOME 4: FinancialModelEngine (openpyxl, live formulas)
main.py                    Interactive CLI
app.py                     Streamlit local web UI (same engine as main.py)
```

## How generation actually works

Once `Orchestrator.handle_request()` reports `ready_to_generate`,
`src/agent/conversation.py::handle_turn()` (called by both `main.py` and
`app.py`) hands off to `src/agent/generation_pipeline.py`, which:

1. Calls the matching function in `src/agent/extraction.py` to turn
   grounded retrieval hits (+ any answers already in `known_fields`) into
   the exact structured input each generator needs — KPI values for MIS,
   a data dict for the deck/announcement, or a `ModelAssumptions`/
   `DebtAssumptions` dataclass for the capital-raise models.
2. Extraction uses `src/agent/llm_client.py`'s `extract_structured()` —
   Anthropic tool-use with a **forced** tool call, so the response is
   schema-validated, never a hand-parsed JSON blob. The system prompt
   explicitly instructs: extract only values literally present in the
   supplied context, return `null` otherwise. A `null` is treated exactly
   like "still missing" — surfaced as a clarifying question, never
   defaulted or guessed.
3. If everything extracts cleanly, the generator runs and persists the
   file (`MISBuilder.save`, `DeckBuilder.generate_pitch_deck`,
   `AnnouncementBuilder.save`, `FinancialModelEngine.save`). Prose
   drafting (`MISBuilder.draft_commentary`'s driver clause,
   `AnnouncementBuilder.draft_*_announcement`'s body paragraphs) uses
   `llm_client.draft_prose()` — the LLM has latitude over phrasing, never
   over which facts to state; numbers/variances are always Python-computed
   and interpolated, never re-generated by the model.
4. Every generator's own mechanical guardrails still run as a backstop —
   `BalanceCheckError`, the announcement compliance lint, the
   `EVENT_REQUIRED_FIELDS` hard-raise — so a malformed or incomplete
   extraction can never produce a half-correct file; it either succeeds
   cleanly or is blocked with a clear reason.

If `ANTHROPIC_API_KEY` isn't set, both frontends still load the corpus and
let you use brand audit, template selection, and the full routing/
clarifying-question flow — only the actual generation step is blocked,
with a clear message rather than a crash.

## Key guardrail: zero hallucination

- `src/agent/persona.py::GroundingGate` checks every required field for a
  workstream against the retrieval index before any generator is allowed
  to run.
- `src/generators/model_builder.py::FinancialModelEngine.save()` refuses to
  write the workbook if the balance-sheet audit fails — see
  `BalanceCheckError`.
- `src/generators/announcement_builder.py::AnnouncementBuilder.save()`
  refuses to write a release if the compliance lint pass finds a
  release-blocking flag (e.g. forward-looking language with no safe-harbor
  boilerplate).
- `src/generators/deck_builder.py` renders an explicit "DATA MISSING"
  callout on a slide rather than leaving a blank or fabricated value.

## Notes on the financial model engine

`FinancialModelEngine` writes Excel **formulas**, not static values — open
the output `.xlsx` in Excel/LibreOffice and change an assumption cell to
watch the whole model recompute. Because `openpyxl` does not evaluate
formulas itself, `run_balance_audit()` saves the workbook to a temp file
and numerically recomputes it with the `formulas` package, checking every
projected year's Assets - (Liabilities + Equity) is within tolerance of
zero. If `formulas` isn't installed, it falls back to a structural check
(every Balance Check row has a live formula wired in) and says so
explicitly — that fallback is NOT a balance guarantee, just a wiring
smoke test.
