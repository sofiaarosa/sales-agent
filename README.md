# Ecommerce Sales Flow

A single-agent CrewAI Flow that plays an iterative sales advisor: it takes a short shopper
request, asks a few targeted clarifying questions grounded in your product catalog, and ends
with a 1-3 product recommendation. If the shopper doesn't like what's offered, it summarizes
what was learned, excludes the rejected picks, and tries another round.

See `AGENTS.md` for CrewAI API reference.

## How it works

One `sales_advisor` Agent (`src/ecommerce_sales_flow/sales_advisor/agent.py`) is rebuilt fresh
every turn and called directly via `Agent.kickoff_async()` — there is no `Crew`/`Task`, since
this is one persona reusing one tool across a conversation loop, not multiple collaborating
specialists. The `SalesAdvisorFlow` in `main.py` owns the loop:

- **Adaptive catalog** (`sales_advisor/catalog.py`): loads the product file and classifies each
  column as numeric, categorical, or free text — no fixed schema. Whatever columns your store's
  data has (scent notes, sizes, materials, whatever) are what the agent can filter on.
- **One tool** (`sales_advisor/tools.py`): `CatalogQueryTool` filters/sorts by any column.
- **Session-memory shortlist**: the agent narrows a capped shortlist (`candidate_cap`, default
  8) every turn — it can only shrink, never grow back to the full catalog mid-round. Enforced by
  a guardrail (`sales_advisor/guardrails.py`), not just prompted.
- **Rounds**: each round is capped at `max_turns_per_round` (default 4, hard stop — a
  best-effort recommendation is forced rather than asking forever). After any recommendation,
  the shopper can accept or reject it; a rejection summarizes the round, excludes the rejected
  product(s), and starts a fresh round.

## Personalization — swap the store, not the code

Everything store-specific lives in `store/`:

| File | What it controls |
|---|---|
| `store/products.csv` (or `.json`) | The catalog — any columns, e.g. add `material`/`size` for apparel instead of `scent_family` |
| `store/store_description.txt` | Who the store is — becomes the agent's persona |
| `store/sales_briefing.txt` | How to run the conversation: tone, question strategy, and the `max_turns_per_round` / `candidate_cap` settings block at the top |

Point at different files via env vars instead of editing code:

```bash
export SALES_PRODUCTS_PATH=store/other_products.json
export SALES_STORE_DESCRIPTION_PATH=store/other_description.txt
export SALES_BRIEFING_PATH=store/other_briefing.txt
export SALES_ADVISOR_LLM=anthropic/claude-sonnet-4-20250514  # optional, defaults to crewai's default LLM
```

## Installation

Requires Python >=3.10 <3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Add your LLM provider key to `.env` (defaults to `OPENAI_API_KEY`; set `SALES_ADVISOR_LLM` to use a different provider).

## Running

```bash
uv run kickoff
```

This starts an interactive terminal conversation. The final recommendation is saved to
`output/recommendation.md`.

To run non-interactively with a JSON trigger payload instead of the terminal prompt:

```bash
uv run run_with_trigger '{"request": "a gift for my sister"}'
```

(Answers to follow-up questions are still read from stdin — this only supplies the opening
request.)

To visualize the flow graph:

```bash
uv run plot
```
