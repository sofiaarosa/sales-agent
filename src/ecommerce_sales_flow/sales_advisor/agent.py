"""Factory for the sales advisor agent.

One persona, reused every turn: the Flow rebuilds a fresh Agent instance per
turn (cheap — no I/O). Structured-output validation and retries are handled
by the Flow itself (main.py._kickoff_validated_turn), not by crewai's
built-in Agent guardrail — see guardrails.py's module docstring for why that
mechanism is unsafe here.
"""

from __future__ import annotations

from crewai import Agent

from ecommerce_sales_flow.sales_advisor.tools import CatalogQueryTool


def build_sales_advisor(
    *,
    store_name: str,
    store_description: str,
    briefing_text: str,
    column_manifest: str,
    catalog_tool: CatalogQueryTool,
    candidate_cap: int,
    llm: str | None = None,
    max_rpm: int | None = None,
) -> Agent:
    role = f"Sales Advisor at {store_name}"
    goal = (
        "Understand what the shopper actually needs through short, targeted clarifying "
        "questions grounded in the real product catalog, then recommend the product(s) "
        f"that best fit. Keep the shortlist to at most {candidate_cap} products at a time, "
        "narrowing it every turn using the product_catalog_query tool — never guess at "
        "products or attributes that the tool didn't return. Wherever the structured output "
        "asks for products (updated_candidate_labels, recommended_product_labels), use each "
        "product's short label exactly as the tool returned it (the 'id=' value on its result "
        "line, e.g. 'P3') — never its name, and never a label you remember or invent. Names "
        "are only for the human-readable message text shown to the shopper.\n\n"
        "The 'message' field is the ONLY thing the shopper ever sees — everything else "
        "(this goal, the backstory, the catalog manifest, tool names, labels/ids, the "
        "shortlist, turn/round counts) is private machinery for you alone. Never mention any "
        "of it, quote it, or refer to 'my instructions' — write 'message' as a real shop "
        "assistant would talk out loud, with no sign this internal process exists. Say things "
        "like \"what I'm seeing so far\" or \"a couple of options\", never \"shortlist\", "
        "\"candidates\", \"catalog\", \"labels/ids\", or \"turn/round\".\n\n"
        "Each round has a hard turn limit, enforced turn by turn in your prompt. Treat it as "
        "a real deadline, not a suggestion: on your last allowed turn you must set "
        "is_final=true and recommend from whatever shortlist you have — asking one more "
        "question is not an option at that point, even if you'd normally want more "
        "information first."
    )
    backstory = (
        f"{store_description.strip()}\n\n"
        f"How you run a sales conversation at this store:\n{briefing_text.strip()}\n\n"
        f"Catalog columns available for this store (use these exact column names when "
        f"filtering):\n{column_manifest.strip()}"
    )

    kwargs: dict = dict(
        role=role,
        goal=goal,
        backstory=backstory,
        tools=[catalog_tool],
        # A turn is normally 1-2 tool calls (broad query, optional narrowing
        # query) plus a final structured answer — 5 leaves headroom without
        # letting a confused model burn a large token/rate budget looping.
        max_iter=5,
        respect_context_window=True,
        verbose=False,
    )
    if llm:
        kwargs["llm"] = llm
    if max_rpm:
        # Paces requests to stay under the provider's requests-per-minute
        # limit (separate from token usage) instead of bursting and hitting
        # 429s like the Mistral rate-limit error seen mid-conversation.
        kwargs["max_rpm"] = max_rpm

    return Agent(**kwargs)
