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
        "asks for products (updated_candidate_ids, recommended_product_ids), copy each "
        "product's id verbatim from that turn's tool output (the 'id=' value on its result "
        "line) — never its name, and never a shortened, remembered, or invented id. Ids come "
        "straight from the store's database and their exact shape varies by store (they may "
        "be short codes or long strings like UUIDs); always read the current one from the "
        "tool, never assume a format. Names are only for the human-readable message text "
        "shown to the shopper."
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
