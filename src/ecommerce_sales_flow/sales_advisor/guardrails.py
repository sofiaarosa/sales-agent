"""Validates the semantic contract of a SalesTurnOutput.

response_format only guarantees the *shape* of the model's reply parsed into
a SalesTurnOutput; it says nothing about whether the ids inside it are real,
whether the shortlist actually shrank, or whether a rejected product snuck
back in. validate_turn checks that content-level contract.

This is a plain function, not a crewai `Agent(guardrail=...)` callable: that
mechanism retries by calling the executor's synchronous path even when the
agent is driven via kickoff_async() inside a running event loop (which it
always is here, since this agent only ever runs inside a Flow) — the sync
path detects the running loop and returns an unawaited coroutine, crashing
with "'coroutine' object has no attribute 'get'". The Flow drives retries
itself instead (see main.py's _kickoff_validated_turn), calling
kickoff_async() fresh each attempt, which never hits that bug.
"""

from __future__ import annotations

from ecommerce_sales_flow.sales_advisor.catalog import Catalog
from ecommerce_sales_flow.sales_advisor.schemas import SalesTurnOutput


def validate_turn(
    data: SalesTurnOutput,
    *,
    catalog: Catalog,
    candidate_cap: int,
    previous_candidate_labels: list[str],
    rejected_product_labels: list[str],
) -> tuple[bool, str]:
    valid_labels = catalog.known_labels
    previous_set = {str(i) for i in previous_candidate_labels}
    rejected_set = {str(i) for i in rejected_product_labels}

    touched_labels = {
        str(i) for i in data.updated_candidate_labels + data.recommended_product_labels
    }
    unknown = touched_labels - valid_labels
    if unknown:
        return False, (
            f"Unknown product label(s) {sorted(unknown)} — these are not labels this "
            "conversation has ever returned from product_catalog_query. You most likely used "
            "a product NAME, or made up a label, instead of copying the 'id=<value>' from a "
            "tool result line. Use that exact value in updated_candidate_labels/"
            "recommended_product_labels, never the 'name=' value."
        )

    if len(data.updated_candidate_labels) > candidate_cap:
        return False, (
            f"updated_candidate_labels has {len(data.updated_candidate_labels)} entries; "
            f"the shortlist cap is {candidate_cap}. Narrow it further."
        )

    if previous_set and not set(data.updated_candidate_labels) <= previous_set:
        return False, (
            "updated_candidate_labels must only contain labels from the previous shortlist "
            f"({sorted(previous_set)}) — the shortlist can only shrink, never grow."
        )

    recommended_set = {str(i) for i in data.recommended_product_labels}
    if rejected_set and (recommended_set & rejected_set):
        return False, (
            f"Product label(s) {sorted(recommended_set & rejected_set)} were already rejected "
            "by the shopper this conversation — do not recommend them again."
        )

    if data.is_final and not data.recommended_product_labels:
        return False, (
            "is_final is true but recommended_product_labels is empty — include at least one "
            "product label you are recommending."
        )

    return True, ""
