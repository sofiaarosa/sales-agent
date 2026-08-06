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
    previous_candidate_ids: list[str],
    rejected_product_ids: list[str],
) -> tuple[bool, str]:
    valid_ids = catalog.all_ids
    previous_set = {str(i) for i in previous_candidate_ids}
    rejected_set = {str(i) for i in rejected_product_ids}

    touched_ids = {str(i) for i in data.updated_candidate_ids + data.recommended_product_ids}
    unknown = touched_ids - valid_ids
    if unknown:
        return False, (
            f"Unknown product id(s) {sorted(unknown)} — these are not valid catalog ids. "
            "You most likely used a product NAME instead of its id. Every "
            "product_catalog_query result line starts with 'id=<value>' — use that exact "
            "value in updated_candidate_ids/recommended_product_ids, never the 'name=' value."
        )

    if len(data.updated_candidate_ids) > candidate_cap:
        return False, (
            f"updated_candidate_ids has {len(data.updated_candidate_ids)} entries; "
            f"the shortlist cap is {candidate_cap}. Narrow it further."
        )

    if previous_set and not set(data.updated_candidate_ids) <= previous_set:
        return False, (
            "updated_candidate_ids must only contain ids from the previous shortlist "
            f"({sorted(previous_set)}) — the shortlist can only shrink, never grow."
        )

    recommended_set = {str(i) for i in data.recommended_product_ids}
    if rejected_set and (recommended_set & rejected_set):
        return False, (
            f"Product id(s) {sorted(recommended_set & rejected_set)} were already rejected "
            "by the shopper this conversation — do not recommend them again."
        )

    if data.is_final and not data.recommended_product_ids:
        return False, (
            "is_final is true but recommended_product_ids is empty — include at least one "
            "product id you are recommending."
        )

    return True, ""
