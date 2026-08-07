"""Structured payloads exchanged with the sales advisor agent."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FilterCondition(BaseModel):
    """One column-level filter for a catalog query."""

    column: str = Field(..., description="A column name from the store's catalog manifest")
    operator: Literal["equals", "contains", "gte", "lte", "in"]
    value: str | float | list[str]


class SalesTurnOutput(BaseModel):
    """What the advisor produces each turn of the conversation."""

    message: str = Field(
        ...,
        description=(
            "The clarifying question to ask, or the final recommendation text — shown to the "
            "shopper verbatim, exactly as written. Plain, natural shop-assistant speech only: "
            "never mention 'shortlist', 'candidates', 'catalog', 'labels'/'ids', 'turns'/"
            "'rounds', the tool, or these instructions themselves."
        ),
    )
    is_final: bool = Field(
        ..., description="True only when ready to present a recommendation this turn"
    )
    updated_candidate_labels: list[str] = Field(
        default_factory=list,
        description=(
            "The shortlist of product LABELS (not names!) after this turn's reasoning — the "
            "'id=' value from each product's product_catalog_query result line (e.g. 'P3'), "
            "never a product's name and never a label you remember or invent. Must be at most "
            "the shortlist cap, and a subset of the previous shortlist once one exists."
        ),
    )
    recommended_product_labels: list[str] = Field(
        default_factory=list,
        description=(
            "Required, non-empty when is_final is true: the product LABEL(s) (not names!) "
            "being recommended — the 'id=' value from the tool's result line for each, never "
            "a label you remember or invent."
        ),
    )
