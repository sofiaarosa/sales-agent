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
        ..., description="The clarifying question to ask, or the final recommendation text"
    )
    is_final: bool = Field(
        ..., description="True only when ready to present a recommendation this turn"
    )
    updated_candidate_ids: list[str] = Field(
        default_factory=list,
        description=(
            "The shortlist of product IDS (not names!) after this turn's reasoning — copied "
            "verbatim from the 'id=' values returned by the product_catalog_query tool THIS "
            "turn, never a product's name and never an id you remember or invent. Ids come "
            "from the store's database and their format is not fixed (may be short codes or "
            "long strings like UUIDs) — always take the exact current value from the tool "
            "output, never assume a pattern. Must be at most the shortlist cap, and a subset "
            "of the previous shortlist once one exists."
        ),
    )
    recommended_product_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Required, non-empty when is_final is true: the product ID(s) (not names!) being "
            "recommended — copied verbatim from the 'id=' values returned by the tool this "
            "conversation, never an id you remember or invent regardless of its format."
        ),
    )
