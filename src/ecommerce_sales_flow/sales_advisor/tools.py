"""Tool the sales advisor uses to browse and narrow the product catalog."""

from __future__ import annotations

from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from ecommerce_sales_flow.sales_advisor.catalog import Catalog
from ecommerce_sales_flow.sales_advisor.schemas import FilterCondition


class CatalogQueryInput(BaseModel):
    """Input for CatalogQueryTool."""

    conditions: list[FilterCondition] = Field(
        default_factory=list,
        description="Column-level filters to apply, e.g. {column: 'scent_family', operator: 'equals', value: 'citrus'}",
    )
    restrict_to_ids: list[str] | None = Field(
        default=None,
        description=(
            "Pass the current shortlist of product ids to narrow within it. "
            "Omit this ONLY on the very first query of a round, when no shortlist exists yet."
        ),
    )
    sort_by: str | None = Field(
        default=None, description="A numeric or categorical column to sort results by"
    )
    descending: bool = Field(default=True, description="Sort highest/last first when true")
    limit: int = Field(default=8, description="Maximum number of products to return")


class CatalogQueryTool(BaseTool):
    """Filter and sort the store's product catalog by any of its columns."""

    name: str = "product_catalog_query"
    description: str = (
        "Search the store's product catalog. Filter by any column listed in the catalog "
        "manifest using 'equals', 'contains', 'gte', 'lte', or 'in' conditions, optionally "
        "sort, and cap the number of results with 'limit'. Pass 'restrict_to_ids' with your "
        "current shortlist to narrow within it; omit it only for your very first query."
    )
    args_schema: Type[BaseModel] = CatalogQueryInput
    catalog: Catalog

    def _run(
        self,
        conditions: list[dict] | None = None,
        restrict_to_ids: list[str] | None = None,
        sort_by: str | None = None,
        descending: bool = True,
        limit: int = 8,
    ) -> str:
        # BaseTool.run() validates conditions against CatalogQueryInput and then
        # calls .model_dump() on the whole validated payload before invoking
        # _run(), which flattens nested FilterCondition models to plain dicts.
        # So `conditions` here is already list[dict] — never FilterCondition
        # instances — matching what Catalog.query() expects directly.
        results = self.catalog.query(
            conditions=conditions,
            restrict_to_ids=restrict_to_ids,
            sort_by=sort_by,
            descending=descending,
            limit=limit,
        )
        if not results:
            return "No products matched. Try loosening a condition or removing restrict_to_ids."
        return "\n".join(_format_product(p, self.catalog.id_column) for p in results)


def _format_product(product: dict, id_column: str) -> str:
    parts = [f"id={product[id_column]}"]
    for key, value in product.items():
        if key == id_column:
            continue
        parts.append(f"{key}={value}")
    return "- " + " | ".join(parts)
