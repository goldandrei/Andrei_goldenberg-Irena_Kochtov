from typing import Any

from fastmcp import FastMCP

from data_tools import (
    load_customer_service_data,
    list_categories,
    list_intents,
    count_rows,
    show_examples,
    intent_distribution_by_category,
)


mcp = FastMCP("Customer Service Dataset MCP Server")

df = load_customer_service_data()


def normalize_optional_string(value: str | None) -> str | None:
    """
    Convert empty or LLM-style null strings into real Python None.
    """
    if value is None:
        return None

    cleaned = value.strip()

    if cleaned.lower() in {"", "none", "null"}:
        return None

    return cleaned


@mcp.tool
def get_categories() -> list[str]:
    """
    Return all customer service categories available in the Bitext dataset.
    """
    return list_categories(df)


@mcp.tool
def get_intents(category: str | None = None) -> list[str]:
    """
    Return all customer service intents.

    If category is provided, return only intents that belong to that category.
    Example category values: REFUND, ORDER, ACCOUNT, SHIPPING.
    """
    normalized_category = normalize_optional_string(category)
    return list_intents(df, category=normalized_category)


@mcp.tool
def get_record_count(
    category: str | None = None,
    intent: str | None = None,
) -> int:
    """
    Count dataset records filtered by category and/or intent.

    Use category for broad groups like REFUND, ORDER, ACCOUNT.
    Use intent for specific request types like get_refund, complaint, cancel_order.
    """
    normalized_category = normalize_optional_string(category)
    normalized_intent = normalize_optional_string(intent)

    return count_rows(
        df,
        category=normalized_category,
        intent=normalized_intent,
    )


@mcp.tool
def get_examples(
    n: int = 3,
    category: str | None = None,
    intent: str | None = None,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """
    Return example customer service records from the dataset.

    Use n to control the number of examples.
    Use offset for pagination or follow-up requests like "show me 3 more".
    Filter by category, intent, or both.
    """
    normalized_category = normalize_optional_string(category)
    normalized_intent = normalize_optional_string(intent)

    return show_examples(
        df,
        n=n,
        category=normalized_category,
        intent=normalized_intent,
        offset=offset,
    )


@mcp.tool
def get_intent_distribution(category: str) -> dict[str, int]:
    """
    Return the distribution of intents inside a customer service category.

    Example: category='ACCOUNT' returns counts for create_account,
    delete_account, recover_password, and related intents.
    """
    return intent_distribution_by_category(df, category=category)


if __name__ == "__main__":
    mcp.run()