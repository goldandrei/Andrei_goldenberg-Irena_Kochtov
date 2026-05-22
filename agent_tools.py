from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

from data_tools import (
    load_customer_service_data,
    list_categories,
    list_intents,
    count_rows,
    show_examples,
    intent_distribution_by_category,
    get_text_samples,
)


df = load_customer_service_data()

def normalize_optional_string(value: str | None) -> str | None:
    """
    Convert LLM-style empty values into real Python None.
    """
    if value is None:
        return None

    if value.strip().lower() in {"", "none", "null"}:
        return None

    return value


class ListCategoriesInput(BaseModel):
    """Input schema for listing dataset categories."""

    pass



def list_categories_tool() -> list[str]:
    """
    Return all customer service categories that exist in the dataset.
    """
    return list_categories(df)


list_categories_agent_tool = StructuredTool.from_function(
    func=list_categories_tool,
    name="list_categories",
    description=(
        "Use this tool when the user asks which customer service categories "
        "exist in the dataset. It returns the full list of category names."
    ),
    args_schema=ListCategoriesInput,
)

class ListIntentsInput(BaseModel):
    """Input schema for listing dataset intents."""

    category: str | None = Field(
        default=None,
        description=(
            "Optional customer service category name, such as REFUND, ACCOUNT, "
            "or SHIPPING. If provided, return only intents in that category."
        ),
    )

def list_intents_tool(category: str | None = None) -> list[str]:
    """
    Return customer service intents, optionally filtered by category.
    """
    return list_intents(df, category=category)


list_intents_agent_tool = StructuredTool.from_function(
    func=list_intents_tool,
    name="list_intents",
    description=(
        "Use this tool when the user asks which customer service intents exist. "
        "It can return all intents in the dataset, or only the intents that belong "
        "to a specific category."
    ),
    args_schema=ListIntentsInput,
)

class CountRowsInput(BaseModel):
    """Input schema for counting dataset rows."""

    category: str | None = Field(
        default=None,
        description=(
            "Optional customer service category name, such as REFUND, ACCOUNT, "
            "or SHIPPING. Use this when the user asks for a count within a category."
        ),
    )

    intent: str | None = Field(
        default=None,
        description=(
            "Optional customer service intent name, such as get_refund, complaint, "
            "or track_order. Use this when the user asks for a count of a specific intent."
        ),
    )

def count_rows_tool(
    category: str | None = None,
    intent: str | None = None,
) -> int:
    """
    Count dataset rows, optionally filtered by category and/or intent.
    """
    return count_rows(df, category=category, intent=intent)


count_rows_agent_tool = StructuredTool.from_function(
    func=count_rows_tool,
    name="count_rows",
    description=(
    "Use this tool when the user asks how many dataset records match a broad "
    "category or a specific intent. "
    "Categories are broad groups such as REFUND, ORDER, or ACCOUNT. "
    "Intents are specific request types such as get_refund, track_refund, "
    "cancel_order, or complaint. "
    "If the user's wording sounds like a specific request type rather than a whole "
    "category, prefer an intent filter. If unsure, inspect intents first with list_intents."
),
    args_schema=CountRowsInput,
)

class ShowExamplesInput(BaseModel):
    """Input schema for retrieving example rows from the dataset."""

    offset: int = Field(
        default=0,
        ge=0,
        description=(
            "Starting position for examples. Use offset=0 for the first examples. "
            "For follow-up requests like 'show me 3 more', continue after the examples "
            "already shown, for example offset=3 after showing the first 3."
        ),
    )

    n: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of examples to return. Must be between 1 and 10.",
    )

    category: str | None = Field(
        default=None,
        description=(
            "Optional customer service category name, such as SHIPPING, REFUND, "
            "or FEEDBACK. Use this when the user asks for examples from a category."
        ),
    )

    intent: str | None = Field(
        default=None,
        description=(
            "Optional customer service intent name, such as get_refund, complaint, "
            "or track_order. Use this when the user asks for examples of a specific intent."
        ),
    )

def show_examples_tool(
    n: int = 3,
    category: str | None = None,
    intent: str | None = None,
    offset: int = 0,
) -> list[dict[str, str]]:
    """
    Return example customer service records, optionally filtered by category and/or intent.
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


show_examples_agent_tool = StructuredTool.from_function(
    func=show_examples_tool,
    name="show_examples",
    description=(
        "Use this tool when the user asks to see example customer service requests "
        "or sample records from the dataset. It can return examples from a category "
        "or from a specific intent. "
        "Use offset to continue from a previous result. For example, after showing "
        "3 examples, a follow-up like 'show me 3 more' should use offset=3."
    ),
    args_schema=ShowExamplesInput,
)

class IntentDistributionInput(BaseModel):
    """Input schema for intent distribution within a category."""

    category: str = Field(
        description=(
            "Customer service category name, such as ACCOUNT, REFUND, "
            "or ORDER. The tool returns the number of records for each intent "
            "inside this category."
        ),
    )

def intent_distribution_tool(category: str) -> dict[str, int]:
    """
    Return the distribution of intents inside a given customer service category.
    """
    return intent_distribution_by_category(df, category=category)


intent_distribution_agent_tool = StructuredTool.from_function(
    func=intent_distribution_tool,
    name="intent_distribution_by_category",
    description=(
        "Use this tool when the user asks for the distribution, breakdown, "
        "or counts of intents within a specific customer service category. "
        "For example: 'What is the distribution of intents in the ACCOUNT category?'"
    ),
    args_schema=IntentDistributionInput,
)

class GetTextSamplesInput(BaseModel):
    """Input schema for retrieving text samples for qualitative analysis."""

    n: int = Field(
        default=12,
        ge=1,
        le=30,
        description=(
            "Number of text samples to return for summarization or qualitative analysis. "
            "Must be between 1 and 30."
        ),
    )

    category: str | None = Field(
        default=None,
        description=(
            "Optional customer service category name, such as FEEDBACK, CANCEL, "
            "or REFUND."
        ),
    )

    intent: str | None = Field(
        default=None,
        description=(
            "Optional customer service intent name, such as complaint, cancel_order, "
            "or get_refund."
        ),
    )

def get_text_samples_tool(
    n: int = 12,
    category: str | None = None,
    intent: str | None = None,
) -> list[dict[str, str]] | dict[str, object]:
    """
    Return text samples for summarization or qualitative analysis.

    If the provided category and intent do not match any rows together,
    return a helpful diagnostic message so the agent can correct its next tool call.
    """
    normalized_category = normalize_optional_string(category)
    normalized_intent = normalize_optional_string(intent)

    samples = get_text_samples(
        df,
        n=n,
        category=normalized_category,
        intent=normalized_intent,
    )

    if samples:
        return samples

    if normalized_category is not None and normalized_intent is not None:
        categories_for_intent = (
            df[df["intent"] == normalized_intent]["category"]
            .dropna()
            .unique()
            .tolist()
        )

        intents_in_category = (
            df[df["category"] == normalized_category]["intent"]
            .dropna()
            .unique()
            .tolist()
        )

        return {
            "status": "no_samples_found_for_combined_filters",
            "message": (
                f"No samples were found for category='{normalized_category}' "
                f"and intent='{normalized_intent}' together. "
                "The category and intent may not belong together."
            ),
            "categories_for_intent": sorted(categories_for_intent),
            "intents_in_category": sorted(intents_in_category),
            "suggestion": (
                "Revise the tool call using either a compatible category-intent pair, "
                "or use only the most relevant category or intent filter."
            ),
        }

    return {
        "status": "no_samples_found",
        "message": "No matching text samples were found for the provided filters.",
        "suggestion": "Try a different valid category or intent.",
    }


get_text_samples_agent_tool = StructuredTool.from_function(
    func=get_text_samples_tool,
    name="get_text_samples",
    description=(
    "Use this tool when the user asks for a summary, qualitative analysis, "
    "or typical response pattern for a category or intent. "
    "It returns representative customer instructions and agent responses "
    "that can be summarized. "
    "If the query is about a category only, provide the category and omit the intent."
),
    args_schema=GetTextSamplesInput,
)
