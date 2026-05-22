from datasets import load_dataset
import pandas as pd


DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"


def load_customer_service_data() -> pd.DataFrame:
    """
    Load the Bitext customer service dataset and return it as a pandas DataFrame.
    """
    dataset = load_dataset(DATASET_NAME)
    return dataset["train"].to_pandas()


def list_categories(df: pd.DataFrame) -> list[str]:
    """
    Return all unique customer service categories in alphabetical order.
    """
    categories = df["category"].dropna().unique().tolist()
    return sorted(categories)

def list_intents(df: pd.DataFrame, category: str | None = None) -> list[str]:
    """
    Return all unique intents in alphabetical order.

    If a category is provided, return only intents that belong to that category.
    """
    filtered_df = df

    if category is not None:
        normalized_category = category.upper()
        filtered_df = df[df["category"] == normalized_category]

    intents = filtered_df["intent"].dropna().unique().tolist()
    return sorted(intents)

def count_rows(
    df: pd.DataFrame,
    category: str | None = None,
    intent: str | None = None,
) -> int:
    """
    Count dataset rows, optionally filtered by category and/or intent.
    """
    filtered_df = df

    if category is not None:
        normalized_category = category.upper()
        filtered_df = filtered_df[filtered_df["category"] == normalized_category]

    if intent is not None:
        normalized_intent = intent.lower()
        filtered_df = filtered_df[filtered_df["intent"] == normalized_intent]

    return len(filtered_df)

def show_examples(
    df: pd.DataFrame,
    n: int = 3,
    category: str | None = None,
    intent: str | None = None,
    offset: int = 0,
) -> list[dict[str, str]]:
    """
    Return up to n example customer instructions and responses,
    optionally filtered by category and/or intent.
    """
    filtered_df = df

    if category is not None:
        normalized_category = category.upper()
        filtered_df = filtered_df[filtered_df["category"] == normalized_category]

    if intent is not None:
        normalized_intent = intent.lower()
        filtered_df = filtered_df[filtered_df["intent"] == normalized_intent]

    examples_df = filtered_df.iloc[offset:offset + n]

    examples = []

    for _, row in examples_df.iterrows():
        examples.append(
            {
                "category": row["category"],
                "intent": row["intent"],
                "instruction": row["instruction"],
                "response": row["response"],
            }
        )

    return examples

def intent_distribution_by_category(
    df: pd.DataFrame,
    category: str,
) -> dict[str, int]:
    """
    Return the count of each intent within a given category.
    """
    normalized_category = category.upper()
    filtered_df = df[df["category"] == normalized_category]

    distribution = (
        filtered_df["intent"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return distribution

def get_text_samples(
    df: pd.DataFrame,
    n: int = 12,
    category: str | None = None,
    intent: str | None = None,
) -> list[dict[str, str]]:
    """
    Return text samples for qualitative analysis and summarization.

    If a category is provided without a specific intent, the function tries to return
    a balanced set of samples across the intents inside that category.
    """
    filtered_df = df

    if category is not None:
        normalized_category = category.upper()
        filtered_df = filtered_df[filtered_df["category"] == normalized_category]

    if intent is not None:
        normalized_intent = intent.lower()
        filtered_df = filtered_df[filtered_df["intent"] == normalized_intent]

    if filtered_df.empty:
        return []

    if category is not None and intent is None:
        unique_intents = filtered_df["intent"].nunique()
        samples_per_intent = max(1, n // unique_intents)

        samples_df = (
            filtered_df
            .groupby("intent", group_keys=False)
            .head(samples_per_intent)
            .head(n)
        )
    else:
        samples_df = filtered_df.head(n)

    samples = []

    for _, row in samples_df.iterrows():
        samples.append(
            {
                "category": row["category"],
                "intent": row["intent"],
                "instruction": row["instruction"],
                "response": row["response"],
            }
        )

    return samples
