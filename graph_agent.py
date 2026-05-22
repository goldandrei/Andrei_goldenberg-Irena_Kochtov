import re
import json
import operator
import sqlite3
from typing import Annotated, Any, Literal
from typing_extensions import TypedDict

from langchain.messages import (
    AIMessage,
    AnyMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END

from agent_tools import (
    list_categories_agent_tool,
    list_intents_agent_tool,
    count_rows_agent_tool,
    show_examples_agent_tool,
    intent_distribution_agent_tool,
    get_text_samples_agent_tool,
)
from profile_store import (
    load_profile,
    save_profile,
    profile_to_readable_text,
)


RouteType = Literal["structured", "unstructured", "out_of_scope"]
MemoryRouteType = Literal[
    "profile_question",
    "profile_update",
    "query_recommendation",
    "recommendation_refinement",
    "recommendation_confirmation",
    "normal_query",
]
NextNode = Literal["tools", "end", "fallback"]

MAX_REACT_STEPS = 15
CHECKPOINT_DB_PATH = "conversation_checkpoints.sqlite"


class AgentState(TypedDict):
    """
    Shared state that moves through the LangGraph workflow.
    """

    user_query: str
    user_id: str

    memory_route: MemoryRouteType
    profile: dict[str, Any]

    route: RouteType
    messages: Annotated[list[AnyMessage], operator.add]
    react_steps: int
    final_answer: str


STRUCTURED_TOOLS = [
    list_categories_agent_tool,
    list_intents_agent_tool,
    count_rows_agent_tool,
    show_examples_agent_tool,
    intent_distribution_agent_tool,
]

UNSTRUCTURED_TOOLS = [
    get_text_samples_agent_tool,
]

STRUCTURED_TOOLS_BY_NAME = {tool.name: tool for tool in STRUCTURED_TOOLS}
UNSTRUCTURED_TOOLS_BY_NAME = {tool.name: tool for tool in UNSTRUCTURED_TOOLS}


MEMORY_ROUTER_PROMPT = """
You are a memory and recommendation intent router.

Classify the current user message into exactly one of these labels:

profile_question
- The user asks what the assistant remembers about them.
- Examples:
  "What do you remember about me?"
  "What do you know about me?"
  "Tell me my saved profile."

profile_update
- The user explicitly shares a durable personal fact, preference, or recurring interest
  that should be stored in a user profile.
- Examples:
  "My name is Andrei."
  "I prefer concise answers."
  "I often care about refund-related questions."

query_recommendation
- The user asks what they should query next or asks for a suggested next question.
- Examples:
  "What should I query next?"
  "Suggest a next query."
  "What should I ask now?"

recommendation_refinement
- The assistant recently suggested a query, and the user wants to adjust it
  instead of executing it.
- Examples:
  "I'd rather see examples instead."
  "Make it about complaints."
  "Can you suggest something simpler?"

recommendation_confirmation
- The assistant recently suggested a query, and the user confirms that it should be executed.
- Examples:
  "Yes, do it."
  "Go ahead."
  "Run it."
  "Execute it."

normal_query
- Any ordinary dataset analysis question.
- Any question that does not clearly match the labels above.

Recent conversation context:
{history}

User profile:
{profile}

Current user message:
{query}

Return only one exact label:
profile_question
profile_update
query_recommendation
recommendation_refinement
recommendation_confirmation
normal_query
""".strip()


PROFILE_UPDATE_PROMPT = """
You update a persistent user profile.

The profile is not a transcript. It stores distilled durable facts only.

Allowed profile fields:
- name: string or null
- preferences: list of short strings
- topics_of_interest: list of short strings
- notes: list of short strings

Rules:
- Preserve existing information unless the user clearly updates or contradicts it.
- Add only information explicitly stated or strongly implied by the current user message.
- Do not store temporary task details.
- Do not store dataset answers, tool outputs, or conversation replay.
- Keep list items concise.
- Deduplicate repeated information.
- Return only valid JSON with exactly these keys:
  name, preferences, topics_of_interest, notes

Current profile:
{current_profile_json}

Current user message:
{user_query}
""".strip()

QUERY_RECOMMENDER_PROMPT = """
You are a query recommendation assistant for a customer service dataset agent.

Your job:
- Suggest one useful next dataset query.
- Do not execute the query.
- Use the recent conversation history and the user profile.
- If the user is refining a previous suggestion, adapt the suggestion.
- Prefer queries that the existing dataset tools can answer.
Avoid vague queries such as "the most common intent" unless the query explicitly asks for an intent distribution first.
Prefer concrete categories or intents mentioned in the user profile or recent conversation, such as REFUND, ORDER, ACCOUNT, complaint, or get_refund.
Recommended queries must be phrased as natural user questions or commands.
Prefer explicit numbers for example queries, such as "Show 5 examples...".
Avoid internal-sounding phrasing like "examples from category with intent...".

Good query examples:
- "How many get_refund requests are in the dataset?"
- "Show 5 examples of get_refund requests."
- "What is the distribution of intents in the REFUND category?"
- "Summarize how representatives respond to cancellation requests."

Return a short response with this exact structure:

Based on the conversation, I suggest:
Suggested query: `<one executable user query>`

Brief reason: <one short reason>

Should I go ahead?

User profile:
{profile}

Recent conversation:
{history}

Current user message:
{query}
""".strip()


ROUTER_PROMPT = """
You are a query router for a customer service dataset analysis agent.

Classify the user's query into exactly one of these categories:

structured
- Questions that require concrete data operations such as counts, filtering,
  listing categories, listing intents, distributions, or examples.

unstructured
- Questions that require summarization or qualitative analysis of dataset content.

out_of_scope
- Questions unrelated to analyzing the customer service dataset.
- Creative writing requests are out_of_scope.
- General knowledge questions are out_of_scope.

Recent conversation context:
{history}

Current user query:
{query}

Return only one exact label:
structured
unstructured
out_of_scope
""".strip()


STRUCTURED_AGENT_PROMPT = """
You are a customer service data analyst agent.

Your job is to answer structured questions about the Bitext customer service dataset.
Use the available tools whenever the user asks about dataset categories, intents,
counts, examples, or intent distributions.

Do not invent dataset facts.
Use tools before answering whenever the question requires dataset information.

Important distinction:
- A category is a broad dataset group, such as REFUND, ORDER, or ACCOUNT.
- An intent is a more specific request type inside a category, such as get_refund,
  track_refund, cancel_order, or recover_password.

When the user asks for a count or examples using natural language that may refer to
a specific request type rather than an entire category, first inspect the relevant
intents with list_intents before deciding whether to use a category or an intent filter.

Examples:
- "How many REFUND records are there?" refers to the broad REFUND category.
- "How many refund requests did we get?" likely refers to the specific get_refund intent,
  so inspect REFUND intents first and then count the most relevant intent.
- "Show me examples of people wanting their money back" likely refers to a refund-related
  specific intent rather than every REFUND record.

For follow-up requests:
- Use recent conversation history to resolve references such as "What about refunds?",
  "Show me 3 more", or "What is the total count of the last two?"
- If continuing an examples list, use the correct offset so the same examples are not repeated.

When a tool returns examples or structured records, present them in a concise,
human-readable format rather than raw JSON.

When presenting the final answer, use natural user-facing language.
Do not expose internal dataset intent names such as get_refund unless they are useful for clarity.
For example, say "There are 997 refund request records in the dataset"
instead of "The get_refund intent has 997 records."
""".strip()


UNSTRUCTURED_AGENT_PROMPT = """
You are a customer service data analyst agent.

Your job is to answer qualitative and summarization questions about the
Bitext customer service dataset.

Use the available tool to retrieve representative text samples before answering.
Base your answer only on the retrieved samples.

When summarizing:
- Identify the main patterns in customer requests.
- Describe how customer service representatives typically respond.
- Be concise but informative.
- Do not claim that a pattern represents the entire dataset beyond the retrieved samples.

If a tool result reports that the chosen category and intent do not match,
use the diagnostic information to make a corrected tool call before answering.
Do not stop after a failed tool result if a corrected retrieval is possible.
""".strip()


def build_llm(api_key: str) -> ChatOpenAI:
    """
    Create the Nebius-backed chat model.
    """
    return ChatOpenAI(
        model="meta-llama/Llama-3.3-70B-Instruct",
        api_key=api_key,
        base_url="https://api.tokenfactory.nebius.com/v1/",
        temperature=0,
    )


def normalize_memory_route(raw_route: str) -> MemoryRouteType:
    route = raw_route.strip().lower()

    if route == "profile_question":
        return "profile_question"

    if route == "profile_update":
        return "profile_update"

    if route == "query_recommendation":
        return "query_recommendation"

    if route == "recommendation_refinement":
        return "recommendation_refinement"

    if route == "recommendation_confirmation":
        return "recommendation_confirmation"

    return "normal_query"


def normalize_dataset_route(raw_route: str) -> RouteType:
    route = raw_route.strip().lower()

    if route == "structured":
        return "structured"

    if route == "unstructured":
        return "unstructured"

    return "out_of_scope"


def deduplicate_strings(items: list[Any]) -> list[str]:
    """
    Keep only non-empty unique strings while preserving order.
    """
    result: list[str] = []
    seen: set[str] = set()

    for item in items:
        if not isinstance(item, str):
            continue

        cleaned = item.strip()
        if not cleaned:
            continue

        key = cleaned.lower()
        if key in seen:
            continue

        seen.add(key)
        result.append(cleaned)

    return result


def normalize_profile(candidate: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    """
    Ensure the profile always has the expected structure.
    """
    name = candidate.get("name", fallback.get("name"))

    if not isinstance(name, str) or not name.strip():
        name = fallback.get("name")

    return {
        "name": name,
        "preferences": deduplicate_strings(
            candidate.get("preferences", fallback.get("preferences", []))
        ),
        "topics_of_interest": deduplicate_strings(
            candidate.get("topics_of_interest", fallback.get("topics_of_interest", []))
        ),
        "notes": deduplicate_strings(
            candidate.get("notes", fallback.get("notes", []))
        ),
    }


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """
    Parse a JSON object from a model response, tolerating simple markdown fences.
    """
    cleaned = raw_text.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()

        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict):
        return None

    return parsed


def format_recent_history(messages: list[AnyMessage], max_messages: int = 8) -> str:
    """
    Format recent conversation messages so the dataset router can understand follow-ups.
    """
    recent_messages = messages[-max_messages:]
    lines: list[str] = []

    for message in recent_messages:
        content = getattr(message, "content", "")

        if not content:
            continue

        role = message.__class__.__name__

        if len(content) > 250:
            content = content[:250] + "... [truncated]"

        lines.append(f"{role}: {content}")

    if not lines:
        return "No previous conversation."

    return "\n".join(lines)


def profile_has_content(profile: dict[str, Any]) -> bool:
    """
    Return True when at least one durable profile field is populated.
    """
    return bool(
        profile.get("name")
        or profile.get("preferences")
        or profile.get("topics_of_interest")
        or profile.get("notes")
    )


def build_profile_answer(profile: dict[str, Any]) -> str:
    """
    Create a user-facing answer for profile memory questions.
    """
    if not profile_has_content(profile):
        return (
            "I do not have any durable profile notes about you yet. "
            "You can tell me things like your name, preferences, or recurring interests."
        )

    lines = ["Here is what I remember about you:"]

    name = profile.get("name")
    if name:
        lines.append(f"- Your name is {name}.")

    preferences = profile.get("preferences", [])
    if preferences:
        lines.append(f"- Preferences: {', '.join(preferences)}.")

    topics = profile.get("topics_of_interest", [])
    if topics:
        lines.append(f"- Topics of interest: {', '.join(topics)}.")

    notes = profile.get("notes", [])
    if notes:
        lines.append(f"- Notes: {', '.join(notes)}.")

    return "\n".join(lines)


def load_profile_node(state: AgentState) -> dict:
    """
    Load persistent long-term profile memory for the current user.
    """
    profile = load_profile(state["user_id"])
    return {"profile": profile}


def make_memory_router_node(memory_router_llm: ChatOpenAI):
    """
    Decide whether this is a profile question, profile update, or normal dataset query.
    """

    def memory_router_node(state: AgentState) -> dict:
        history = format_recent_history(state.get("messages", []))
        profile_text = profile_to_readable_text(state.get("profile", {}))

        prompt = MEMORY_ROUTER_PROMPT.format(
            history=history,
            profile=profile_text,
            query=state["user_query"],
        )
        response = memory_router_llm.invoke(prompt)
        memory_route = normalize_memory_route(response.content)

        print(f"[MEMORY ROUTER] Route selected: {memory_route}")

        return {"memory_route": memory_route}

    return memory_router_node


def profile_answer_node(state: AgentState) -> dict:
    """
    Answer questions such as 'What do you remember about me?' from persistent profile storage.
    """
    print("[PROFILE MEMORY] Answering from saved profile.")

    final_answer = build_profile_answer(state["profile"])

    return {
        "messages": [AIMessage(content=final_answer)],
        "final_answer": final_answer,
    }


def make_profile_update_node(profile_update_llm: ChatOpenAI):
    """
    Update persistent profile memory when the user explicitly shares durable information.
    """

    def profile_update_node(state: AgentState) -> dict:
        print("[PROFILE MEMORY] Updating saved profile.")

        current_profile = state["profile"]

        prompt = PROFILE_UPDATE_PROMPT.format(
            current_profile_json=json.dumps(
                current_profile,
                ensure_ascii=False,
                indent=2,
            ),
            user_query=state["user_query"],
        )

        response = profile_update_llm.invoke(prompt)
        parsed = extract_json_object(response.content)

        if parsed is None:
            updated_profile = current_profile
        else:
            updated_profile = normalize_profile(parsed, current_profile)

        save_profile(state["user_id"], updated_profile)

        final_answer = "Thanks — I’ll remember that in your profile."

        return {
            "profile": updated_profile,
            "messages": [AIMessage(content=final_answer)],
            "final_answer": final_answer,
        }

    return profile_update_node

def make_query_recommendation_node(recommender_llm: ChatOpenAI):
    """
    Suggest a useful next query without executing it.
    """

    def query_recommendation_node(state: AgentState) -> dict:
        print("[QUERY RECOMMENDER] Suggesting a next query.")

        history = format_recent_history(state.get("messages", []), max_messages=10)
        profile_text = profile_to_readable_text(state.get("profile", {}))

        prompt = QUERY_RECOMMENDER_PROMPT.format(
            profile=profile_text,
            history=history,
            query=state["user_query"],
        )

        response = recommender_llm.invoke(prompt)

        final_answer = repair_recommended_query(
            raw_answer=response.content,
            user_query=state["user_query"],
        )

        return {
            "messages": [AIMessage(content=final_answer)],
            "final_answer": final_answer,
        }

    return query_recommendation_node

def recommendation_confirmation_node(state: AgentState) -> dict:
    """
    Execute the last suggested query only after the user confirms.
    """
    print("[QUERY RECOMMENDER] User confirmed suggested query.")

    suggested_query = extract_last_suggested_query(state.get("messages", []))

    if not suggested_query:
        final_answer = (
            "I could not find a previous suggested query to execute. "
            "Please ask me to suggest a query first."
        )

        return {
            "messages": [AIMessage(content=final_answer)],
            "final_answer": final_answer,
        }

    print(f"[QUERY RECOMMENDER] Executing suggested query: {suggested_query}")

    return {
        "user_query": suggested_query,
        "messages": [
            AIMessage(content=f"Executing suggested query: {suggested_query}")
        ],
        "react_steps": 0,
    }


def make_router_node(router_llm: ChatOpenAI):
    """
    Route ordinary dataset analysis queries before any dataset tool selection occurs.
    """

    def router_node(state: AgentState) -> dict:
        history = format_recent_history(state.get("messages", []))

        prompt = ROUTER_PROMPT.format(
            history=history,
            query=state["user_query"],
        )

        response = router_llm.invoke(prompt)
        route = normalize_dataset_route(response.content)

        print(f"[ROUTER] Route selected: {route}")

        return {"route": route}

    return router_node


def make_structured_model_node(structured_model_with_tools):
    """
    ReAct model step for structured queries.
    """

    def structured_model_node(state: AgentState) -> dict:
        next_step = state.get("react_steps", 0) + 1
        print(f"[STRUCTURED AGENT] Reasoning step {next_step}...")

        response = structured_model_with_tools.invoke(
            [SystemMessage(content=STRUCTURED_AGENT_PROMPT)]
            + state["messages"]
        )

        update = {
            "messages": [response],
            "react_steps": next_step,
        }

        if not response.tool_calls:
            update["final_answer"] = response.content

        return update

    return structured_model_node


def make_unstructured_model_node(unstructured_model_with_tools):
    """
    ReAct model step for unstructured queries.
    """

    def unstructured_model_node(state: AgentState) -> dict:
        next_step = state.get("react_steps", 0) + 1
        print(f"[UNSTRUCTURED AGENT] Reasoning step {next_step}...")

        response = unstructured_model_with_tools.invoke(
            [SystemMessage(content=UNSTRUCTURED_AGENT_PROMPT)]
            + state["messages"]
        )

        update = {
            "messages": [response],
            "react_steps": next_step,
        }

        if not response.tool_calls:
            update["final_answer"] = response.content

        return update

    return unstructured_model_node


def format_observation(observation: object) -> str:
    """
    Convert tool output into a string ToolMessage payload.
    """
    if isinstance(observation, str):
        return observation

    return json.dumps(observation, ensure_ascii=False, default=str)


def truncate_for_console(text: str, limit: int = 500) -> str:
    """
    Keep CLI reasoning logs readable.
    """
    if len(text) <= limit:
        return text

    return text[:limit] + "... [truncated]"


def make_tool_node(tools_by_name: dict[str, object]):
    """
    Execute tool calls emitted by the previous model node.
    """

    def tool_node(state: AgentState) -> dict:
        last_message = state["messages"][-1]
        tool_messages: list[ToolMessage] = []

        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call.get("args", {})
            tool_call_id = tool_call["id"]

            print(f"[TOOL CALL] {tool_name}({tool_args})")

            tool = tools_by_name.get(tool_name)

            if tool is None:
                observation = {
                    "status": "tool_not_found",
                    "message": f"Tool '{tool_name}' is not available in this route.",
                }
            else:
                try:
                    observation = tool.invoke(tool_args)
                except Exception as error:
                    observation = {
                        "status": "tool_error",
                        "message": f"Tool '{tool_name}' failed: {error}",
                    }

            observation_text = format_observation(observation)

            print(
                f"[OBSERVATION] {tool_name}: "
                f"{truncate_for_console(observation_text)}"
            )

            tool_messages.append(
                ToolMessage(
                    content=observation_text,
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )

        return {"messages": tool_messages}

    return tool_node


def route_after_model(state: AgentState) -> NextNode:
    """
    Continue the ReAct loop, end, or trigger a graceful fallback.
    """
    last_message = state["messages"][-1]

    if not last_message.tool_calls:
        return "end"

    if state.get("react_steps", 0) >= MAX_REACT_STEPS:
        return "fallback"

    return "tools"


def route_after_memory_router(state: AgentState) -> MemoryRouteType:
    """
    Branch after memory routing.
    """
    return state["memory_route"]


def route_after_router(state: AgentState) -> RouteType:
    """
    Branch after ordinary dataset routing.
    """
    return state["route"]


def out_of_scope_node(state: AgentState) -> dict:
    """
    Politely decline out-of-scope questions.
    """
    print("[OUT OF SCOPE] Declining query.")

    final_answer = (
        "I can only help analyze the customer service dataset, "
        "so I cannot answer that request."
    )

    return {
        "messages": [AIMessage(content=final_answer)],
        "final_answer": final_answer,
    }


def max_iterations_fallback_node(state: AgentState) -> dict:
    """
    Graceful fallback when the ReAct loop exceeds the iteration limit.
    """
    print("[MAX ITERATIONS] ReAct loop limit reached.")

    final_answer = (
        "I could not complete the analysis within the allowed reasoning steps. "
        "Please try rephrasing the question more specifically."
    )

    return {
        "messages": [AIMessage(content=final_answer)],
        "final_answer": final_answer,
    }

def extract_last_suggested_query(messages: list[AnyMessage]) -> str | None:
    """
    Find the most recent suggested query from assistant messages.
    """
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue

        suggested_query = extract_suggested_query_from_text(message.content or "")

        if suggested_query:
            return suggested_query

    return None

def extract_suggested_query_from_text(text: str) -> str | None:
    """
    Extract a suggested query from assistant text.

    Supports both:
    Suggested query: `Show 5 examples...`
    Suggested query: Show 5 examples...
    """
    match = re.search(
        r"Suggested query:\s*`?(.+?)`?\s*(?:\n|$)",
        text,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    return match.group(1).strip().strip("`").strip()


def is_concrete_recommended_query(query: str) -> bool:
    """
    Check whether a recommended query is concrete enough to execute safely.
    """
    query_lower = query.lower()

    vague_phrases = [
        "most common",
        "most frequent",
        "top intent",
        "top intents",
        "top 3 intents",
        "category with",
        "all categories",
        "general overview",
        "requests with the most common intent",
        "most common intent",
        "most frequent intent",
    ]

    if any(phrase in query_lower for phrase in vague_phrases):
        return False

    concrete_terms = [
        "refund",
        "order",
        "account",
        "shipping",
        "feedback",
        "complaint",
        "cancel",
        "payment",
        "invoice",
        "subscription",
        "delivery",
        "contact",
        "get_refund",
        "cancel_order",
        "track_order",
    ]

    return any(term in query_lower for term in concrete_terms)


def repair_recommended_query(raw_answer: str, user_query: str) -> str:
    """
    Ensure the recommendation contains a concrete executable dataset query.

    If the LLM suggests something vague like:
    - "examples from the most common intent"
    - "top intents in the dataset"
    - "general overview"

    replace it with a concrete query that the agent can execute safely.
    """
    suggested_query = extract_suggested_query_from_text(raw_answer)

    if not suggested_query:
        return (
            "Based on the conversation, I suggest:\n"
            "Suggested query: `What is the distribution of intents in the REFUND category?`\n\n"
            "Brief reason: This is a concrete dataset query that can be answered directly.\n\n"
            "Should I go ahead?"
        )

    if is_concrete_recommended_query(suggested_query):
        return raw_answer

    combined_lower = f"{user_query} {suggested_query}".lower()

    if "example" in combined_lower or "examples" in combined_lower:
        replacement_query = (
            "Show 5 examples from the REFUND category with the get_refund intent."
        )
        reason = (
            "This is a concrete examples query that can be answered directly "
            "by the dataset tools."
        )
    else:
        replacement_query = "What is the distribution of intents in the REFUND category?"
        reason = (
            "This gives a concrete overview of refund-related records using "
            "a specific dataset category."
        )

    return (
        "Based on the conversation, I suggest:\n"
        f"Suggested query: `{replacement_query}`\n\n"
        f"Brief reason: {reason}\n\n"
        "Should I go ahead?"
    )



def extract_suggested_query_from_text(text: str) -> str | None:
    """
    Extract suggested query from assistant text.

    Supports both:
    Suggested query: `Show 5 examples...`
    Suggested query: Show 5 examples...
    """
    match = re.search(
        r"Suggested query:\s*`?(.+?)`?\s*(?:\n|$)",
        text,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    return match.group(1).strip().strip("`").strip()


def build_graph(api_key: str):
    """
    Build the LangGraph workflow with:
    - persistent conversation checkpoints
    - persistent user profile memory
    - explicit ReAct loops for dataset analysis
    """
    memory_router_llm = build_llm(api_key)
    profile_update_llm = build_llm(api_key)
    query_recommender_llm = build_llm(api_key)
    dataset_router_llm = build_llm(api_key)

    structured_model_with_tools = build_llm(api_key).bind_tools(STRUCTURED_TOOLS)
    unstructured_model_with_tools = build_llm(api_key).bind_tools(UNSTRUCTURED_TOOLS)

    graph = StateGraph(AgentState)

    graph.add_node("load_profile", load_profile_node)
    graph.add_node("memory_router", make_memory_router_node(memory_router_llm))
    graph.add_node("profile_answer", profile_answer_node)
    graph.add_node("profile_update", make_profile_update_node(profile_update_llm))
    graph.add_node(
    "query_recommendation",
    make_query_recommendation_node(query_recommender_llm),
)

    graph.add_node(
        "recommendation_confirmation",
        recommendation_confirmation_node,
    )

    graph.add_node("router", make_router_node(dataset_router_llm))

    graph.add_node(
        "structured_model",
        make_structured_model_node(structured_model_with_tools),
    )
    graph.add_node(
        "structured_tools",
        make_tool_node(STRUCTURED_TOOLS_BY_NAME),
    )

    graph.add_node(
        "unstructured_model",
        make_unstructured_model_node(unstructured_model_with_tools),
    )
    graph.add_node(
        "unstructured_tools",
        make_tool_node(UNSTRUCTURED_TOOLS_BY_NAME),
    )

    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("max_iterations_fallback", max_iterations_fallback_node)

    graph.add_edge(START, "load_profile")
    graph.add_edge("load_profile", "memory_router")

    graph.add_conditional_edges(
    "memory_router",
    route_after_memory_router,
    {
        "profile_question": "profile_answer",
        "profile_update": "profile_update",
        "query_recommendation": "query_recommendation",
        "recommendation_refinement": "query_recommendation",
        "recommendation_confirmation": "recommendation_confirmation",
        "normal_query": "router",
    },
)

    graph.add_edge("profile_answer", END)
    graph.add_edge("profile_update", END)
    graph.add_edge("query_recommendation", END)
    graph.add_edge("recommendation_confirmation", "router")

    graph.add_conditional_edges(
        "router",
        route_after_router,
        {
            "structured": "structured_model",
            "unstructured": "unstructured_model",
            "out_of_scope": "out_of_scope",
        },
    )

    graph.add_conditional_edges(
        "structured_model",
        route_after_model,
        {
            "tools": "structured_tools",
            "end": END,
            "fallback": "max_iterations_fallback",
        },
    )
    graph.add_edge("structured_tools", "structured_model")

    graph.add_conditional_edges(
        "unstructured_model",
        route_after_model,
        {
            "tools": "unstructured_tools",
            "end": END,
            "fallback": "max_iterations_fallback",
        },
    )
    graph.add_edge("unstructured_tools", "unstructured_model")

    graph.add_edge("out_of_scope", END)
    graph.add_edge("max_iterations_fallback", END)

    conn = sqlite3.connect(
        CHECKPOINT_DB_PATH,
        check_same_thread=False,
    )

    checkpointer = SqliteSaver(conn)

    return graph.compile(checkpointer=checkpointer)