import argparse
from getpass import getpass

from graph_agent import build_graph
from langchain.messages import HumanMessage


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Customer Service Data Analyst Agent"
    )
    parser.add_argument(
        "--session",
        type=str,
        default="default",
        help="Conversation session ID. Reuse the same ID to restore memory.",
    )

    parser.add_argument(
        "--user",
        type=str,
        default="default_user",
        help="Persistent user profile ID. Reuse the same ID to restore profile memory.",
    )

    args = parser.parse_args()

    session_id = args.session
    user_id = args.user
    api_key = getpass("Enter your Nebius API key: ")

    if not api_key.strip():
        raise ValueError("No API key was provided.")

    app = build_graph(api_key)

    print("\nCustomer Service Data Analyst Agent")
    print(f"Session: {session_id}")
    print(f"User: {user_id}")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        user_query = input("You: ").strip()

        if user_query.lower() in {"exit", "quit"}:
            print("Agent: Goodbye!")
            break

        if not user_query:
            continue

        result = app.invoke(
            {
                "user_id": user_id,
                "user_query": user_query,
                "route": "out_of_scope",
                "messages": [HumanMessage(content=user_query)],
                "react_steps": 0,
                "final_answer": "",
            },
            config={
                "configurable": {
                    "thread_id": session_id,
                }
            },
        )


        print(f"\nAgent: {result['final_answer']}\n")


if __name__ == "__main__":
    main()