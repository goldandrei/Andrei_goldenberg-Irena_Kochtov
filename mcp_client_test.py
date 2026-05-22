import asyncio

from fastmcp import Client


async def main() -> None:
    client = Client("mcp_server.py")

    async with client:
        tools = await client.list_tools()

        print("Available MCP tools:")
        for tool in tools:
            print(f"- {tool.name}")

        result = await client.call_tool(
            "get_record_count",
            {
                "intent": "get_refund",
            },
        )

        print("\nTool result:")
        print(result)


if __name__ == "__main__":
    asyncio.run(main())