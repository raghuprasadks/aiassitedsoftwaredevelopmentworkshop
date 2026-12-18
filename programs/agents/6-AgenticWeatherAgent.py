"""Beginner agentic weather assistant that uses an MCP weather tool."""

import asyncio
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_cohere import ChatCohere

from weather_mcp_client import WeatherMCPClient


async def main() -> None:
    load_dotenv()
    if not os.getenv("COHERE_API_KEY"):
        raise ValueError("COHERE_API_KEY is missing. Add it to a .env file.")

    async with WeatherMCPClient() as mcp_client:

        @tool
        async def get_current_weather(location: str) -> str:
            """Get current weather for a city or other location."""
            return await mcp_client.get_weather(location)

        agent = create_agent(
            model=ChatCohere(model="command-a-03-2025"),
            tools=[get_current_weather],
            system_prompt=(
                "You are a helpful weather assistant. For current weather "
                "questions, use the get_current_weather tool. If the user "
                "does not provide a location, ask for one. Explain the "
                "tool's weather result clearly and do not invent weather data."
            ),
        )

        print("Agentic Weather Assistant")
        print("Ask about weather. Type 'exit' or 'quit' to stop.")

        while True:
            user_input = input("You: ").strip()
            if user_input.lower() in ("exit", "quit"):
                break
            if not user_input:
                continue

            response = await agent.ainvoke(
                {"messages": [{"role": "user", "content": user_input}]}
            )

            for message in response["messages"]:
                for tool_call in getattr(message, "tool_calls", []):
                    print(
                        f"Agent action: calling {tool_call['name']} "
                        f"with {tool_call['args']}"
                    )

            print("Agent:", response["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
