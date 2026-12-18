"""Interactive weather lookup through the weather MCP server."""

import asyncio

from weather_mcp_client import WeatherMCPClient


async def main() -> None:
    print("Weather MCP Lookup")
    print("Enter a city or location. Type 'exit' or 'quit' to stop.")

    async with WeatherMCPClient() as client:
        while True:
            location = input("Location: ").strip()
            if location.lower() in ("exit", "quit"):
                break
            if not location:
                print("Please enter a location.")
                continue

            print(await client.get_weather(location))


if __name__ == "__main__":
    asyncio.run(main())
