"""MCP server exposing the Open-Meteo weather lookup tool."""

from mcp.server.fastmcp import FastMCP

from weather_service import WeatherService


mcp = FastMCP("weather")
weather_service = WeatherService()


@mcp.tool()
def get_weather(location: str) -> str:
    """Get the current weather for a city or other location name."""
    return weather_service.get_current_weather(location)


if __name__ == "__main__":
    mcp.run(transport="stdio")
