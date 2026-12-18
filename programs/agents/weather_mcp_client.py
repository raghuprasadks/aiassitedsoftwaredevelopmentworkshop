"""MCP client for the standalone weather server."""

import sys
from contextlib import AsyncExitStack
from pathlib import Path
from types import TracebackType

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent


class WeatherMCPClient:
    """Connect to the weather MCP server and call its weather tool."""

    def __init__(self, server_script: Path | None = None) -> None:
        self._server_script = (
            server_script or Path(__file__).with_name("weather_mcp_server.py")
        ).resolve()
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    async def __aenter__(self) -> "WeatherMCPClient":
        if self._stack is not None:
            raise RuntimeError("WeatherMCPClient is already connected")

        stack = AsyncExitStack()
        await stack.__aenter__()

        try:
            server = StdioServerParameters(
                command=sys.executable,
                args=[str(self._server_script)],
            )
            read_stream, write_stream = await stack.enter_async_context(
                stdio_client(server)
            )
            session = await stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()

            tools = await session.list_tools()
            if not any(tool.name == "get_weather" for tool in tools.tools):
                raise RuntimeError("MCP server does not provide get_weather")

            self._stack = stack
            self._session = session
            return self
        except BaseException:
            await stack.aclose()
            raise

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        stack = self._stack
        self._stack = None
        self._session = None
        if stack is not None:
            return await stack.__aexit__(exc_type, exc, traceback)
        return None

    async def get_weather(self, location: str) -> str:
        """Call the MCP server's get_weather tool."""
        if self._session is None:
            raise RuntimeError(
                "Connect with 'async with' before calling get_weather"
            )

        result = await self._session.call_tool(
            "get_weather",
            arguments={"location": location},
        )
        text = "\n".join(
            item.text for item in result.content if isinstance(item, TextContent)
        )
        if result.isError:
            raise RuntimeError(text or "Weather MCP tool call failed")
        if not text:
            raise RuntimeError("Weather MCP tool returned no text")
        return text
