"""Personal assistant that demonstrates an agent using several tools."""

import ast
import json
import math
import operator
import os
import urllib.parse
import urllib.request

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_cohere import ChatCohere


@tool
def calculate(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression using +, -, *, /, //, %, or **."""
    if len(expression) > 200:
        raise ValueError("Expression is too long")

    binary_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    unary_operators = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and type(node.op) in unary_operators:
            value = unary_operators[type(node.op)](evaluate(node.operand))
        elif isinstance(node, ast.BinOp) and type(node.op) in binary_operators:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent must be between -1000 and 1000")
            value = binary_operators[type(node.op)](left, right)
        else:
            raise ValueError("Only numbers and basic arithmetic operations are supported")

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Result must be a real number")
        if isinstance(value, int) and value.bit_length() > 4096:
            raise ValueError("Integer result is too large")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Result must be finite")
        return value

    parsed = ast.parse(expression, mode="eval")
    return str(evaluate(parsed.body))


def _get_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "MultipleToolAgent/1.0"},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


@tool
def get_weather(location: str) -> str:
    """Get the current weather for a city or location."""
    location = location.strip()
    if not location:
        raise ValueError("Location cannot be empty")

    params = urllib.parse.urlencode({
        "name": location,
        "count": 1,
        "language": "en",
        "format": "json",
    })
    places = _get_json(
        f"https://geocoding-api.open-meteo.com/v1/search?{params}"
    ).get("results", [])
    if not places:
        return f"No location found for '{location}'."

    place = places[0]
    weather_params = urllib.parse.urlencode({
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "current": (
            "temperature_2m,relative_humidity_2m,"
            "weather_code,wind_speed_10m"
        ),
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
    })
    current = _get_json(
        f"https://api.open-meteo.com/v1/forecast?{weather_params}"
    )["current"]

    name_parts = [place["name"]]
    if place.get("admin1"):
        name_parts.append(place["admin1"])
    if place.get("country"):
        name_parts.append(place["country"])

    conditions = {
        0: "Clear sky",
        1: "Mostly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        61: "Light rain",
        63: "Moderate rain",
        65: "Heavy rain",
        71: "Light snow",
        95: "Thunderstorm",
    }
    code = current.get("weather_code")

    return (
        f"Weather for {', '.join(name_parts)}:\n"
        f"Condition: {conditions.get(code, 'Unknown conditions')}\n"
        f"Temperature: {current['temperature_2m']} C\n"
        f"Relative humidity: {current['relative_humidity_2m']}%\n"
        f"Wind speed: {current['wind_speed_10m']} km/h"
    )


@tool
def get_nse_stock(company_name: str) -> str:
    """Get the latest price and basic market data for an NSE-listed company."""
    company_name = company_name.strip()
    if not company_name:
        raise ValueError("Company name cannot be empty")

    search_params = urllib.parse.urlencode({
        "q": company_name,
        "quotesCount": 10,
        "newsCount": 0,
    })
    search_url = (
        "https://query1.finance.yahoo.com/v1/finance/search?"
        + search_params
    )
    quotes = _get_json(search_url).get("quotes", [])
    nse_quotes = [
        quote for quote in quotes
        if quote.get("exchange") == "NSI"
        or str(quote.get("symbol", "")).upper().endswith(".NS")
    ]
    if not nse_quotes:
        return f"No NSE listing found for '{company_name}'."

    quote = nse_quotes[0]
    symbol = quote["symbol"]
    chart_url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{urllib.parse.quote(symbol, safe='')}?range=1d&interval=1d"
    )
    result = _get_json(chart_url)["chart"]["result"][0]
    meta = result["meta"]
    price = meta.get("regularMarketPrice")
    if price is None:
        raise RuntimeError("The latest market price is unavailable")

    previous_close = meta.get("chartPreviousClose") or meta.get("previousClose")
    currency = meta.get("currency", "INR")
    name = quote.get("longname") or quote.get("shortname") or company_name
    result_text = (
        f"Stock: {name}\n"
        f"NSE symbol: {symbol}\n"
        f"Latest price: {price:.2f} {currency}"
    )

    if previous_close is not None:
        change = price - previous_close
        percent = change / previous_close * 100 if previous_close != 0 else 0
        sign = "+" if change >= 0 else ""
        result_text += (
            f"\nChange: {sign}{change:.2f} {currency}"
            f"\nChange percent: {sign}{percent:.2f}%"
        )
    return result_text


def main() -> None:
    load_dotenv()
    if not os.getenv("COHERE_API_KEY"):
        raise ValueError("COHERE_API_KEY is missing. Add it to a .env file.")

    agent = create_agent(
        model=ChatCohere(model="command-a-03-2025"),
        tools=[calculate, get_weather, get_nse_stock],
        system_prompt=(
            "You are a personal information assistant. You have three tools: "
            "calculate for arithmetic, get_weather for current weather, and "
            "get_nse_stock for Indian NSE stock prices. Ask for missing "
            "information, select the appropriate tool, and explain the result clearly."
        ),
    )

    print("Multiple-Tool Personal Assistant")
    print("Ask a calculation, weather, or NSE stock question.")
    print("Type 'exit' or 'quit' to stop.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue

        response = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]}
        )
        print("Agent:", response["messages"][-1].content)


if __name__ == "__main__":
    main()
