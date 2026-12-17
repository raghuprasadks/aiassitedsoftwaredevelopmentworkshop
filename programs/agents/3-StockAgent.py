"""Stock agent built with LangChain and Cohere.

Uses keyless Yahoo Finance search and chart endpoints for NSE stocks.
Set COHERE_API_KEY in a local .env file.
"""

import json
import os
import urllib.parse
import urllib.request

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_cohere import ChatCohere


def _get_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/131.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def _find_nse_symbol(company_name: str) -> dict | None:
    params = urllib.parse.urlencode({
        "q": company_name,
        "quotesCount": 10,
        "newsCount": 0,
    })
    data = _get_json(
        f"https://query1.finance.yahoo.com/v1/finance/search?{params}"
    )

    quotes = data.get("quotes", [])
    nse_quotes = [
        quote for quote in quotes
        if quote.get("exchange") == "NSI"
        or str(quote.get("symbol", "")).upper().endswith(".NS")
    ]
    if not nse_quotes:
        return None

    company_words = company_name.lower().split()
    for quote in nse_quotes:
        name = str(quote.get("longname") or quote.get("shortname") or "").lower()
        if company_words and all(word in name for word in company_words):
            return quote
    return nse_quotes[0]


@tool
def get_nse_stock(company_name: str) -> str:
    """Get the latest price and basic market data for an NSE-listed company."""
    company_name = company_name.strip()
    if not company_name:
        raise ValueError("Company name cannot be empty")

    quote = _find_nse_symbol(company_name)
    if not quote:
        return f"No NSE listing found for '{company_name}'."

    symbol = quote["symbol"]
    params = urllib.parse.urlencode({
        "interval": "1d",
        "range": "1d",
    })
    chart_url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{urllib.parse.quote(symbol, safe='')}?{params}"
    )
    chart_data = _get_json(chart_url)

    results = chart_data.get("chart", {}).get("result")
    if not results:
        error = chart_data.get("chart", {}).get("error")
        if error:
            raise RuntimeError(error.get("description", "Unable to fetch stock data"))
        raise RuntimeError("Unable to fetch stock data")

    result = results[0]
    meta = result["meta"]
    currency = meta.get("currency", "INR")
    regular_price = meta.get("regularMarketPrice")
    previous_close = meta.get("chartPreviousClose") or meta.get("previousClose")

    if regular_price is None:
        raise RuntimeError("The latest market price is unavailable")

    change = None
    change_percent = None
    if previous_close is not None:
        change = regular_price - previous_close
        if previous_close != 0:
            change_percent = change / previous_close * 100

    name = quote.get("longname") or quote.get("shortname") or company_name
    lines = [
        f"Stock: {name}",
        f"NSE symbol: {symbol}",
        f"Latest price: {regular_price:.2f} {currency}",
    ]
    if change is not None:
        direction = "+" if change >= 0 else ""
        lines.append(f"Change: {direction}{change:.2f} {currency}")
    if change_percent is not None:
        direction = "+" if change_percent >= 0 else ""
        lines.append(f"Change percent: {direction}{change_percent:.2f}%")
    if meta.get("regularMarketDayHigh") is not None:
        lines.append(
            f"Day high: {meta['regularMarketDayHigh']:.2f} {currency}"
        )
    if meta.get("regularMarketDayLow") is not None:
        lines.append(
            f"Day low: {meta['regularMarketDayLow']:.2f} {currency}"
        )

    market_state = meta.get("marketState")
    if market_state:
        lines.append(f"Market state: {market_state}")

    return "\n".join(lines)


def main() -> None:
    load_dotenv()
    if not os.getenv("COHERE_API_KEY"):
        raise ValueError("COHERE_API_KEY is missing. Add it to a .env file.")

    agent = create_agent(
        model=ChatCohere(model="command-a-03-2025"),
        tools=[get_nse_stock],
        system_prompt=(
            "You are an Indian stock market assistant. Ask the user for a "
            "company name if they do not provide one. Use the get_nse_stock "
            "tool for every stock request, and explain the returned NSE market "
            "information clearly."
        ),
    )

    print("NSE Stock Agent")
    print("Enter a company name. Type 'exit' or 'quit' to stop.")
    while True:
        user_input = input("Company/Question: ").strip()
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
