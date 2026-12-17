"""Weather agent built with LangChain and Cohere.

Uses the keyless Open-Meteo geocoding and forecast APIs.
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


WEATHER_CODES = {
    0: "Clear sky",
    1: "Mostly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Light rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Light snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Light rain showers",
    81: "Moderate rain showers",
    82: "Heavy rain showers",
    85: "Light snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with light hail",
    99: "Thunderstorm with heavy hail",
}


def _get_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "WeatherAgent/1.0"},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


@tool
def get_weather(location: str) -> str:
    """Get the current weather for a city or other location name."""
    location = location.strip()
    if not location:
        raise ValueError("Location cannot be empty")

    geocoding_params = urllib.parse.urlencode({
        "name": location,
        "count": 1,
        "language": "en",
        "format": "json",
    })
    geocoding_url = f"https://geocoding-api.open-meteo.com/v1/search?{geocoding_params}"
    geocoding_data = _get_json(geocoding_url)
    locations = geocoding_data.get("results", [])
    if not locations:
        return f"No location found for '{location}'."

    place = locations[0]
    latitude = place["latitude"]
    longitude = place["longitude"]

    weather_params = urllib.parse.urlencode({
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,relative_humidity_2m,"
            "apparent_temperature,precipitation,"
            "weather_code,wind_speed_10m"
        ),
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
    })
    weather_url = f"https://api.open-meteo.com/v1/forecast?{weather_params}"
    weather_data = _get_json(weather_url)
    current = weather_data["current"]

    place_name = place["name"]
    if place.get("admin1"):
        place_name += f", {place['admin1']}"
    if place.get("country"):
        place_name += f", {place['country']}"

    weather_code = current.get("weather_code")
    condition = WEATHER_CODES.get(weather_code, "Unknown conditions")

    return (
        f"Weather for {place_name}:\n"
        f"Condition: {condition}\n"
        f"Temperature: {current['temperature_2m']} C\n"
        f"Feels like: {current['apparent_temperature']} C\n"
        f"Relative humidity: {current['relative_humidity_2m']}%\n"
        f"Precipitation: {current['precipitation']} mm\n"
        f"Wind speed: {current['wind_speed_10m']} km/h\n"
        f"Observed at: {current['time']}"
    )


def main() -> None:
    load_dotenv()
    if not os.getenv("COHERE_API_KEY"):
        raise ValueError("COHERE_API_KEY is missing. Add it to a .env file.")

    agent = create_agent(
        model=ChatCohere(model="command-a-03-2025"),
        tools=[get_weather],
        system_prompt=(
            "You are a weather assistant. Ask the user for a location if they "
            "do not provide one. Use the get_weather tool for every weather "
            "request, and explain the returned weather clearly."
        ),
    )

    print("Weather Agent")
    print("Enter a location. Type 'exit' or 'quit' to stop.")
    while True:
        user_input = input("Location/Question: ").strip()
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
