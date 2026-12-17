"""Travel planning example demonstrating collaboration between multiple agents."""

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
        headers={"User-Agent": "MultiAgentTravelPlanner/1.0"},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


@tool
def get_current_weather(location: str) -> str:
    """Get current weather information for a city or location."""
    location = location.strip()
    if not location:
        return "Location is missing."

    geocoding_params = urllib.parse.urlencode({
        "name": location,
        "count": 1,
        "language": "en",
        "format": "json",
    })
    geocoding_url = (
        "https://geocoding-api.open-meteo.com/v1/search?"
        + geocoding_params
    )
    places = _get_json(geocoding_url).get("results", [])
    if not places:
        return f"No location found for '{location}'."

    place = places[0]
    weather_params = urllib.parse.urlencode({
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "current": (
            "temperature_2m,relative_humidity_2m,"
            "apparent_temperature,weather_code,wind_speed_10m"
        ),
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
    })
    weather_url = (
        "https://api.open-meteo.com/v1/forecast?"
        + weather_params
    )
    current = _get_json(weather_url)["current"]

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
    place_name = place["name"]
    if place.get("country"):
        place_name += f", {place['country']}"

    return (
        f"Weather in {place_name}: "
        f"{conditions.get(current.get('weather_code'), 'Unknown conditions')}; "
        f"temperature {current['temperature_2m']} C "
        f"(feels like {current['apparent_temperature']} C); "
        f"humidity {current['relative_humidity_2m']}%; "
        f"wind {current['wind_speed_10m']} km/h."
    )


@tool
def estimate_travel_budget(destination: str) -> str:
    """Estimate a simple one-day travel budget for a destination."""
    destination = destination.strip()
    if not destination:
        return "Destination is missing."

    return (
        f"Suggested one-day budget for {destination}: "
        "accommodation 3000 INR, meals 1200 INR, local transport 700 INR, "
        "activities 1500 INR, and contingency 800 INR. "
        "Estimated total: 7200 INR."
    )


@tool
def suggest_weather_activities(weather_description: str) -> str:
    """Suggest activities based on a weather description."""
    text = weather_description.lower()
    if any(word in text for word in ("rain", "thunder", "snow")):
        return (
            "Suitable activities: visit a museum, watch a movie, explore an "
            "indoor market, or spend time in a covered cafe."
        )
    if "fog" in text:
        return (
            "Suitable activities: use a local museum or indoor attraction, "
            "and postpone scenic viewpoints until visibility improves."
        )
    if "clear" in text or "sunny" in text or "partly" in text:
        return (
            "Suitable activities: take a walking tour, visit parks or gardens, "
            "go sightseeing, and schedule outdoor meals."
        )
    return (
        "Suitable activities: choose indoor attractions with a brief outdoor "
        "walking plan as a backup."
    )


def create_specialist(prompt: str, tools: list) -> object:
    """Create a specialist agent with a specific responsibility."""
    return create_agent(
        model=ChatCohere(model="command-a-03-2025"),
        tools=tools,
        system_prompt=prompt,
    )


@tool
def weather_specialist(location: str) -> str:
    """Ask the weather specialist agent to collect current weather."""
    return weather_agent.invoke({
        "messages": [{
            "role": "user",
            "content": f"Get the current weather for {location}.",
        }]
    })["messages"][-1].content


@tool
def budget_specialist(destination: str) -> str:
    """Ask the budget specialist agent to estimate a trip budget."""
    return budget_agent.invoke({
        "messages": [{
            "role": "user",
            "content": f"Estimate a one-day trip budget for {destination}.",
        }]
    })["messages"][-1].content


@tool
def activity_specialist(weather_description: str) -> str:
    """Ask the activity specialist agent for weather-based activity ideas."""
    return activity_agent.invoke({
        "messages": [{
            "role": "user",
            "content": (
                "Suggest suitable activities for this weather: "
                f"{weather_description}"
            ),
        }]
    })["messages"][-1].content


def main() -> None:
    load_dotenv()
    if not os.getenv("COHERE_API_KEY"):
        raise ValueError("COHERE_API_KEY is missing. Add it to a .env file.")

    global weather_agent
    global budget_agent
    global activity_agent

    weather_agent = create_specialist(
        (
            "You are a weather specialist. Use get_current_weather for the "
            "requested location and report the weather accurately."
        ),
        [get_current_weather],
    )

    budget_agent = create_specialist(
        (
            "You are a travel-budget specialist. Use estimate_travel_budget "
            "and present the estimate clearly."
        ),
        [estimate_travel_budget],
    )

    activity_agent = create_specialist(
        (
            "You are an activity specialist. Use suggest_weather_activities "
            "to recommend practical activities for the supplied weather."
        ),
        [suggest_weather_activities],
    )

    coordinator_agent = create_agent(
        model=ChatCohere(model="command-a-03-2025"),
        tools=[
            weather_specialist,
            budget_specialist,
            activity_specialist,
        ],
        system_prompt=(
            "You are the lead travel-planning agent. Ask the user for a "
            "destination if one is not provided. Collaborate with all three "
            "specialists: weather_specialist, budget_specialist, and "
            "activity_specialist. Combine their results into a concise daily "
            "travel plan. Pass the returned weather description to the "
            "activity specialist."
        ),
    )

    print("Multi-Agent Travel Planner")
    print("Enter a destination. Type 'exit' or 'quit' to stop.")
    while True:
        user_input = input("Destination: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue

        response = coordinator_agent.invoke({
            "messages": [{"role": "user", "content": user_input}]
        })
        print("Agent:", response["messages"][-1].content)


if __name__ == "__main__":
    main()
