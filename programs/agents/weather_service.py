"""Weather data service backed by the Open-Meteo APIs."""

import json
import urllib.parse
import urllib.request
from typing import Any


class WeatherService:
    """Look up a location and return its current weather conditions."""

    _WEATHER_CODES = {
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

    _TIMEOUT_SECONDS = 15

    def get_current_weather(self, location: str) -> str:
        """Return current weather for a city or other location name."""
        location = location.strip()
        if not location:
            raise ValueError("Location cannot be empty")

        geocoding_params = urllib.parse.urlencode(
            {
                "name": location,
                "count": 1,
                "language": "en",
                "format": "json",
            }
        )
        geocoding_url = (
            "https://geocoding-api.open-meteo.com/v1/search?"
            f"{geocoding_params}"
        )
        geocoding_data = self._get_json(geocoding_url)
        locations = geocoding_data.get("results", [])
        if not locations:
            return f"No location found for '{location}'."

        place = locations[0]
        weather_params = urllib.parse.urlencode(
            {
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": (
                    "temperature_2m,relative_humidity_2m,"
                    "apparent_temperature,precipitation,"
                    "weather_code,wind_speed_10m"
                ),
                "temperature_unit": "celsius",
                "wind_speed_unit": "kmh",
            }
        )
        weather_url = (
            f"https://api.open-meteo.com/v1/forecast?{weather_params}"
        )
        current = self._get_json(weather_url)["current"]

        place_name = place["name"]
        if place.get("admin1"):
            place_name += f", {place['admin1']}"
        if place.get("country"):
            place_name += f", {place['country']}"

        condition = self._WEATHER_CODES.get(
            current.get("weather_code"), "Unknown conditions"
        )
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

    def _get_json(self, url: str) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "WeatherMCPServer/1.0"},
        )
        with urllib.request.urlopen(
            request, timeout=self._TIMEOUT_SECONDS
        ) as response:
            return json.loads(response.read().decode("utf-8"))
