"""Interactive command-line weather lookup using WeatherService."""

from weather_service import WeatherService


def main() -> None:
    weather_service = WeatherService()
    print("Weather Lookup")
    print("Enter a city or location. Type 'exit' or 'quit' to stop.")

    while True:
        location = input("Location: ").strip()
        if location.lower() in ("exit", "quit"):
            break
        if not location:
            print("Please enter a location.")
            continue

        print(weather_service.get_current_weather(location))


if __name__ == "__main__":
    main()
