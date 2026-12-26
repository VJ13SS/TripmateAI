from langchain_groq import ChatGroq
import requests
import json

from TravelState import TravelState,initial_state

def get_coordinates(destination):

    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": destination,
        "count": 1,
        "language": "en",
        "format": "json"
    }

    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()

    results = response.json().get("results", [])

    if not results:
        raise ValueError(f"Could not find destination: {destination}")

    location = results[0]

    return {
        "name": location["name"],
        "country": location.get("country", ""),
        "latitude": location["latitude"],
        "longitude": location["longitude"]
    }

def get_weather_forecast(latitude, longitude):

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": [
            "weather_code",
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "precipitation_probability_max",
            "wind_speed_10m_max"
        ],
        "timezone": "auto",
        "forecast_days": 16
    }

    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()

    return response.json()

llm_w = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.6,
    reasoning_effort = "none",
    max_tokens=800
)

weather_llm = llm_w


def weather_agent(state: TravelState):

    destination = state["destination"]
    start_date = state["start_date"]
    end_date = state["end_date"]

    location = get_coordinates(destination)

    forecast = get_weather_forecast(
        location["latitude"],
        location["longitude"]
    )

    daily = forecast["daily"]

    trip_weather = []

    for i, forecast_date in enumerate(daily["time"]):

        if start_date <= forecast_date <= end_date:

            trip_weather.append({
                "date": forecast_date,
                "max_temperature": daily["temperature_2m_max"][i],
                "min_temperature": daily["temperature_2m_min"][i],
                "rainfall": daily["precipitation_sum"][i],
                "rain_probability": daily["precipitation_probability_max"][i],
                "wind_speed": daily["wind_speed_10m_max"][i],
                "weather_code": daily["weather_code"][i]
            })

    if not trip_weather:

        return {
            "weather_info": {
                "location": location["name"],
                "forecast_available": False,
                "message": (
                    "A reliable daily forecast is not currently "
                    "available for the requested travel dates. "
                    "Open-Meteo provides forecasts up to 16 days."
                )
            }
        }

    prompt = f"""
    You are a professional travel weather analysis agent.

    Destination: {destination}
    Travel dates: {start_date} to {end_date}

    User requirements:
    {state['user_requirements']}

    Actual weather forecast retrieved from Open-Meteo:
    {json.dumps(trip_weather, indent=2)}

    Analyze the supplied weather information.

    Your tasks:
    1. Summarize the overall weather conditions.
    2. Identify dates suitable for outdoor activities.
    3. Identify potential weather alerts, especially rainfall
       and strong winds.

    Return the response in valid JSON format.

    The JSON response must contain EXACTLY these fields:

    1. weather_summary:
       - A concise string summarizing the weather conditions
         during the travel period.
       - Include relevant temperature and rainfall information.

    2. suitable_days:
       - A list of JSON objects.
       - Each object must contain:
         - date: Date in YYYY-MM-DD format.
         - reason: Brief explanation based on the actual forecast.
       - Do not return strings instead of objects.

    3. weather_alerts:
       - A list of strings.
       - Include relevant weather warnings.
       - If there are no significant alerts, return an empty list.

    IMPORTANT:
    - Use only the supplied forecast data.
    - Do not invent weather conditions or temperatures.
    - Use the exact field names specified above.
    - Include all three required fields.
    - Do not add extra fields.
    - Keep explanations concise.
    - Do not guarantee that an activity will be safe.
    - Return valid JSON only, without Markdown.
    """

    analysis = weather_llm.invoke(prompt)

    return {
        "weather_info": json.loads(analysis.content)
    }
