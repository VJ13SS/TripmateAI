from langchain_groq import ChatGroq
import requests
import json

from TravelState import TravelState

#OSRM (Open Source Routing Machine): Calculates driving routes, distances and durations.

def get_route(origin, destination):

    url = (
        "https://router.project-osrm.org/route/v1/driving/"
        f"{origin['longitude']},{origin['latitude']};"
        f"{destination['longitude']},{destination['latitude']}"
    )

    params = {
        "overview": "false",
        "steps": "true",
        "alternatives": "true"
    }

    response = requests.get(
        url,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    if data["code"] != "Ok" or not data["routes"]:
        raise ValueError("No driving route found.")

    routes = []

    for route in data["routes"]:

        routes.append({
            "distance_km": round(route["distance"] / 1000, 2),
            "duration_hours": round(route["duration"] / 3600, 2),
            "distance_meters": route["distance"],
            "duration_seconds": route["duration"]
        })

    return routes

llm_r = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.6,
    reasoning_effort = "none",
    max_tokens=800
)

route_llm = llm_r

def route_agent(state: TravelState):

    starting_location = state["starting_location"]
    destination = state["destination"]
    travel_mode = state["travel_mode"]

    if travel_mode.lower() != "driving":
        raise ValueError(
            "This initial OSRM implementation supports driving only."
        )

    origin = get_coordinates(starting_location)
    destination_coordinates = get_coordinates(destination)

    routes = get_route(origin, destination_coordinates)

    if not routes:
        raise ValueError("No routes were found for the given locations.")

    route_data = {
        "starting_location": starting_location,
        "destination": destination,
        "travel_mode": travel_mode,
        "routes": routes
    }

    prompt = f"""
    You are a professional travel route analysis agent.

    Analyze the journey using the following information.

    Starting location: {starting_location}
    Destination: {destination}
    Travel mode: {travel_mode}

    User requirements:
    {state['user_requirements']}

    Actual route information retrieved from OSRM:
    {json.dumps(route_data, indent=2)}

    Your tasks:

    1. Provide a brief summary of the journey.
    2. Recommend the most suitable route from the available routes.
    3. Explain why the selected route is recommended.
    4. Compare available routes based on distance and estimated duration.
    5. Mention relevant travel considerations.
    6. Provide practical travel tips.

    IMPORTANT:
    - Use only the supplied OSRM route information.
    - Do not invent road names, highways, traffic conditions or toll charges.
    - Do not claim that estimated duration accounts for live traffic.
    - Use the actual distance and duration values when comparing routes.
    - If multiple routes are available, compare them objectively.
    - If only one route is available, explain that it is the available option.
    - Do not claim that a route is safer unless the supplied data supports it.
    - Keep the response concise and relevant.

    Return the response in valid JSON format.

    The JSON response must contain EXACTLY these four fields:

    1. journey_summary:
       A string summarizing the journey.

    2. recommended_route:
       A string describing the selected route and the reason for selecting it.

    3. travel_considerations:
       A list of strings describing relevant journey considerations.

    4. travel_tips:
       A list of strings containing practical travel suggestions.

    Ensure that:
    - All four fields are present.
    - Field names match exactly.
    - Lists contain strings, not objects.
    - No additional fields are included.
    - Return JSON only, without Markdown or code fences.
    """

    analysis = route_llm.invoke(prompt)
    analysis = json.loads(analysis.content)

    print("Finished Route Analysis Agent")

    return {
        "route_info": {
            **route_data,
            "analysis": analysis
        }
    }
