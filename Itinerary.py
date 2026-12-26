from langchain_groq import ChatGroq
import json

from TravelState import TravelState,initial_state

llm_i = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.6,
    reasoning_effort = "none",
)

itinerary_llm = llm_i

def itinerary_agent(state: TravelState):
    print("Itinerary Agent")

    destination = state["destination"]
    starting_location = state["starting_location"]

    start_date = state["start_date"]
    end_date = state["end_date"]

    num_travellers = state["num_travellers"]
    budget = state["budget"]

    destination_info = state.get("destination_info", {})
    weather_info = state.get("weather_info", {})
    route_info = state.get("route_info", {})
    budget_info = state.get("budget_info", {})

    prompt = f"""
    You are an expert travel itinerary planning agent.

    Your task is to create a personalized, practical,
    day-wise travel itinerary using the information
    provided by the specialized agents.

    USER REQUIREMENTS
    -----------------
    Starting Location: {starting_location}
    Destination: {destination}
    Start Date: {start_date}
    End Date: {end_date}
    Number of Travellers: {num_travellers}
    Budget: {budget}

    USER PREFERENCES
    ----------------
    {state['user_requirements']}

    DESTINATION AGENT RESPONSE
    --------------------------
    {destination_info}

    WEATHER AGENT RESPONSE
    ---------------------
    {weather_info}

    ROUTE AGENT RESPONSE
    --------------------
    {route_info}

    BUDGET AGENT RESPONSE
    ---------------------
    {budget_info}

    YOUR RESPONSIBILITIES
    ---------------------

    1. Create a day-wise itinerary for the entire trip.

    2. Select attractions and activities from the
       Destination Agent's response.

    3. Schedule outdoor and indoor activities
       appropriately based on the weather information.

    4. Consider the journey duration and route information
       when planning the first and last days.

    5. Ensure that the proposed trip is consistent
       with the estimated budget.

    6. Organize activities into morning, afternoon
       and evening time slots.

    7. Avoid scheduling too many activities in one day.

    8. Provide practical travel tips.

    IMPORTANT CONSTRAINTS
    ---------------------
    - Do not invent attractions or weather forecasts.
    - Do not invent exact travel costs.
    - Do not exceed the user's budget intentionally.
    - If the budget estimate exceeds the available budget,
      clearly mention this in the budget summary.
    - Do not assume unavailable agent information.
    - If information from an agent is missing, acknowledge
      the limitation instead of fabricating details.
    - Make sure the itinerary covers all requested dates.

    Return the response in valid JSON format.

The JSON response must contain:
- trip_overview
- day_wise_plan
- budget_summary
- important_travel_tips

The day_wise_plan field must be a list of objects.

Each day object must contain:
- date (string)
- day_theme (string)
- activities (list of objects)
- weather_considerations (string)

Each activity object must contain:
- time_slot (string)
- activity (string)
- location (string)
- duration (string)
- notes (string)

   Do not omit any field.
  avoid new line characters

Even if information is unavailable, include the field
and explain that the information is unavailable.

Before completing the response, verify that all four
top-level fields are present
    """

    response = itinerary_llm.invoke(prompt)
    response = json.loads(response.content)

    print("Finished Itinerary Agent")

    return {
        "iternary": response
    }
