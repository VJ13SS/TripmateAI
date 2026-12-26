import json
from datetime import date
from langchain_groq import ChatGroq
from TravelState import TravelState,initial_state

#budget llm 

llm_b = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.6,
    reasoning_effort = "none",
    max_tokens=800
)

budget_llm = llm_b

def budget_agent(state: TravelState):

    destination = state["destination"]
    budget = state["budget"]["total"]
    currency = state["budget"].get("currency", "INR")

    num_travellers = state["num_travellers"]

    start_date = date.fromisoformat(state["start_date"])
    end_date = date.fromisoformat(state["end_date"])

    num_days = (end_date - start_date).days + 1
    num_nights = (end_date - start_date).days

    prompt = f"""
    You are a professional travel budget estimation agent.

    Estimate travel expenses for the following trip.

    Destination: {destination}
    Number of travellers: {num_travellers}
    Number of days: {num_days}
    Number of nights: {num_nights}
    Total group budget: {currency} {budget}

    User requirements:
    {state['user_requirements']}

    Estimate the following expenses:

    1. Accommodation per night for the entire group.
    2. Food per person per day.
    3. Local transportation per day for the entire group.
    4. Activities and sightseeing per person for the entire trip.
    5. Miscellaneous expenses per day for the entire group.

    Consider:
    - Destination-specific accommodation and food costs.
    - Number of travellers.
    - Trip duration.
    - User preferences and budget constraints.
    - Reasonable and realistic travel expenses.

    Use {currency} as the currency for all estimates.

    Clearly mention the assumptions used.
    Do not claim these are live market prices.
    Do not invent exact vendor prices.

    Return the response in valid JSON format.

    The JSON response must contain EXACTLY these fields:

    1. accommodation_per_night:
       - A numerical float.
       - Estimated accommodation cost per night for the entire group.

    2. food_per_person_per_day:
       - A numerical float.
       - Estimated food cost per person per day.

    3. local_transport_per_day:
       - A numerical float.
       - Estimated local transportation cost for the entire group per day.

    4. activities_per_person:
       - A numerical float.
       - Estimated total activity and sightseeing cost per person
         for the entire trip.

    5. miscellaneous_per_day:
       - A numerical float.
       - Estimated miscellaneous expenses for the entire group per day.

    6. assumptions:
       - A list of strings.
       - Mention the assumptions behind the estimates.

    IMPORTANT:
    - Use the exact field names specified above.
    - All five cost fields must contain numerical values.
    - Do not include currency symbols inside numerical values.
    - Do not return numbers as strings.
    - All required fields must be present.
    - Do not add extra fields.
    - Keep assumptions concise.
    - Return valid JSON only, without Markdown.
    """

    estimates = budget_llm.invoke(prompt)

    estimates = json.loads(estimates.content)
    print(estimates)

    accommodation_cost = (
        estimates["accommodation_per_night"] * num_nights
    )

    food_cost = (
        estimates["food_per_person_per_day"]
        * num_travellers
        * num_days
    )

    local_transport_cost = (
        estimates["local_transport_per_day"] * num_days
    )

    activities_cost = (
        estimates["activities_per_person"] * num_travellers
    )

    miscellaneous_cost = (
        estimates["miscellaneous_per_day"] * num_days
    )

    total_estimated_cost = (
        accommodation_cost
        + food_cost
        + local_transport_cost
        + activities_cost
        + miscellaneous_cost
    )

    cost_per_person = total_estimated_cost / num_travellers

    remaining_budget = budget - total_estimated_cost

    if remaining_budget >= 0:
        affordability = "Within Budget"
    else:
        affordability = "Exceeds Budget"

    return {
        "budget_info": {
            "currency": currency,
            "num_days": num_days,
            "num_nights": num_nights,
            "expense_breakdown": {
                "accommodation": round(accommodation_cost, 2),
                "food": round(food_cost, 2),
                "local_transport": round(local_transport_cost, 2),
                "activities": round(activities_cost, 2),
                "miscellaneous": round(miscellaneous_cost, 2)
            },
            "total_estimated_cost": round(total_estimated_cost, 2),
            "cost_per_person": round(cost_per_person, 2),
            "remaining_budget": round(remaining_budget, 2),
            "affordability": affordability,
            "assumptions": estimates["assumptions"]
        }
    }
