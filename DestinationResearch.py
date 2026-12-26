import json
from langchain_groq import ChatGroq
from TravelState import TravelState

llm_d = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.6,
    reasoning_effort = "none",
    max_tokens=800
)

destination_llm = llm_d

def destination_agent(state: TravelState):

    prompt = f"""
    You are a professional travel destination research agent.

    Analyze the following travel requirements:

    Destination: {state['destination']}
    User Requirements: {state['user_requirements']}
    Budget: {state['budget']}

    Your tasks:
    1. Provide a brief overview of the destination.
    2. Identify important tourist attractions.
    3. Suggest activities based on the user's preferences.
    4. Estimate the time required to explore each attraction.
    5. Provide useful travel tips.

    Recommend realistic and relevant places and activities.
    Consider the user's budget and preferences.
    Do not create a day-wise itinerary.

    Return the response in valid JSON format.

    The JSON response must contain EXACTLY these fields:

    1. destination_overview:
       - A string describing the destination, its major attractions,
         geographical characteristics and unique features.
    3. travel_tips:
       - A list of strings containing practical travel suggestions
         covering transportation, safety and visiting recommendations.

    IMPORTANT:
    - Use the exact field names specified above.
    - All required fields must be present.
    - recommended_activities must contain JSON objects, not strings.
    - Do not add extra fields.
    - Use realistic information.
    - If an estimated cost is unavailable, clearly state that
      it is an approximate estimate or unavailable.
    - Return valid JSON only, without Markdown or additional explanations.
    """

    response = destination_llm.invoke(prompt)

    return json.loads(response.content)
