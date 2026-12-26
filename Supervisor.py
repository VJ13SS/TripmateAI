import json
from langchain_groq import ChatGroq
from TravelState import TravelState

GROQ_API_KEY = "gskv74M8oero2Y4jrG"

import os

os.environ["GROQ_API_KEY"] = GROQ_API_KEY

#supervisor llm
llm_s = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.6,
    reasoning_effort = "none",
    max_tokens=800
)

supervisor_llm = llm_s

def supervisor_agent(state: TravelState):

    prompt = f"""
    You are the Supervisor Agent of TripMate AI.

    Your responsibility is to coordinate specialized
    travel planning agents.

    USER REQUIREMENTS:
    {state['user_requirements']}

    DESTINATION:
    {state['destination']}

    BUDGET:
    {state['budget']}

    AVAILABLE SPECIALIZED AGENTS:

    1. destination:
       Research tourist attractions, activities,
       hotels and popular places.
    2. Weather :
       provides the weather information
    3. route:
       Identify routes and transportation details.

    4. budget:
       Analyze expenses and allocate the budget.

    Decide which agents are required to fulfil
    the user's travel planning requirements.

    Usually, all four agents should be selected
    for a complete travel plan.

    Return the decision in valid JSON format.

The JSON must contain:
- agents_to_call: a list containing only the available agent names.
- reasoning: a string explaining the delegation decision.

Do not include any additional fields.
    """

    decision = supervisor_llm.invoke(prompt)
    json_response = json.loads(decision.content)

    return json_response
