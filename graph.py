from langgraph.types import Send
from langgraph.graph import START,END,StateGraph
from datetime import date, timedelta
from typing import TypedDict

from Supervisor import supervisor_agent
from Budget import budget_agent
from Route import route_agent
from Itinerary import itinerary_agent
from DestinationResearch import destination_agent
from Weather import weather_agent

"""###Langgraph Orchestration

Now we need to make them work together as a coordinated multi-agent system

* Conditional routing – Supervisor decides which agents should execute.

* Parallel execution (fan-out) – Selected agents execute concurrently

* Fan-in – Collect all agent responses before invoking the Itinerary Agent

instead of creating four separate conditional routing paths, we'll use a common specialist_worker node.

The Supervisor sends multiple tasks to this node, with each task identifying which specialized agent should execute.
"""

#This worker acts as a dispatcher.
#It receives the task from the Supervisor and invokes the appropriate specialized agent.

def specialist_worker(state: TravelState):

    agent_name = state["agent_name"]

    if agent_name == "destination":

        return destination_agent(state)

    elif agent_name == "weather":

        return weather_agent(state)

    elif agent_name == "route":

        return route_agent(state)

    elif agent_name == "budget":

        return budget_agent(state)

    else:

        raise ValueError(
            f"Unknown agent: {agent_name}"
        )

def route_to_agents(state : TravelState):
  selected_agents = state["next_agents"]

  #remove duplicate agent names while preserving order
  selected_agents = list(dict.fromkeys(selected_agents))

  valid_agents = {
        "destination",
        "weather",
        "route",
        "budget"
    }

  invalid_agents = set(selected_agents) - valid_agents

  if invalid_agents:
        raise ValueError(
            f"Invalid agents selected: {invalid_agents}"
        )

  #if no Agents are required then directly select the itinerary
  if not selected_agents:
    return "itinerary_agent"

  #Dynamically Dispatch Agents
  return [
    Send(
       "specialist_worker",{ **state,"agent_name": agent }
    ) for agent in selected_agents
  ]


class TravelState(TypedDict):
    user_requirements: str
    destination: str
    budget: dict
    num_travellers: int
    starting_location: str
    travel_mode: str

    #Travel Dates
    start_date : str
    end_date : str

    # Supervisor decision
    next_agents: list[str]

    # Specialized agent outputs
    destination_info: dict
    weather_info: dict
    route_info: dict
    budget_info: dict

    iternary: dict

"""Langgraph workflow"""

workflow = StateGraph(TravelState)

workflow.add_node("supervisor", supervisor_agent)

workflow.add_node("specialist_worker",specialist_worker)

workflow.add_node("itinerary_agent", itinerary_agent)

workflow.add_edge(START, "supervisor")

#supervisor dynamically selects agents
workflow.add_conditional_edges(
  "supervisor", route_to_agents , ["specialist_worker","itinerary_agent"]
)

# Fan-in: wait for dispatched worker tasks to finish
workflow.add_edge("specialist_worker", "itinerary_agent")
#LangGraph waits for the dispatched instances of the worker to complete before proceeding to the itinerary node

workflow.add_edge("itinerary_agent",END)

app = workflow.compile()

"""Testing"""

today = date.today()

initial_state = {

    "user_requirements": (
        "A 3-day trip focused on nature, "
        "sightseeing and adventure activities."
    ),

    "starting_location": "Kochi, Kerala",
    "destination": "Munnar, Kerala",

    "travel_mode": "driving",

    "budget": {
        "total": 20000,
        "currency": "INR"
    },

    "start_date": (
        (today + timedelta(days=3)).isoformat()
    ),

    "end_date": (
        (today + timedelta(days=5)).isoformat()
    ),

    "num_travellers": 4,

    "next_agents": [],

    "destination_info": {},
    "weather_info": {},
    "route_info": {},
    "budget_info": {},

    "iternary": {}
}

res = app.invoke(initial_state)

print(res)