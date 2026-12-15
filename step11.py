"""
The Idea
When one agent has too many jobs or tools, its prompts get bloated and accuracy drops. Instead, you split responsibilities across specialist worker nodes controlled by a central Supervisor:

Supervisor Node: Reads the conversation history (messages), uses Structured Output (Pydantic) to decide who should act next ("researcher", "coder", or "FINISH"), and returns that routing decision into state["next_agent"].

Worker Nodes (researcher, coder): Each worker has its own focused SystemMessage persona, executes its part of the task, appends an AIMessage (labeled with name="researcher" or name="coder" so the supervisor knows who spoke), and routes back to the supervisor.

Conditional Edge: Reads state["next_agent"] to jump to the chosen worker or END.
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from llm_factory import get_llm

MAX_TURNS = 6
SPECIALISTS = {"researcher", "coder"}


class RouteDecision(BaseModel):
    next_agent: Literal["researcher", "coder", "FINISH"] = Field(
        description=(
            "Which specialist should act next, or FINISH if the user's request "
            "is completely and clearly answered."
        )
    )


class TeamState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    next_agent: str
    turns: int


route_llm = get_llm().with_structured_output(RouteDecision)
normal_llm = get_llm()


def supervisor_node(state: TeamState) -> dict:
    messages = state.get("messages") or []
    next_turn = (state.get("turns") or 0) + 1

    system_msg = SystemMessage(
        content=(
            "You are a supervisor coordinating a 'researcher' and a 'coder'. "
            "Route to 'researcher' for explanations, concepts, or edge-case analysis. "
            "Route to 'coder' for Python code implementations or fixes. "
            "Choose 'FINISH' as soon as the user's request is clearly and completely answered, "
            "even if you reuse a specialist when refinement is needed."
        )
    )

    decision: RouteDecision = route_llm.invoke([system_msg, *messages])
    return {"next_agent": decision.next_agent, "turns": next_turn}


def researcher_node(state: TeamState) -> dict:
    messages = state.get("messages") or []
    system_msg = SystemMessage(
        content=(
            "You are a concise technical researcher. Follow these strict rules: <rules>"
			" - 3 bullet points max."
			" - Don't create any code, only the explanation"
			"</rules>"
        )
    )
    response = normal_llm.invoke([system_msg, *messages])
    content = response.text.strip()
    if not content:
        return {}
    return {"messages": [AIMessage(content=content, name="researcher")]}


def coder_node(state: TeamState) -> dict:
    messages = state.get("messages") or []
    system_msg = SystemMessage(
        content=(
            "You are a Python engineer. Follow these strict rules:  <rules>"
            " - Only answer with a code snippet."
			" - Writes the smaller possible code."
			" - Follow up the best standards like SOLID, DRY, and OOP."
			"</rules>"
        )
    )
    response = normal_llm.invoke([system_msg, *messages])
    content = response.text.strip()
    if not content:
        return {}
    return {"messages": [AIMessage(content=content, name="coder")]}


def routing(state: TeamState) -> Literal["researcher", "coder", "__end__"]:
    current_turn = state.get("turns") or 0
    if current_turn >= MAX_TURNS:
        return END

    next_step = (state.get("next_agent") or "").strip().casefold()
    if next_step == "finish":
        return END
    if next_step in SPECIALISTS:
        return next_step  # type: ignore[return-value]
    return "researcher"


builder = StateGraph(TeamState)
builder.add_node("supervisor", supervisor_node)
builder.add_node("researcher", researcher_node)
builder.add_node("coder", coder_node)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", routing)
builder.add_edge("researcher", "supervisor")
builder.add_edge("coder", "supervisor")

graph = builder.compile()

if __name__ == "__main__":
    prompt = (
        "Explain binary search, write a Python function for it, "
        "and also show a check for an empty list."
    )
    initial_state: TeamState = {
        "messages": [HumanMessage(content=prompt)],
        "next_agent": "",
        "turns": 0,
    }

    for chunk in graph.stream(initial_state, stream_mode="updates"):
        for node_name, updates in chunk.items():
            print(f"[{node_name}] -> {updates}\n")
