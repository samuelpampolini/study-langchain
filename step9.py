from typing import Annotated, TypedDict

from langchain.tools import tool
from langchain_core.messages import AnyMessage

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from llm_factory import get_llm

@tool(description="Convert a temperature from degrees Celsius to Fahrenheit.")
def convert_celsius_to_fahrenheit(celsius: float) -> float:
    return round((celsius * 9 / 5) + 32, 1)

tools = [convert_celsius_to_fahrenheit]
# 1. Bind tools to the LLM once
llm_with_tools = get_llm().bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def agent_node(state: AgentState) -> dict:
    # 2. Invoke the tool-bound LLM and return the full AIMessage inside a list
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
# 3. tools_condition handles routing to EITHER "tools" OR END—no extra edge to END needed!
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

graph = builder.compile()

initial_messages = [("user", "Convert 25C and 100C to Fahrenheit, then tell me which one is boiling.")]

# Stream node-by-node progress:
for chunk in graph.stream({"messages": initial_messages}, stream_mode="updates"):
    print(chunk, end="\n\n")  # e.g., {'agent': {'messages': [AIMessage(...)]}}

# Or stream individual text tokens live (like ChatGPT typing):
#for msg, metadata in graph.stream({"messages": [("user", "Hello!")]}, stream_mode="messages"):
#    if msg.content:
#        print(msg.text, end="", flush=True)
