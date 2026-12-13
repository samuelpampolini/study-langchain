# this is a pure langgraph example, no LLM needed.

from typing import TypedDict
from langgraph.graph import END, START, StateGraph

class OrderState(TypedDict):
    item: str
    summary: str

def clean_item(state: OrderState) -> dict:
    return {"item": state.get("item").strip().lower()}

def format_summary(state: OrderState) -> dict:
    return {"summary": f"Order confirmed: {state.get('item')}"}

builder = StateGraph(OrderState)

# clean item
builder.add_node("clean", clean_item)
builder.add_node("format", format_summary)

builder.add_edge(START, "clean")
builder.add_edge("clean", "format")
builder.add_edge("format", END)

graph = builder.compile()
result = graph.invoke({"item": "ESPRESSO"})

print(result)
