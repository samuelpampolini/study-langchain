from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph

class TicketState(TypedDict):
    message: str
    reply: str


def urgent_handler(state: TicketState) -> dict:
    return {"reply": "Escalated to on-call engineer!"}

def normal_handler(state: TicketState) -> dict:
    return {"reply": "Added to standard support queue."}

def classify_ticket(state: TicketState) -> Literal["urgent", "normal"]:
    message = state.get("message").casefold()
    is_urgent = any(word in message for word in ["down", "urgent"])
    return "urgent" if is_urgent else "normal"

builder = StateGraph(TicketState)
builder.add_node("urgent", urgent_handler)
builder.add_node("normal", normal_handler)

builder.add_conditional_edges(START, classify_ticket)
builder.add_edge("urgent", END)
builder.add_edge("normal", END)

graph = builder.compile()

server_down = graph.invoke({"message": "Server is DOWN"})
reset_password = graph.invoke({"message": "How do I reset my password?"})

print(server_down)
print(reset_password)