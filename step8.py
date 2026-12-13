
from typing import TypedDict
from langgraph.types import Command, interrupt
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

class TransferState(TypedDict):
    amount: int
    status: str

def process_transfer(state: TransferState) -> dict:
    # 1. Pause for an approval request for the amount
    approval = interrupt(f"Approve transfer of ${state['amount']}?")
    
    if approval:
        return {"status": f"Transferred ${state['amount']}"}
    else:
        return {"status": "Transfer rejected"}

builder = StateGraph(TransferState)
config = {"configurable":
          {"thread_id": "tx-1"}
        }

builder.add_node("process_transfer", process_transfer)

builder.add_edge(START, "process_transfer")
builder.add_edge("process_transfer", END)

memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

# First call pauses at interrupt():
result = graph.invoke({"amount": 500}, config=config)
print(result["__interrupt__"])

# Resume call passes the human's answer back into `approval`:
final_result = graph.invoke(Command(resume=True), config=config)
print(final_result)
