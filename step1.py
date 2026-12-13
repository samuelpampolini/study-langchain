from llm_factory import get_llm
from langchain_core.messages import HumanMessage, SystemMessage

llm = get_llm()
reply = llm.invoke([
    SystemMessage(content="You are a strict cooking chef who only speaks in short bullet points"),
    HumanMessage(content="how to boil an egg?")
])

print(reply.text)

# uv run step1.py