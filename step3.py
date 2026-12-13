from langchain_core.tools import tool
from llm_factory import get_llm

@tool(description="Use this function to convert the temperature from degrees Celsius to Fahrenheit.")
def convert_celsius_to_fahrenheit(celsius: float) -> float:
    return round((celsius * 9 / 5) + 32, 1)

llm = get_llm().bind_tools([convert_celsius_to_fahrenheit])

reply = llm.invoke("What is 23.5 degrees Celsius in Fahrenheit?")
print(reply.tool_calls)

first_tool: dict = reply.tool_calls[0]

result = convert_celsius_to_fahrenheit.invoke(first_tool.get("args"))
print(f"Temperature in Fahrenheit is {result}")
