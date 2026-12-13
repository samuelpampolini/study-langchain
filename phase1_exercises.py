from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from llm_factory import get_llm


# --- Exercise 1: Messages & Model Invocation ---
def exercise_1_messages():
    print("\n--- Exercise 1: Basic Messages ---")
    llm = get_llm()  # Uses ANTHROPIC_MODEL by default; pass provider="ollama" to override

    messages = [
        SystemMessage(content="You are a concise Python tutor."),
        HumanMessage(content="In one sentence, what is the role of State in LangGraph?"),
    ]
    response = llm.invoke(messages)
    print(f"Model ({response.response_metadata.get('model', 'local')}): {response.content}")


# --- Exercise 2: Structured Outputs with Pydantic ---
class StudyTask(BaseModel):
    topic: str = Field(description="The LangGraph concept to study")
    difficulty: str = Field(description="beginner, intermediate, or advanced")
    estimated_minutes: int = Field(description="Estimated time to complete")


def exercise_2_structured_output():
    print("\n--- Exercise 2: Structured Output ---")
    llm = get_llm()
    structured_llm = llm.with_structured_output(StudyTask)

    result: StudyTask = structured_llm.invoke(
        "Create a 45-minute beginner study task about LangGraph conditional edges."
    )
    print(f"Parsed Pydantic Object -> {result.model_dump()}")


# --- Exercise 3: Defining and Binding Tools ---
@tool
def calculate_study_hours(days: int, minutes_per_day: int) -> float:
    """Calculate total study hours given a number of days and daily minutes."""
    return round((days * minutes_per_day) / 60, 2)


def exercise_3_tool_binding():
    print("\n--- Exercise 3: Tool Binding ---")
    llm = get_llm().bind_tools([calculate_study_hours])

    response = llm.invoke(
        "If I study LangGraph for 14 days at 45 minutes a day, how many total hours is that?"
    )
    print("Tool calls requested by model:", response.tool_calls)

    # Execute the tool manually (in Phase 2, LangGraph's ToolNode automates this loop)
    if response.tool_calls:
        call = response.tool_calls[0]
        tool_result = calculate_study_hours.invoke(call["args"])
        print("Executed tool output:", tool_result)


if __name__ == "__main__":
    exercise_1_messages()
    exercise_2_structured_output()
    exercise_3_tool_binding()