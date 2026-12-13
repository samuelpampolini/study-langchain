from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from llm_factory import get_llm

MAX_CHARS = 220
MAX_REVISIONS = 3


class Review(BaseModel):
    approved: bool = Field(description="True only if the post is punchy, clear, and meets all editorial rules.")
    feedback: str = Field(description="Concrete, actionable instructions to improve the draft if not approved.")


class PostState(TypedDict):
    topic: str
    draft: str
    approved: bool
    feedback: str
    revisions: int


# 1. Instantiate models once at module level instead of recreating them on every loop iteration
writer_llm = get_llm(temperature=0.7)  # Slightly higher temperature for creative copy
critic_llm = get_llm(temperature=0.0).with_structured_output(Review)  # Zero temperature for strict grading


def generator_node(state: PostState) -> dict:
    revision = state.get("revisions", 0) + 1
    feedback = state.get("feedback")

    system_msg = SystemMessage(
        content=(
            f"You are a LinkedIn copywriter. Write a punchy 2-sentence post "
            f"strictly under {MAX_CHARS} characters with zero hashtags (#)."
            f"For any revision, don't add new text about a revision just the new version."
        )
    )

    if feedback:
        user_msg = HumanMessage(
            content=(
                f"Topic: {state['topic']}\n\n"
                f"Previous draft ({len(state['draft'])} chars):\n{state['draft']}\n\n"
                f"Editor feedback to fix:\n{feedback}"
            )
        )
    else:
        user_msg = HumanMessage(content=f"Topic: {state['topic']}")

    response = writer_llm.invoke([system_msg, user_msg])
    return {"revisions": revision, "draft": response.text.strip()}


def critic_node(state: PostState) -> dict:
    draft = state["draft"]
    char_count = len(draft)

    # 2. Deterministic guardrails first: never trust an LLM to count characters or regex symbols!
    rule_errors = []
    if char_count > MAX_CHARS:
        rule_errors.append(f"Too long ({char_count}/{MAX_CHARS} chars). Cut at least {char_count - MAX_CHARS} characters.")
    if "#" in draft:
        rule_errors.append("Contains '#' hashtags. Remove all hashtags.")

    if rule_errors:
        return {"approved": False, "feedback": " ".join(rule_errors)}

    # 3. Use the LLM only for what Python can't check: tone, clarity, and punchiness
    review: Review = critic_llm.invoke([
        SystemMessage(content="You are a strict LinkedIn editor. Approve only if the post is sharp, engaging, and exactly 2 sentences."),
        HumanMessage(content=draft),
    ])
    return {"approved": review.approved, "feedback": review.feedback}


def should_continue(state: PostState) -> Literal["generator", "__end__"]:
    if state.get("approved") or state.get("revisions", 0) >= MAX_REVISIONS:
        return END
    return "generator"


builder = StateGraph(PostState)
builder.add_node("generator", generator_node)
builder.add_node("critic", critic_node)

builder.add_edge(START, "generator")
builder.add_edge("generator", "critic")
builder.add_conditional_edges("critic", should_continue)

graph = builder.compile()

if __name__ == "__main__":
    initial_state: PostState = {
        "topic": "Why learning LangGraph beats simple prompt chaining",
        "draft": "",
        "approved": False,
        "feedback": "",
        "revisions": 0,
    }

    for chunk in graph.stream(initial_state, stream_mode="updates"):
        for node_name, updates in chunk.items():
            print(f"[{node_name}] -> {updates}\n")