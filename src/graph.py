from langgraph.graph import StateGraph, START, END

from src.state import AgentState
from src.nodes import start_node, human_verification, call_tool, check, check_approval


def build_graph():
    """Build and compile the ReAct LangGraph pipeline."""
    builder = StateGraph(AgentState)

    builder.add_node("start", start_node)
    builder.add_node("human_verification", human_verification)
    builder.add_node("call_tool", call_tool)

    builder.add_edge(START, "start")
    builder.add_conditional_edges(
        "start",
        check,
        {
            "human_verification": "human_verification",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "human_verification",
        check_approval,
        {
            "call_tool": "call_tool",
            "start": "start",
        },
    )
    builder.add_edge("call_tool", "start")

    return builder.compile()
