from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State schema for the ReAct LangGraph agent."""

    messages: Annotated[list, add_messages]
    human_approved: bool
