from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from src.config import get_llm
from src.state import AgentState
from src.tools import TOOLS

SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a helpful ReAct AI assistant. "
        "First read the user's request and any previous tool outputs carefully. "
        "If you need to perform math (add, sub, multiple, divide) or search the web (tavily_search), "
        "call the appropriate tool. After observing a tool's output, read it again and decide whether "
        "you have enough information to give a complete, accurate final answer or if you need to call "
        "another tool."
    )
)

_llm_with_tools = get_llm().bind_tools(TOOLS)
call_tool = ToolNode(TOOLS)


def start_node(state: AgentState) -> dict:
    """Read messages from state and invoke Groq LLM with bound tools."""
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = _llm_with_tools.invoke(messages)
    return {"messages": [response]}


def check(state: AgentState) -> str:
    """Conditional edge: route to human_verification if tool calls exist, else end."""
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "human_verification"
    return "end"


def human_verification(state: AgentState) -> dict:
    """Ask the human user for permission before executing selected tools."""
    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", [])

    print("\n--- Human Verification Required ---")
    for tc in tool_calls:
        print(f"  Tool: {tc['name']} | Args: {tc['args']}")

    choice = input("Approve tool execution? (y/n): ").strip().lower()
    if choice in ("y", "yes"):
        return {"human_approved": True}

    rejection_messages = [
        ToolMessage(
            content="Tool execution was rejected by the human user.",
            tool_call_id=tc["id"],
        )
        for tc in tool_calls
    ]
    return {"human_approved": False, "messages": rejection_messages}


def check_approval(state: AgentState) -> str:
    """Conditional edge: route to call_tool if approved, else back to start."""
    if state.get("human_approved"):
        return "call_tool"
    return "start"
