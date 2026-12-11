import uuid
from collections import Counter
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes import call_tool, check, check_approval, start_node
from src.state import AgentState

st.set_page_config(page_title="ReAct ChatAI", page_icon="🤖", layout="wide")


def ui_human_verification(state: AgentState) -> dict:
    """Handle human approval state injected by the Streamlit UI."""
    if state.get("human_approved"):
        return {"human_approved": True}

    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", [])
    rejection_messages = [
        ToolMessage(
            content="Tool execution was rejected by the human user.",
            tool_call_id=tc["id"],
            name=tc["name"],
        )
        for tc in tool_calls
    ]
    return {"human_approved": False, "messages": rejection_messages}


@st.cache_resource
def get_ui_graph():
    """Compile StateGraph with MemorySaver and interrupt before human_verification."""
    builder = StateGraph(AgentState)
    builder.add_node("start", start_node)
    builder.add_node("human_verification", ui_human_verification)
    builder.add_node("call_tool", call_tool)

    builder.add_edge(START, "start")
    builder.add_conditional_edges(
        "start",
        check,
        {"human_verification": "human_verification", "end": END},
    )
    builder.add_conditional_edges(
        "human_verification",
        check_approval,
        {"call_tool": "call_tool", "start": "start"},
    )
    builder.add_edge("call_tool", "start")

    return builder.compile(
        checkpointer=MemorySaver(),
        interrupt_before=["human_verification"],
    )


def init_session():
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "human_approved" not in st.session_state:
        st.session_state.human_approved = False
    if "pending_tool_calls" not in st.session_state:
        st.session_state.pending_tool_calls = []


def get_config() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def sync_state(result: dict):
    st.session_state.messages = result.get("messages", [])
    st.session_state.human_approved = result.get("human_approved", False)
    if st.session_state.messages:
        last_msg = st.session_state.messages[-1]
        st.session_state.pending_tool_calls = getattr(last_msg, "tool_calls", []) or []
    else:
        st.session_state.pending_tool_calls = []


def get_tool_counts(messages: list) -> Counter:
    counts = Counter()
    for msg in messages:
        for tc in getattr(msg, "tool_calls", []) or []:
            counts[tc["name"]] += 1
    return counts


def render_sidebar():
    with st.sidebar:
        st.header("🧠 Agent State")
        st.metric("Total Messages", len(st.session_state.messages))
        st.write(f"**human_approved:** `{st.session_state.human_approved}`")

        counts = get_tool_counts(st.session_state.messages)
        st.subheader("🔧 Tools Called")
        if counts:
            st.write(f"**Total calls:** {sum(counts.values())}")
            for name, count in counts.items():
                st.write(f"- `{name}`: **{count}** time(s)")
        else:
            st.caption("No tools called yet.")

        with st.expander("📜 Raw State Messages", expanded=False):
            for i, msg in enumerate(st.session_state.messages):
                role = msg.__class__.__name__
                content = msg.content or (
                    f"Tool calls: {[tc['name'] for tc in getattr(msg, 'tool_calls', [])]}"
                )
                st.markdown(f"**{i + 1}. {role}:** {content}")

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.session_state.human_approved = False
            st.session_state.pending_tool_calls = []
            st.rerun()


def main():
    init_session()
    graph = get_ui_graph()
    config = get_config()
    render_sidebar()

    st.title("🤖 LangGraph ReAct ChatAI")
    st.caption("Groq + Tavily Search + Math Tools with Human-in-the-Loop")

    for msg in st.session_state.messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.markdown(msg.content)
        elif isinstance(msg, AIMessage):
            if msg.content:
                with st.chat_message("assistant"):
                    st.markdown(msg.content)
        elif isinstance(msg, ToolMessage):
            with st.chat_message("assistant"):
                with st.expander(f"🔧 Tool Output: {msg.name}", expanded=False):
                    st.code(msg.content)

    if st.session_state.pending_tool_calls:
        with st.chat_message("assistant"):
            st.warning("⚠️ **Human Verification Required**")
            for tc in st.session_state.pending_tool_calls:
                st.write(f"- **Tool:** `{tc['name']}` | **Args:** `{tc['args']}`")

            col1, col2 = st.columns(2)
            if col1.button("✅ Approve", use_container_width=True):
                graph.update_state(config, {"human_approved": True})
                result = graph.invoke(None, config)
                sync_state(result)
                st.rerun()

            if col2.button("❌ Reject", use_container_width=True):
                graph.update_state(config, {"human_approved": False})
                result = graph.invoke(None, config)
                sync_state(result)
                st.rerun()

    if prompt := st.chat_input("Ask me anything (math or web search)..."):
        with st.chat_message("user"):
            st.markdown(prompt)
        result = graph.invoke(
            {"messages": [HumanMessage(content=prompt)], "human_approved": False},
            config,
        )
        sync_state(result)
        st.rerun()


if __name__ == "__main__":
    main()
