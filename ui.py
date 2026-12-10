from collections import Counter
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.nodes import start_node
from src.tools import TOOLS

TOOLS_BY_NAME = {t.name: t for t in TOOLS}

st.set_page_config(page_title="ReAct ChatAI", page_icon="🤖", layout="wide")


def init_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "human_approved" not in st.session_state:
        st.session_state.human_approved = False
    if "pending_tool_calls" not in st.session_state:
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
            st.session_state.messages = []
            st.session_state.human_approved = False
            st.session_state.pending_tool_calls = []
            st.rerun()


def run_start_step():
    result = start_node(
        {
            "messages": st.session_state.messages,
            "human_approved": st.session_state.human_approved,
        }
    )
    ai_msg = result["messages"][-1]
    st.session_state.messages.append(ai_msg)
    tool_calls = getattr(ai_msg, "tool_calls", None)
    if tool_calls:
        st.session_state.pending_tool_calls = tool_calls
    else:
        st.session_state.pending_tool_calls = []


def main():
    init_session()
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
                st.session_state.human_approved = True
                tool_messages = []
                for tc in st.session_state.pending_tool_calls:
                    tool_fn = TOOLS_BY_NAME[tc["name"]]
                    output = tool_fn.invoke(tc["args"])
                    tool_messages.append(
                        ToolMessage(
                            content=str(output),
                            tool_call_id=tc["id"],
                            name=tc["name"],
                        )
                    )
                st.session_state.messages.extend(tool_messages)
                st.session_state.pending_tool_calls = []
                run_start_step()
                st.rerun()

            if col2.button("❌ Reject", use_container_width=True):
                st.session_state.human_approved = False
                reject_msgs = [
                    ToolMessage(
                        content="Tool execution was rejected by the human user.",
                        tool_call_id=tc["id"],
                        name=tc["name"],
                    )
                    for tc in st.session_state.pending_tool_calls
                ]
                st.session_state.messages.extend(reject_msgs)
                st.session_state.pending_tool_calls = []
                run_start_step()
                st.rerun()

    if prompt := st.chat_input("Ask me anything (math or web search)..."):
        st.session_state.messages.append(HumanMessage(content=prompt))
        with st.chat_message("user"):
            st.markdown(prompt)
        run_start_step()
        st.rerun()


if __name__ == "__main__":
    main()
