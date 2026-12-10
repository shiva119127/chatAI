from collections import Counter
from langchain_core.messages import HumanMessage
from src.graph import build_graph


def print_tool_summary(new_messages: list) -> None:
    """Print which tools were called and how many times in the current turn."""
    tool_counts = Counter()
    for msg in new_messages:
        for tc in getattr(msg, "tool_calls", []) or []:
            tool_counts[tc["name"]] += 1

    if tool_counts:
        total = sum(tool_counts.values())
        print(f"\n--- Tool Call Summary (Total: {total}) ---")
        for name, count in tool_counts.items():
            print(f"  - {name}: {count} time(s)")
    else:
        print("\n--- Tool Call Summary (Total: 0) ---")
        print("  - No tools called")


def main():
    app = build_graph()
    print("LangGraph ReAct ChatAI (Groq + Tavily + Math Tools)")
    print("Type 'exit' or 'quit' to stop.\n")

    messages = []
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        prev_len = len(messages)
        messages.append(HumanMessage(content=user_input))

        print("\nAI: ", end="", flush=True)
        for event in app.stream(
            {"messages": messages, "human_approved": False},
            stream_mode="updates",
        ):
            for node_name, output in event.items():
                if not output or "messages" not in output:
                    continue
                node_msgs = output["messages"]
                messages.extend(node_msgs)

                if node_name == "start":
                    last_msg = node_msgs[-1]
                    if not getattr(last_msg, "tool_calls", None) and last_msg.content:
                        print(last_msg.content, flush=True)
                elif node_name == "call_tool":
                    for tool_msg in node_msgs:
                        print(
                            f"\n[Tool Output - {tool_msg.name}]: {tool_msg.content}",
                            flush=True,
                        )
                    print("\nAI: ", end="", flush=True)

        print_tool_summary(messages[prev_len:])
        print()


if __name__ == "__main__":
    main()
