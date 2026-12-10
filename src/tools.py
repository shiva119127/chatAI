from langchain_core.tools import tool
from tavily import TavilyClient
from src.config import TAVILY_API_KEY

_tavily_client = TavilyClient(api_key=TAVILY_API_KEY)


@tool
def add(a: float, b: float) -> float:
    """Add two numbers a and b."""
    return a + b


@tool
def sub(a: float, b: float) -> float:
    """Subtract b from a."""
    return a - b


@tool
def multiple(a: float, b: float) -> float:
    """Multiply two numbers a and b."""
    return a * b


@tool
def divide(a: float, b: float) -> float | str:
    """Divide a by b."""
    if b == 0:
        return "Error: Division by zero is not allowed."
    return a / b


@tool
def tavily_search(query: str) -> str:
    """Search the web using Tavily for up-to-date information."""
    response = _tavily_client.search(query=query, max_results=3)
    results = response.get("results", [])
    if not results:
        return "No search results found."
    formatted = []
    for item in results:
        title = item.get("title", "No Title")
        url = item.get("url", "")
        content = item.get("content", "")
        formatted.append(f"- {title} ({url}): {content}")
    return "\n".join(formatted)


TOOLS = [add, sub, multiple, divide, tavily_search]
