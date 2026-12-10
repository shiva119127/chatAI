import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


def get_llm(model: str = "openai/gpt-oss-120b", temperature: float = 0.0) -> ChatGroq:
    """Initialize and return the Groq ChatGroq LLM."""
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=model,
        temperature=temperature,
    )
