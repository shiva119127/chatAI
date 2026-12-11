import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def _get_secret(key: str) -> str | None:
    value = os.getenv(key)
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(key)
    except Exception:
        return None


GROQ_API_KEY = _get_secret("GROQ_API_KEY")
TAVILY_API_KEY = _get_secret("TAVILY_API_KEY")

# Configure LangSmith tracing (works with both .env and Streamlit st.secrets)
for _ls_key, _ls_default in (
    ("LANGCHAIN_TRACING_V2", "true"),
    ("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com"),
    ("LANGCHAIN_API_KEY", None),
    ("LANGCHAIN_PROJECT", "chatai"),
):
    _val = _get_secret(_ls_key) or _ls_default
    if _val:
        os.environ[_ls_key] = str(_val)


def get_llm(model: str = "openai/gpt-oss-120b", temperature: float = 0.0) -> ChatGroq:
    """Initialize and return the Groq ChatGroq LLM."""
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=model,
        temperature=temperature,
    )
