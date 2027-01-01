"""
Tools and RAG utilities for the GenAI Chatbot.
Each function here is exposed to the LLM via function calling.
"""

import math
import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


# ---------- RAG ----------
def load_knowledge_base() -> str:
    """Load the local knowledge base text file."""
    path = BASE_DIR / "rag" / "knowledge_base.txt"
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def simple_retrieve(query: str, knowledge: str, top_k: int = 3) -> str:
    """
    Keyword-overlap retrieval over paragraph chunks.
    Swap this for a vector DB (FAISS, Chroma) to upgrade later.
    """
    if not knowledge:
        return ""
    chunks = [c.strip() for c in knowledge.split("\n\n") if c.strip()]
    query_words = set(query.lower().split())
    scored = []
    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        overlap = len(query_words & chunk_words)
        if overlap:
            scored.append((overlap, chunk))
    scored.sort(reverse=True, key=lambda x: x[0])
    return "\n\n".join(chunk for _, chunk in scored[:top_k])


# ---------- Tools exposed to the LLM ----------
def calculator(expression: str) -> str:
    """Safely evaluate a mathematical expression."""
    try:
        allowed = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        result = eval(expression, {"__builtins__": {}}, allowed)  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


def get_current_time() -> str:
    """Return the current local date and time."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def search_knowledge_base(query: str) -> str:
    """Search the internal knowledge base for relevant facts."""
    kb = load_knowledge_base()
    return simple_retrieve(query, kb) or "No relevant information found in the knowledge base."


# ---------- Registry (name -> callable) ----------
TOOL_REGISTRY = {
    "calculator": calculator,
    "get_current_time": get_current_time,
    "search_knowledge_base": search_knowledge_base,
}


# ---------- OpenAI function-calling schema ----------
TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a mathematical expression such as '2+2' or 'sqrt(16)'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "The math expression."}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time as a string.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search the internal knowledge base (RAG) for relevant facts about Codomax, RAG, deployment, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."}
                },
                "required": ["query"],
            },
        },
    },
]
