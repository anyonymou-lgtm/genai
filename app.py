"""
GenAI Chatbot — Streamlit entry point.

Demonstrates:
  • LLM API integration (OpenAI-compatible)
  • Prompt engineering (prompts/system_prompt.txt)
  • Retrieval-Augmented Generation (rag/knowledge_base.txt)
  • Tools & Agents (tools/custom_tools.py, function calling)
"""

import os
import json
from pathlib import Path

import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

from tools.custom_tools import TOOL_REGISTRY, TOOLS_SPEC

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
BASE_DIR = Path(__file__).resolve().parent


# ---------- Helpers ----------
def load_system_prompt() -> str:
    path = BASE_DIR / "prompts" / "system_prompt.txt"
    return path.read_text(encoding="utf-8").strip() if path.exists() else "You are a helpful assistant."


def to_dict_msg(msg) -> dict:
    """Convert an OpenAI ChatCompletionMessage to a plain dict for session_state."""
    d = {"role": msg.role, "content": msg.content}
    if getattr(msg, "tool_calls", None):
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
    return d


# ---------- Agent loop (LLM + tool calling) ----------
def chat_with_tools(messages: list, client: OpenAI, max_steps: int = 5) -> str:
    for _ in range(max_steps):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS_SPEC,
            tool_choice="auto",
        )
        msg = resp.choices[0].message

        # No more tool calls → final answer
        if not msg.tool_calls:
            return msg.content or ""

        # Append the assistant's tool-call message
        messages.append(to_dict_msg(msg))

        # Execute each requested tool
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}
            fn = TOOL_REGISTRY.get(fn_name)
            result = fn(**args) if fn else f"Unknown tool: {fn_name}"
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })

    return "I hit the maximum number of tool iterations. Please try a simpler question."


# ---------- Streamlit UI ----------
st.set_page_config(page_title="GenAI Chatbot", page_icon="🤖", layout="wide")
st.title("🤖 GenAI Chatbot")
st.caption("LLM API · Prompt Engineering · RAG · Tools & Agents")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("⚠️ Set `OPENAI_API_KEY` in your environment or Hugging Face Repository secrets.")
    st.stop()

client = OpenAI(
    api_key=api_key,
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)

# ---- Session state ----
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": load_system_prompt()}
    ]

# ---- Sidebar ----
with st.sidebar:
    st.markdown("### Features")
    st.markdown(
        "- **LLM API** — OpenAI-compatible\n"
        "- **Prompt engineering** — `prompts/system_prompt.txt`\n"
        "- **RAG** — `rag/knowledge_base.txt`\n"
        "- **Tools** — calculator, current time, KB search"
    )
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = [
            {"role": "system", "content": load_system_prompt()}
        ]
        st.rerun()

# ---- Render history ----
for m in st.session_state.messages:
    role = m.get("role")
    content = m.get("content")
    if role == "user" and content:
        with st.chat_message("user"):
            st.markdown(content)
    elif role == "assistant" and content:
        with st.chat_message("assistant"):
            st.markdown(content)

# ---- Chat input ----
if prompt := st.chat_input("Ask me anything…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            answer = chat_with_tools(st.session_state.messages, client)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
