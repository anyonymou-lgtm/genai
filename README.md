# Generative AI Chatbot – LLM API, RAG, Tools & Agents

A demonstrator chatbot application built to showcase integration of a Large Language Model (LLM) API, prompt engineering, Retrieval‑Augmented Generation (RAG), and tool/agent capabilities.

## 🔧 Architecture

The system follows a modular flow:

1. **User Interface** → Streamlit/FastAPI chat window.
2. **LLM API Integration** → Calls OpenAI/Anthropic/Gemini API with system prompts.
3. **Prompt Engineering** → Centralised prompt templates in `prompts/` (e.g., `system_prompt.txt`).
4. **RAG Module** → Retrieves relevant chunks from `rag/knowledge_base.txt` and injects them into the prompt.
5. **Tools / Agents** → Custom tools in `tools/custom_tools.py` (e.g., calculator, web search, database lookup) are exposed to the LLM for function calling.

![Architecture Diagram](architecture.png)

## 🚀 Quick Start (Local)

```bash
git clone https://github.com/YOUR_USERNAME/genai-chatbot.git
cd genai-chatbot
pip install -r requirements.txt
cp .env.example .env   # Add your LLM API key
streamlit run app.py   # or: uvicorn app:app --reload
