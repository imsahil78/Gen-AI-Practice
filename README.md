# Gen AI Full 🎭

My Generative AI learning journey in code: from first chat models to prompt templates,
structured output, LCEL runnables, tools, agents and a complete RAG (Retrieval-Augmented
Generation) project. Everything is built with [LangChain](https://www.langchain.com/) and
Google Gemini, in plain Python scripts and Streamlit apps.

## Learning path and project structure

The folders follow the order in which the topics were learned.

| # | Topic | Folder | What is inside |
|---|-------|--------|----------------|
| 1 | Chat models | `chat_models/` | `UI.py` Streamlit chatbot ("Funny AI Agent"), `chatbot.py` terminal chatbot with memory, `chat.py` one-shot prompt, `hugging_face.py` Hugging Face model, `mistral_chatbot.py` Mistral chatbot |
| 2 | Embeddings | `embedding_models/` | `embedding.py` Google embedding example |
| 3 | Prompt templates | `prompt_templates/` | `temp.py` reusable `ChatPromptTemplate` that extracts movie info |
| 4 | Structured output | `pydantic_models/` | `movie_extractor.py` extracts a movie into a validated Pydantic model |
| 5 | Runnables (LCEL) | `runnables/` | `seq_runnable.py` sequential chain, `parallel_runnable.py` `RunnableParallel`, `runnable_pass_through.py` `RunnablePassthrough` |
| 6 | Custom tools | `custom_tools/` | `basic.py` the `@tool` decorator, `tool_calling.py` one tool, `multiple_tool_calling.py` several tools |
| 7 | Built-in tools | `built_in_tools/` | `news_summerizer.py` Tavily search + summary chain |
| 8 | Agents | `agents/` | `agents.py` hand-written agent loop with human approval, `automate_agent.py` `create_agent` with approval middleware, `city_intelligence.py` Streamlit app (weather + news tools) |
| 9 | RAG | `rag/` | See below |

### RAG (`rag/`)

```
rag/
├── rag_ui.py          # Streamlit "AI Document Assistant": upload a .txt/.pdf and chat with it
├── main.py            # Terminal RAG chatbot over doc_loader/notes.txt
├── doc_loader/        # Loaders (text.py, pdf.py, website.py) + sample files
├── txt_splitter/      # char_based.py, recurssive_based.py, token_based.py
├── vector stores/     # db.py: persistent Chroma database
└── retriver/          # mmr.py, multi_query.py
```

## Features

- Streamlit apps with custom dark themes and session memory
- Tool calling and agents with **human-in-the-loop approval** before a tool runs
- RAG pipeline: loaders, three text splitters, Chroma vector store, similarity / MMR /
  multi-query retrievers
- Document chat app: files are indexed once and kept in a temporary file, never saved in the project
- Friendly error messages for missing API keys and failed requests (in the Streamlit apps)
- API keys live only in a local `.env` file, never in the code

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- API keys for the providers you want to use (see the table below). A Google Gemini key is
  enough for most scripts.

> **Note:** `sentence-transformers` (used by `rag/retriver/*.py`) installs PyTorch, so the
> first install is a large download (roughly 200 MB on Windows, up to a few GB on Linux because
> of CUDA libraries). Those scripts also download an embedding model on their first run.

## Installation

```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 1. Configure your API keys (`.env`)

There is **one** `.env` file at the project root; every folder reads it. Create it from the template:

```bash
# macOS / Linux
cp .env.example .env
# Windows (PowerShell)
Copy-Item .env.example .env
```

Open `.env` and replace each placeholder with your real key. **Never commit `.env`**; it is
already listed in `.gitignore`.

| Variable                   | Needed for                                                    | Get it |
| -------------------------- | ------------------------------------------------------------- | ------ |
| `GOOGLE_API_KEY`           | Almost everything (Gemini chat and embeddings)                | <https://aistudio.google.com/app/apikey> |
| `TAVILY_API_KEY`           | `agents/`, `built_in_tools/news_summerizer.py`                | <https://app.tavily.com> |
| `OPENWEATHER_API_KEY`      | Weather tool in `agents/`                                     | <https://openweathermap.org/api> |
| `MISTRAL_API_KEY`          | `chat_models/mistral_chatbot.py`                              | <https://console.mistral.ai> |
| `HUGGINGFACEHUB_API_TOKEN` | `chat_models/hugging_face.py`                                 | <https://huggingface.co/settings/tokens> |
| `GROQ_API_KEY`             | Not used by any script (optional)                             | |

### 2. Install dependencies

```bash
# Option A: uv (recommended)
uv sync

# Option B: pip
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Run everything from the project root. With pip, drop the `uv run` prefix (virtual environment activated).

**Streamlit apps**

```bash
uv run python -m streamlit run chat_models/UI.py            # Funny AI Agent chatbot
uv run python -m streamlit run agents/city_intelligence.py  # City Intelligence (weather + news)
uv run python -m streamlit run rag/rag_ui.py                # AI Document Assistant (RAG)
```

**Chat models, prompts and structured output**

```bash
uv run python chat_models/chatbot.py
uv run python chat_models/chat.py
uv run python chat_models/hugging_face.py
uv run python chat_models/mistral_chatbot.py
uv run python embedding_models/embedding.py
uv run python prompt_templates/temp.py
uv run python pydantic_models/movie_extractor.py
```

**Runnables, tools and agents**

```bash
uv run python runnables/seq_runnable.py
uv run python runnables/parallel_runnable.py
uv run python runnables/runnable_pass_through.py

uv run python custom_tools/basic.py
uv run python custom_tools/tool_calling.py
uv run python custom_tools/multiple_tool_calling.py
uv run python built_in_tools/news_summerizer.py

uv run python agents/agents.py            # type "exit" to quit; approve each tool call
uv run python agents/automate_agent.py
```

**RAG scripts**

```bash
uv run python rag/main.py                              # terminal RAG chat (type 0 to quit)
uv run python rag/doc_loader/text.py
uv run python rag/doc_loader/pdf.py
uv run python rag/doc_loader/website.py
uv run python rag/txt_splitter/char_based.py
uv run python rag/txt_splitter/recurssive_based.py
uv run python rag/txt_splitter/token_based.py
uv run python "rag/vector stores/db.py"                # creates rag/chroma-db (git-ignored)
uv run python rag/retriver/mmr.py
uv run python rag/retriver/multi_query.py
```

## Security

- `.env` and every `.env.*` file except `.env.example` are git-ignored. Do not remove those rules.
- Never paste API keys into code, notebooks, issues or commits. Read them with `os.getenv()`.
- Generated vector databases (`chroma-db/`), PDFs saved directly in `rag/`, uploads, local
  databases, credential files and model weights are git-ignored.
- The weather tool calls OpenWeather over HTTPS, passes the key as a request parameter and never
  prints request URLs or error details, so the key cannot end up in terminal output or logs.
- Keep personal documents (resumes) and copyrighted books out of the project folder. Use only
  files you have the right to publish as sample documents for the RAG examples.
- If a key was ever committed or shared, revoke it and create a new one.

## License

Add a license of your choice (for example MIT) before publishing.
