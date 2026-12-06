# OpenClaw — Local Agent (Streamlit + Ollama)

A prototype of an autonomous local AI agent. It has a configurable persona, short- and long-term
memory, tools (web search and a to-do list), a ReAct reasoning loop and proactive reminders.
The LLM runs locally through [Ollama](https://ollama.com).

---

## Quick start

### 1. Install dependencies

**Requirements**
- Python **3.10+** (tested on 3.11)
- [Ollama](https://ollama.com/download) installed and running

**Option A — conda**
```bash
conda create -n openclaw python=3.11
conda activate openclaw
pip install -r requirements.txt
```

**Option B — venv**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Pull the Ollama models

Make sure Ollama is running (the Ollama app is open, or run `ollama serve`), then pull the two models:

```bash
ollama pull llama3.2:3b        # chat + reasoning model
ollama pull nomic-embed-text   # embeddings for long-term memory
```

Check that both are available:
```bash
ollama list
```

> **Using another model.** Any Ollama chat model works, for example `ollama pull llama3`,
> `ollama pull mistral` or `ollama pull gemma2:2b`. Change `MODEL` in `common.py`.
> `llama3.2:3b` is the default because it runs well on a laptop without a powerful GPU.

### 3. Run the app

```bash
streamlit run main.py
```

The app opens at http://localhost:8501.

On startup the app checks that Ollama is reachable and that both models are pulled.
If something is missing, it shows a message with the exact command to fix it.