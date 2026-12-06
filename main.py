import streamlit as st
import ollama
from storage import memory
from ui.common import MODEL,render_settings_sidebar

st.set_page_config(page_title="OpenClaw", page_icon="🦀", layout="wide")


try:
    available = [m.model for m in ollama.list().models]
except Exception:
    st.error("Open Ollama")
    st.stop()

missing = [m for m in (MODEL, memory.EMBED_MODEL) if not any(a.startswith(m) for a in available)]
if missing:
    st.error("model isn't downloaded: " + ", ".join(missing) + "\n\n"
             + "\n".join(f"`ollama pull {m}`" for m in missing))
    st.stop()
pg = st.navigation([
    st.Page("ui/page_agent.py", title="Agent Interface", icon="💬", default=True),
    st.Page("ui/page_debug.py", title="Under the Hood", icon="🔍"),
])
render_settings_sidebar()
pg.run()