import ollama
import streamlit as st
from agent import agent,proactive
from storage import todo
from ui.common import MODEL, build_system_prompt, render_step

st.title(f"OpenClaw Protocol")

if "messages" not in st.session_state:
    st.session_state.messages = []
def open_ids() -> frozenset[int]:
    return frozenset(t["id"] for t in todo.list_todos("open"))


def run_proactive_check() -> None:
    task = proactive.pick_task(st.session_state.suggested_ids)
    if task is None:
        return
    with st.spinner("Agent is checking unfinished tasks..."):
        text = proactive.compose_message(MODEL, build_system_prompt(), task)
    st.session_state.suggested_ids.add(task["id"])
    st.session_state.messages.append({"role": "assistant", "content": text, "proactive": True})


# On start
if "proactive_started" not in st.session_state:
    st.session_state.proactive_started = True
    st.session_state.suggested_ids = set()
    st.session_state.last_open_ids = open_ids()
    run_proactive_check()

# tasks chenged
current_open = open_ids()
if current_open != st.session_state.last_open_ids:
    st.session_state.last_open_ids = current_open
    run_proactive_check()

chat_col, todo_col = st.columns([7, 3])

# --- Live To-Do Board ---
with todo_col:
    st.subheader("To-Do")

    with st.form("add_todo", clear_on_submit=True):
        new_title = st.text_input("New task", label_visibility="collapsed", placeholder="New task")
        if st.form_submit_button("Add") and new_title.strip():
            todo.add_todo(new_title.strip())

    open_todos = todo.list_todos("open")
    done_todos = todo.list_todos("done")

    if not open_todos:
        st.caption("There is no tasks")
    for t in open_todos:
        if st.checkbox(t["title"], key=f"todo_{t['id']}"):
            todo.complete_todo(t["id"])
            st.rerun()

    if done_todos:
        with st.expander(f"Done ({len(done_todos)})"):
            for t in done_todos:
                st.markdown(f"~~{t['title']}~~")

# --- Chat ---
with chat_col:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            if m.get("proactive"):
                st.caption("Proactive message")
            st.markdown(m["content"])

            if m.get("memories"):
                with st.expander(f"Used memories ({len(m['memories'])})"):
                    for mem in m["memories"]:
                        st.caption(f"[{mem['distance']}] {mem['text']}")

            if m.get("steps"):
                with st.expander(f"Thought process ({len(m['steps'])} steps)"):
                    for s in m["steps"]:
                        render_step(s)
            

prompt = st.chat_input("What's up?")
if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-10:]]
    st.session_state.messages.append({"role": "user", "content": prompt})

    with chat_col:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.status("Thinking...", expanded=True) as status:
                try:
                    result = agent.run_turn(MODEL, build_system_prompt(), history, prompt, on_step=render_step)
                except Exception as e:
                    status.update(label="Error", state="error")
                    st.error(f"Ollama error: {e}. Ollama opened?")
                    st.session_state.messages.pop()
                    st.stop()
                status.update(label="Done", state="complete", expanded=False)

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "steps": result["steps"], "memories": result["memories"]}
    )
    st.session_state.last_memories = result["memories"]
    st.session_state.last_context = result["context"]
    st.rerun()