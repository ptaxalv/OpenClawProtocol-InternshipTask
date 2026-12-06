import streamlit as st

MODEL = "llama3.2:3b"

DEFAULTS = {
    "user_name": "Nikita",
    "user_info": "Developer, preparing a test task.",
    "agent_name": "Claw",
    "agent_role": "Grumpy Coder",
    "instructions": "Answer briefly. Be sarcastic but helpful.",
}


def render_settings_sidebar() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)

    with st.sidebar:
        st.title("Settings")
        with st.expander("User Profile", expanded=True):
            st.text_input("Name", key="user_name")
            st.text_area("About you", key="user_info")
        with st.expander("Agent Persona", expanded=True):
            st.text_input("Agent name", key="agent_name")
            st.text_input("Role", key="agent_role")
            st.text_area("System instructions", key="instructions")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []


def build_system_prompt() -> str:
    s = st.session_state
    return (
        f"You are {s.agent_name}, acting as: {s.agent_role}.\n"
        f"Stay in character in every reply.\n\n"
        f"## User\nName: {s.user_name}\nInfo: {s.user_info}\n\n"
        f"## Instructions\n{s.instructions}"
    )


def render_step(s: dict) -> None:
    if s.get("thought"):
        st.markdown(f"**Thought:** {s['thought']}")
    if s["action"] != "final_answer":
        st.markdown(f"**Action:** `{s['action']}` ← {s['input']}")
        st.caption(f"Observation: {s.get('observation', '')[:300]}")
    if not s.get("parse_ok", True):
        st.caption("Model returned invalid JSON, used raw text as answer.")