import pandas as pd
import streamlit as st

from storage import memory
from ui.common import render_step

st.title("Under the Hood")

tab_wm, tab_ltm, tab_mono = st.tabs(["Working Memory", "Long-Term Storage", "Internal Monologue"])

# ---------- Working Memory ----------
with tab_wm:
    ctx = st.session_state.get("last_context")
    if not ctx:
        st.info("There is no requests here.")
    else:
        c1, c2 = st.columns(2)
        c1.metric("Messages in context", len(ctx))
        c2.metric("≈ Tokens", sum(len(m["content"]) for m in ctx) // 4)
        st.caption("Last prompt")

        icons = {"system": "⚙️", "user": "👤", "assistant": "🤖"}
        for i, m in enumerate(ctx):
            with st.expander(f"{icons.get(m['role'], '•')} {i}. {m['role']} ({len(m['content'])} chars)",
                             expanded=(m["role"] == "system")):
                st.code(m["content"], language=None, wrap_lines=True)

        with st.expander("Raw JSON"):
            st.json(ctx)

# ---------- Long-Term Storage ----------
with tab_ltm:
    items = memory.list_all()
    st.metric("Stored chunks", len(items))

    if items:
        df = pd.DataFrame(items).reindex(columns=["text", "type", "created_at", "id"])
        df = df.sort_values("created_at", ascending=False)
        st.dataframe(df, use_container_width=True, hide_index=True)

        col1, col2 = st.columns([4, 1])
        texts = dict(zip(df["id"], df["text"]))
        to_delete = col1.selectbox("Delete a memory", options=list(texts), format_func=texts.get)
        if col2.button("Delete", use_container_width=True):
            memory.delete(to_delete)
            st.rerun()
        if st.button("🧹 Clear all memories"):
            memory.clear()
            st.rerun()

    st.subheader("Last retrieval")
    last = st.session_state.get("last_memories")
    if last:
        st.dataframe(pd.DataFrame(last)[["text", "distance"]], hide_index=True, use_container_width=True)
    else:
        st.caption("There was no remembering.")

    st.subheader("Relevance explorer")
    q = st.text_input("Test query", placeholder="e.g. what food do I like?")
    if q:
        hits = memory.search(q, k=10, max_distance=2.0) 
        if hits:
            df_hits = pd.DataFrame(hits)[["text", "distance"]]
            df_hits["in prompt"] = df_hits["distance"] <= memory.RELEVANT_DISTANCE
            st.dataframe(df_hits, hide_index=True, use_container_width=True)
            st.bar_chart(df_hits.set_index("text")["distance"])
            st.caption(f"lower -> more relevant ≤ {memory.RELEVANT_DISTANCE}.")
        else:
            st.caption("Empty")

# ---------- Internal Monologue ----------
with tab_mono:
    msgs = st.session_state.get("messages", [])
    turns = [
        (msgs[i - 1]["content"] if i > 0 and msgs[i - 1]["role"] == "user" else "", m)
        for i, m in enumerate(msgs)
        if m["role"] == "assistant" and m.get("steps")
    ]
    if not turns:
        st.info("There is no thoughts out here")

    for n, (user_msg, m) in reversed(list(enumerate(turns, 1))):
        with st.expander(f"Turn {n}: {user_msg[:70]}", expanded=(n == len(turns))):
            for j, s in enumerate(m["steps"], 1):
                st.markdown(f"**Step {j}**")
                render_step(s)
                if s.get("raw"):
                    st.code(s["raw"], language="json", wrap_lines=True)
                if s.get("error"):
                    st.error(s["error"][:500])
            st.markdown(f"**Final answer:** {m['content']}")