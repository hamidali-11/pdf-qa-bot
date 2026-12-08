"""Streamlit front end for the PDF Q&A bot."""
import streamlit as st

from rag import build_index, answer

st.set_page_config(page_title="Chat with Your Documents", page_icon="📄")
st.title("📄 Chat with Your Documents")
st.caption("PDF upload karo aur sawal poochho. Jawab page number ke saath milega.")

# ---------- Sidebar ----------
st.sidebar.header("Settings")
files = st.sidebar.file_uploader(
    "PDF upload karo", type="pdf", accept_multiple_files=True
)
chunk_size = st.sidebar.slider("Chunk size", 300, 1500, 800, step=100)
overlap = st.sidebar.slider("Overlap", 0, 400, 150, step=50)
top_k = st.sidebar.slider("Top-K chunks", 1, 8, 4)

if st.sidebar.button("Process Documents"):
    if not files:
        st.sidebar.warning("Pehle kam az kam ek PDF upload karo.")
    else:
        try:
            with st.spinner("Documents process ho rahe hain..."):
                col, n = build_index(files, chunk_size, overlap)
            st.session_state.col = col
            st.session_state.messages = []
            st.sidebar.success(f"Ready! {n} chunks bane. Ab sawal poochho.")
        except Exception as e:
            st.sidebar.error(str(e))

if st.sidebar.button("Chat clear karo"):
    st.session_state.messages = []

# ---------- Chat ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"📌 **{s['source']}**, page {s['page']}")
                    st.caption(s["text"][:300] + "...")

if q := st.chat_input("Apna sawal likho..."):
    if "col" not in st.session_state:
        st.warning("Pehle PDF upload karke 'Process Documents' dabao.")
    else:
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Soch raha hoon..."):
                    ans, sources = answer(st.session_state.col, q, history, k=top_k)
                st.markdown(ans)
                with st.expander("Sources"):
                    for s in sources:
                        st.markdown(f"📌 **{s['source']}**, page {s['page']}")
                        st.caption(s["text"][:300] + "...")
                st.session_state.messages.append(
                    {"role": "assistant", "content": ans, "sources": sources}
                )
            except Exception as e:
                st.error(f"Error: {e}")
