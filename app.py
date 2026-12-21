"""Step 3: the screen. Run with:  streamlit run app.py"""
import os
import pathlib
import re

import streamlit as st

from tutor import Study, run_agent

st.set_page_config(page_title="Anatomy tutor", page_icon="🩺", layout="wide")

# Optional password. Set APP_PASSWORD in the host's secrets to turn it on.
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
if APP_PASSWORD and not st.session_state.get("authed"):
    st.title("Anatomy tutor")
    pw = st.text_input("Password", type="password")
    if pw:
        if pw == APP_PASSWORD:
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("Wrong password.")
    st.stop()

if "study" not in st.session_state:
    st.session_state.study = Study()
study = st.session_state.study

DOT_BLOCK = re.compile(r"```(?:dot|graphviz|svg)\s*\n(.*?)```", re.S)

# Matches [Book name, p.128] and also [Book name, p.128-130]
CITE = re.compile(r"[\[【]([^\[\]【】,]+),\s*pp?\.\s*(\d+)(?:\s*[-–]\s*(\d+))?[\]】]")

with st.sidebar:
    page = st.radio("Menu", ["Tutor", "My notes"])
    st.divider()
    st.subheader("Your book")
    uploads = st.file_uploader("Upload your textbook PDF", type="pdf", accept_multiple_files=True)
    new = [(f.name, f.getvalue()) for f in (uploads or []) if pathlib.Path(f.name).stem not in study.docs]
    if new:
        with st.spinner("Reading your book..."):
            st.session_state.report = study.add_books(new)
    for line in st.session_state.get("report", []):
        st.caption(line)
    if not study.docs:
        st.info("Upload a PDF to start. The tutor answers from it.")
    st.caption("Your PDF stays in memory for this session only and is not saved by this app. "
               "Upload only books you have the right to use.")


def show_pages(text):
    """Show only the book's figures from the pages the answer cites (plus the next page)."""
    seen = set()
    figures = []
    for book, start, end in CITE.findall(text):
        name = study.match_book(book.strip())
        if not name:
            continue
        first = int(start)
        last = min(int(end) if end else first, first + 2) + 1
        for p in range(first, last + 1):
            if (name, p) in seen:
                continue
            seen.add((name, p))
            for img in study.figures(name, p):
                figures.append((p, img))
    for p, img in figures:
        st.image(img, caption=f"Figure from book page {p}")


def show(text):
    """Show the reply; draw any diagram block as a real diagram."""
    st.markdown(DOT_BLOCK.sub("", text))
    for dot in DOT_BLOCK.findall(text):
        try:
            if dot.strip().startswith("<svg"):
                st.markdown(dot, unsafe_allow_html=True)
            else:
                st.graphviz_chart(dot)
        except Exception:
            st.code(dot)
    show_pages(text)


if page == "Tutor":
    st.title("Anatomy tutor")
    st.caption("Answers come from your books and are labelled. Check important points in the textbook.")
    if "history" not in st.session_state:
        st.session_state.history = []
    for m in st.session_state.history:
        if m["role"] in ("user", "assistant") and m.get("content"):
            with st.chat_message(m["role"]):
                show(m["content"])
    prompt = st.chat_input("Ask about a topic, paste exam questions, or say 'start a viva on brachial plexus'")
    if prompt:
        st.session_state.history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    reply = run_agent(st.session_state.history, study)
                    show(reply)
                except Exception as e:
                    st.error(f"Something went wrong: {e}")
else:
    st.title("My notes")
    st.caption("Notes stay while this tab is open. Download them before you close it.")
    notes = list(reversed(study.notes))
    if not notes:
        st.info("No saved notes yet. Ask the tutor to answer a question and save it.")
    for title, content, created in notes:
        with st.expander(f"{title}  ({created})"):
            show(content)
    if notes:
        everything = "\n\n---\n\n".join(f"# {t}\n\n{c}" for t, c, _ in notes)
        st.download_button("Download all notes", everything, file_name="anatomy_notes.md")
