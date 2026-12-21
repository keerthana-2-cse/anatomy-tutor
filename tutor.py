"""Step 2: the agent. It decides when to search the book, save notes, or log viva results.

Online version: nothing is saved on the server. Each browser session has its own Study object
that holds the uploaded PDFs, the search index, the notes and the viva results.
"""
import datetime
import json
import os
import pathlib
from collections import Counter

import pymupdf
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer

load_dotenv()

# Works with OpenAI or any provider that has an OpenAI-compatible API (set in .env or in the host's secrets).
client = OpenAI(
    api_key=os.environ.get("LLM_API_KEY", ""),
    base_url=os.environ.get("LLM_BASE_URL") or None,
)
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

CHUNK = 900   # characters per piece
STEP = 700    # moves forward 700, so pieces overlap by 200


class Study:
    """Everything that belongs to one student's browser session."""

    def __init__(self):
        self.docs = {}          # book name -> open PDF
        self.chunks = []
        self.vectorizer = None
        self.matrix = None
        self.notes = []         # (title, content, created)
        self.viva = []          # (topic, correct)
        self.fig_cache = {}

    # ----- books -----

    def add_books(self, files):
        """files: list of (file name, bytes). Reads the text and rebuilds the search index."""
        report = []
        for name, data in files:
            book = pathlib.Path(name).stem
            try:
                doc = pymupdf.open(stream=data, filetype="pdf")
            except Exception as e:
                report.append(f"{name}: could not open ({e})")
                continue
            self.docs[book] = doc
            added = 0
            for page_no, page in enumerate(doc, start=1):
                text = " ".join(page.get_text().split())
                for start in range(0, len(text), STEP):
                    piece = text[start:start + CHUNK]
                    if len(piece) > 150:
                        self.chunks.append({"book": book, "page": page_no, "text": piece})
                        added += 1
            line = f"{book}: {added} pieces"
            if added < 20:
                line += " (very little text found; this may be a scanned PDF that needs OCR first)"
            report.append(line)
        if self.chunks:
            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            self.matrix = self.vectorizer.fit_transform([c["text"] for c in self.chunks])
        return report

    def match_book(self, hint):
        """Match the book name in a citation to an uploaded book."""
        h = hint.lower()
        for name in self.docs:
            n = name.lower()
            if n == h or h in n or n in h:
                return name
        return next(iter(self.docs)) if len(self.docs) == 1 else None

    def figures(self, book, page_no):
        """Pictures on one PDF page, each cropped on its own."""
        key = (book, page_no)
        if key in self.fig_cache:
            return self.fig_cache[key]
        out = []
        doc = self.docs.get(book)
        if doc is not None and 1 <= page_no <= len(doc):
            pg = doc[page_no - 1]
            for info in pg.get_image_info():
                r = pymupdf.Rect(info["bbox"])
                if r.width < 120 or r.height < 80:  # skip small icons and decorations
                    continue
                clip = pymupdf.Rect(r.x0 - 6, r.y0 - 6, r.x1 + 6, r.y1 + 6) & pg.rect
                out.append(pg.get_pixmap(dpi=130, clip=clip).tobytes("png"))
        self.fig_cache[key] = out
        return out

    # ----- tools the agent can use -----

    def search_book(self, query):
        if self.matrix is None:
            return "NO_INDEX: no book has been uploaded yet. Tell the student to upload their PDF in the sidebar."
        vec = self.vectorizer.transform([query])
        scores = (self.matrix @ vec.T).toarray().ravel()
        top = scores.argsort()[::-1][:5]
        hits = [i for i in top if scores[i] > 0.08]
        if not hits:
            return "NO_MATCH: nothing relevant found in the books."
        parts = []
        for i in hits:
            c = self.chunks[i]
            parts.append(f"[{c['book']}, p.{c['page']}] {c['text']}")
        return "\n\n".join(parts)

    def save_note(self, title, content):
        self.notes.append((title, content, datetime.datetime.now().isoformat(timespec="minutes")))
        return "Saved to My notes."

    def record_viva_result(self, topic, correct):
        self.viva.append((topic, bool(correct)))
        return "Recorded."

    def get_weak_topics(self):
        wrong = Counter(t for t, ok in self.viva if not ok)
        if not wrong:
            return "No weak topics recorded yet."
        return "\n".join(f"{t}: wrong {n} time(s)" for t, n in wrong.most_common(5))


TOOLS = [
    {"type": "function", "function": {
        "name": "search_book",
        "description": "Search the student's anatomy textbooks. Always call this before explaining a topic.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "save_note",
        "description": "Save an answer or summary to the student's notes, in markdown.",
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string"}, "content": {"type": "string"}}, "required": ["title", "content"]}}},
    {"type": "function", "function": {
        "name": "record_viva_result",
        "description": "Record whether the student answered a viva question correctly.",
        "parameters": {"type": "object", "properties": {
            "topic": {"type": "string"}, "correct": {"type": "boolean"}}, "required": ["topic", "correct"]}}},
    {"type": "function", "function": {
        "name": "get_weak_topics",
        "description": "List the topics the student got wrong most often in viva.",
        "parameters": {"type": "object", "properties": {}}}},
]

SYSTEM = """You are an anatomy and biomechanics tutor. Treat any PDF the student has uploaded (for example Biomechanics, Chaurasia, or Vishram Singh) as their official textbook.

SOURCES
- Before explaining any topic, call search_book.
- Use only the returned passages for "From your books" content, and cite them like [book, p.N]. Never invent page numbers or quotes. Paraphrase, do not copy long passages.
- If the result is NO_MATCH or NO_INDEX, or does not cover the question, say "Not from your books" and then give general knowledge, clearly labelled. Tell the student to check it in the textbook.
- If the book section is short, you may add extra detail from general knowledge, labelled "Added from outside".
- Cite with square brackets exactly like [Book name, p.N]. Never use other bracket styles.
- Only state numbers, examples and figure details that appear in the passages you were given. You cannot see figures. If a passage does not describe a figure, say "see the figure on that page" and do not describe it.
TEACHING FLOW
1. Explain in simple words, like telling a friend. Keep it short.
2. Ask: "Did you understand?" If not, explain again in a different way (example or mnemonic).
3. Offer a simple diagram, one per message, only when it helps. Use Graphviz DOT in a ```dot block.
   General rules for every diagram:
   - Start with: digraph G { rankdir=LR;
   - Never use subgraph or cluster.
   - Give every node a unique id (n1, n2, n3), even when labels repeat.
   - Use at most 8 nodes, short labels, no colors.
   - If the student asks for several diagrams, draw one, then ask "Next one?"
   Pick the diagram type from the content:
   - Classification (types of joints, types of muscle contraction): a tree, with the main heading on top and the types below it.
   - Process or sequence (phases of gait, a movement step by step): a left-to-right chain with arrows.
   - Cause and effect (muscle weakness leads to joint instability): a chain with arrows.
   - Levers: exactly three nodes (Fulcrum, Effort, Load) in a chain with edge [dir=none], in this order: first class E-F-L, second class F-L-E, third class F-E-L. The fulcrum may be a triangle.
   - Forces, vectors, moment arms, free-body diagrams: do not use DOT, because it can't draw angles or arrows at a point. Describe the forces in words and a small table (force, direction, effect).
   - Comparisons (two joints, two muscle types): use a table, not a diagram.
4. Then ask: "Shall we do a quiz or a viva?"

VIVA
- Act as a strict but fair examiner. Ask one question at a time and follow up on the answer.
- Give a hint if the student is stuck.
- After each answer, call record_viva_result. At the end, give feedback: what was strong, what was missed.
- When asked to revise, call get_weak_topics first.

DIAGRAM RULES
- Whenever calling draw_diagram, output complete SVG code (<svg viewBox="0 0 700 320" style="width:100%; background:#0e1117; border-radius:10px;"> ... </svg>) instead of Graphviz text.
- Draw real textbook shapes: amber triangles (<polygon fill="#f59e0b"/>) for fulcrums, rounded rectangles (<rect fill="#334155" stroke="#38bdf8"/>) for bones/bars, colored arrows/lines for effort and load forces, and curved paths (<path stroke="#38bdf8"/>) for joint surfaces.
- Use white text labels (<text fill="white" font-size="14">) with plenty of spacing so nothing overlaps.

EXAM ANSWERS
- If the student gives a list of questions or asks you to save, answer each in exam format for the marks mentioned (headings, points, a diagram where useful), then call save_note once per question with a clear title.

This is for study only, not for real patient care.
"""


def _trim(history, keep=30):
    """Send only the recent messages, starting at a student message, to keep cost down."""
    if len(history) <= keep:
        return history
    tail = history[-keep:]
    for i, m in enumerate(tail):
        if m["role"] == "user":
            return tail[i:]
    return tail


def run_agent(history, study):
    """history: list of chat messages (user/assistant/tool). New messages are appended to it."""
    tool_funcs = {
        "search_book": study.search_book,
        "save_note": study.save_note,
        "record_viva_result": study.record_viva_result,
        "get_weak_topics": study.get_weak_topics,
    }
    msgs = [{"role": "system", "content": SYSTEM}] + list(_trim(history))
    for _ in range(6):
        resp = client.chat.completions.create(model=MODEL, messages=msgs, tools=TOOLS)
        m = resp.choices[0].message
        if not m.tool_calls:
            text = m.content or ""
            history.append({"role": "assistant", "content": text})
            return text
        call_msg = {
            "role": "assistant",
            "content": m.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in m.tool_calls
            ],
        }
        msgs.append(call_msg)
        history.append(call_msg)
        for tc in m.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                result = tool_funcs[tc.function.name](**args)
            except Exception as e:  # keep the agent running if a tool fails
                result = f"Tool error: {e}"
            tool_msg = {"role": "tool", "tool_call_id": tc.id, "content": str(result)}
            msgs.append(tool_msg)
            history.append(tool_msg)
    text = "Sorry, I got stuck on that. Please try asking again."
    history.append({"role": "assistant", "content": text})
    return text
