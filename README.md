# Anatomy tutor (starter)

An agentic study partner that answers from YOUR textbooks, draws simple diagrams, saves answers as notes, and runs viva.

## Setup (one time)
1. Install Python 3.10+.
2. Open a terminal in this folder and run: `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and put your API key in it (see the comments in the file for other providers).
4. Create a folder called `books` and put your own PDFs in it (for example `chaurasia.pdf`, `vishram_singh.pdf`).
5. Run: `python ingest.py` (reads the PDFs and builds the search index).

## Run
`streamlit run app.py`

## Try these
- "Explain the radial nerve"
- Paste 10 exam questions: "Answer these for 16 marks each and save them"
- "Start a viva on brachial plexus"
- "What are my weak topics?"

## Notes
- Scanned PDFs (photos of pages) need OCR first, or the index will be empty.
- The search is keyword-based (TF-IDF). If it misses things, the next upgrade is embeddings.
- Use the books for your own study only. Do not share or upload them.
- Answers can be wrong. Check important points in the textbook.
