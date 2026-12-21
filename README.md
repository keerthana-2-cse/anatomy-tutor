# Anatomy Tutor

An AI study tutor that answers from any textbook PDF you upload. It explains in simple words, cites page numbers, shows the book's figures, runs viva practice and saves notes.

**Live demo:** https://anatomy-tutor.onrender.com
(The first load can take 30 to 60 seconds on free hosting. Upload a text-based PDF, one chapter works best.)

## Features
- Answers from your book with page citations, or says "Not from your books"
- Shows the book's own figures and draws simple diagrams
- Viva mode with hints, weak-topic tracking and downloadable notes

## Future enhancements
- Semantic search with embeddings
- OCR for scanned books
- User accounts and a database to keep books and notes
- Reading text inside figures with a vision model
- Quiz scoring and a progress dashboard

## Tech
Python, Streamlit, PyMuPDF, scikit-learn (TF-IDF), LLM via Groq. Hosted on Render.

## Limitations (prototype)
- Free hosting: it sleeps when idle and has 512 MB memory, so upload one chapter at a time
- Text PDFs only (no OCR for scanned books)
- Nothing is saved on the server, so download your notes before closing

## Run locally
```bash
pip install -r requirements.txt
cp .env.example .env   # add your LLM_API_KEY
streamlit run app.py
```
