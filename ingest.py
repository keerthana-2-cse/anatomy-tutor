"""Step 1: read your textbook PDFs and build a searchable index.

Put your own copies of the books in the books/ folder, then run:
    python ingest.py
Run it again whenever you add or change a PDF.
"""
import pathlib
import pickle

import fitz  # PyMuPDF
from sklearn.feature_extraction.text import TfidfVectorizer

BOOKS_DIR = pathlib.Path("books")
INDEX_FILE = pathlib.Path("index.pkl")
CHUNK = 900   # characters per piece
STEP = 700    # moves forward 700, so pieces overlap by 200


def pieces_from_pdf(path):
    doc = fitz.open(path)
    for page_no, page in enumerate(doc, start=1):
        text = " ".join(page.get_text().split())
        for start in range(0, len(text), STEP):
            piece = text[start:start + CHUNK]
            if len(piece) > 150:
                yield {"book": path.stem, "page": page_no, "text": piece}


def main():
    pdfs = sorted(BOOKS_DIR.glob("*.pdf"))
    if not pdfs:
        print("No PDFs found. Put your book PDFs in the books/ folder first.")
        return
    chunks = []
    for pdf in pdfs:
        before = len(chunks)
        chunks.extend(pieces_from_pdf(pdf))
        print(f"{pdf.name}: {len(chunks) - before} pieces")
        if len(chunks) - before < 20:
            print("  Very little text found. This may be a scanned PDF, which needs OCR first.")
    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    with open(INDEX_FILE, "wb") as f:
        pickle.dump({"chunks": chunks, "vectorizer": vectorizer, "matrix": matrix}, f)
    print(f"Saved index with {len(chunks)} pieces to {INDEX_FILE}")


if __name__ == "__main__":
    main()
