# Policy-Aware Support Copilot

A RAG (retrieval-augmented generation) assistant that answers questions **only from your documents**, cites the file and section it used, and says "I don't know" when nothing relevant is found.

Support teams often answer from scattered PDFs and old chats, and generic chatbots make up policies. This prototype keeps answers grounded in the company's own documents.

## Demo
![Demo screenshot](demo.png)

## Features
- Upload PDF, TXT or MD files from the web page and ask questions right away
- Answers cite the source file and section or page
- Refuses to answer when the documents don't contain the answer (similarity threshold)
- Retrieval evaluation script (hit rate @3)
- Falls back to showing the best matching text if the LLM is unavailable

## How it works
1. Documents are split into chunks (one per `## Section`, per PDF page, or about 800-character parts)
2. Chunks are embedded with Sentence-Transformers (`all-MiniLM-L6-v2`) and stored in a FAISS index
3. A question retrieves the top 3 chunks by cosine similarity
4. If the best score is below 0.30, the app says it doesn't know
5. Otherwise the chunks go to an LLM on Groq, which must answer only from that context

## Tech stack
Python, FastAPI, Uvicorn, Sentence-Transformers, FAISS, Groq API, pypdf

## Run it
    pip install -r requirements.txt
    set GROQ_API_KEY=your_key        (Windows)  |  export GROQ_API_KEY=your_key  (Mac/Linux)
    python app.py

The browser opens at http://127.0.0.1:8000. Get a free key at console.groq.com. Without a key the app still runs and shows the best matching text.

## Evaluate retrieval
    python eval.py

Result on the sample documents: **10/10 = 100% top-3 hit rate on a 10-question test set I wrote**

## Project structure
    app.py       FastAPI server and web page
    rag.py       chunking, embeddings, FAISS search, Groq answer
    eval.py      retrieval hit-rate test
    docs/        sample policy files (made up for demo purposes)

## Limitations
- Scanned (image-only) PDFs are not supported
- Chunking is size and section based; very long sections are split at word boundaries
- Prototype only, no authentication