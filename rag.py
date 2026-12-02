"""Core RAG pipeline: load docs -> chunk -> embed -> FAISS search -> grounded answer."""
import glob
import logging
import os
import re

log = logging.getLogger("copilot.rag")

DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
EMBED_MODEL = "all-MiniLM-L6-v2"
GROQ_MODELS = [m for m in [os.getenv("GROQ_MODEL"), "openai/gpt-oss-20b", "openai/gpt-oss-120b",
                           "llama-3.3-70b-versatile", "llama-3.1-8b-instant"] if m]
_NOT_CHAT = ("whisper", "guard", "tts", "compound", "orpheus", "safeguard", "embed")
_working_model = None  # remembered once a model succeeds, so later questions are fast
MIN_SCORE = 0.30  # below this similarity we say "I don't know"
ALLOWED = (".txt", ".md", ".pdf")

SYSTEM_PROMPT = (
    "You are a document assistant. Answer ONLY using the context provided. "
    "If the answer is not in the context, reply exactly: I don't know based on the available documents. "
    "Keep the answer short and mention which section or page you used."
)


def _split_long(text, size=800, overlap=100):
    """Group paragraphs into chunks of about `size` characters; cut very long ones at word boundaries."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(p) > size:
            if cur:
                chunks.append(cur)
                cur = ""
            start = 0
            while start < len(p):
                end = min(start + size, len(p))
                if end < len(p):
                    space = p.rfind(" ", start, end)
                    if space > start + size // 2:
                        end = space
                chunks.append(p[start:end].strip())
                if end >= len(p):
                    break
                start = max(end - overlap, start + 1)
            continue
        if cur and len(cur) + len(p) + 1 > size:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}".strip()
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c]


def _read_pdf(path):
    from pypdf import PdfReader

    return [(i + 1, page.extract_text() or "") for i, page in enumerate(PdfReader(path).pages)]


def load_chunks():
    chunks = []
    for path in sorted(glob.glob(os.path.join(DOCS_DIR, "*"))):
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1].lower()
        if ext not in ALLOWED:
            continue
        try:
            if ext == ".pdf":
                for page_no, text in _read_pdf(path):
                    for n, part in enumerate(_split_long(text), 1):
                        label = f"Page {page_no}" + (f", part {n}" if n > 1 else "")
                        chunks.append({"source": name, "section": label, "text": part})
                continue
            with open(path, encoding="utf-8", errors="ignore") as f:
                text = f.read()
            if re.search(r"^## ", text, re.M):  # files written with "## Section" headings
                for part in re.split(r"\n(?=## )", text):
                    part = part.strip()
                    if not part:
                        continue
                    title, _, body = part.partition("\n")
                    title = title.lstrip("# ").strip()
                    if body.strip():
                        chunks.append({"source": name, "section": title, "text": f"{title}. {body.strip()}"})
            else:
                for n, part in enumerate(_split_long(text), 1):
                    chunks.append({"source": name, "section": f"Part {n}", "text": part})
        except Exception:
            log.exception("Could not read %s", name)
    return chunks


class Retriever:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(EMBED_MODEL)
        self.chunks = []
        self.index = None
        self.reload()

    def reload(self):
        """Re-read the docs folder and rebuild the FAISS index (called after upload/delete)."""
        import faiss

        self.chunks = load_chunks()
        if not self.chunks:
            self.index = None
            return
        vectors = self.model.encode(
            [c["text"] for c in self.chunks], normalize_embeddings=True
        ).astype("float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine on normalized vectors
        self.index.add(vectors)

    def search(self, question, k=3):
        if self.index is None:
            return []
        q = self.model.encode([question], normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [
            {**self.chunks[i], "score": round(float(s), 3)}
            for s, i in zip(scores[0], ids[0])
            if i != -1
        ]


_retriever = None


def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def answer(question, k=3):
    retriever = get_retriever()
    if retriever.index is None:
        return {"answer": "No documents loaded yet. Upload a PDF or text file first.", "sources": []}

    hits = retriever.search(question, k)
    sources = [{"source": h["source"], "section": h["section"], "score": h["score"]} for h in hits]

    if not hits or hits[0]["score"] < MIN_SCORE:
        return {"answer": "I don't know based on the available documents.", "sources": []}

    if not os.getenv("GROQ_API_KEY"):  # demo fallback so the app still runs without a key
        return {"answer": hits[0]["text"] + "\n\n(No GROQ_API_KEY set, showing the best matching text.)", "sources": sources}

    context = "\n\n".join(f"[{h['source']} / {h['section']}]\n{h['text']}" for h in hits)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    global _working_model
    last_err = None
    try:
        from groq import Groq

        client = Groq()
    except Exception as e:
        client, last_err = None, e

    def attempt(model):
        resp = client.chat.completions.create(model=model, temperature=0, messages=messages)
        return resp.choices[0].message.content.strip()

    if client is not None:
        candidates = [_working_model] if _working_model else list(GROQ_MODELS)
        tried = set()
        for model in candidates:
            tried.add(model)
            try:
                text = attempt(model)
                _working_model = model
                return {"answer": text, "sources": sources}
            except Exception as e:  # bad key, retired model, network, rate limit
                last_err = e
                log.warning("Groq model %s failed: %s", model, e)
                if model == _working_model:
                    _working_model = None
        try:  # last resort: ask Groq which models this key can use right now
            for m in client.models.list().data:
                if m.id in tried or any(x in m.id.lower() for x in _NOT_CHAT):
                    continue
                try:
                    text = attempt(m.id)
                    _working_model = m.id
                    log.info("Using Groq model %s", m.id)
                    return {"answer": text, "sources": sources}
                except Exception as e:
                    last_err = e
        except Exception as e:
            last_err = e
    msg = f"{type(last_err).__name__}: {last_err}"[:250]
    return {
        "answer": hits[0]["text"] + f"\n\n(AI answer unavailable: {msg}. Showing the best matching text instead.)",
        "sources": sources,
    }