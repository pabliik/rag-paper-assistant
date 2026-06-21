# RAG Research Assistant

A retrieval-augmented generation (RAG) system that answers questions about a corpus
of foundational NLP papers, with page-level citations and an honest "I don't know"
when the answer isn't in the documents.

---

## What it does

- Loads a set of PDF papers, splits them into overlapping chunks, embeds them locally,
  and stores the vectors in a FAISS index.
- At query time, retrieves the most relevant chunks and asks an LLM to answer **using
  only those chunks**, citing the page numbers it used.
- Refuses to answer when nothing relevant is retrieved — it does not fall back on the
  LLM's own knowledge.

**Corpus:** Attention Is All You Need, BERT, Word2Vec (Efficient Estimation of Word
Representations), and the original RAG paper — 59 pages, 267 chunks.

## Architecture

```
INGESTION (run once)                QUERY (per question)
  PDFs                                question
   → load (PyPDFLoader)                → embed (same MiniLM model)
   → chunk (1000 chars, 200 overlap)   → search FAISS (k nearest)
   → embed (MiniLM, local)             → relevance threshold check
   → store (FAISS, saved to disk)      → grounded prompt → Gemini → cited answer
```

The two phases connect only through the saved `faiss_index/` folder. Ingestion
(`ingest.py`) builds it; the app (`app.py`) only reads it.

## Stack

| Component | Choice | Why |
|-----------|--------|-----|
| Embeddings | `all-MiniLM-L6-v2` (local) | Free, no API, no rate limits on indexing |
| Vector store | FAISS | Fast local similarity search |
| LLM | Gemini 2.5 Flash | Free tier, used only for generation |
| UI | Streamlit | Simple interactive demo + source panel |
| Orchestration | LangChain | Loaders, splitter, vector store wrappers |

## Design decisions

- **Chunk size (1000) / overlap (200):** bias toward focused chunks so each embedding
  is sharp rather than a blurry average of many subtopics; overlap prevents losing a
  sentence split across a boundary.
- **k = 5:** chosen empirically — k=3 missed the relevant chunk on a test question, k=5
  retrieved it. Smallest k that reliably includes the needed chunk.
- **Relevance threshold = 1.3:** chosen from the observed gap between in-corpus
  (~1.0 L2 distance) and out-of-corpus (~1.55) questions. Rejects out-of-corpus
  questions *before* calling the LLM. Calibrated on a small sample — would benefit
  from a larger validation set.
- **Grounded prompt:** instructs the model to answer only from retrieved context,
  cite pages, and refuse if the answer isn't present.

## Known limitations

- **Tables flatten on extraction:** PDF→text loses 2-D table structure, so precise
  table/number lookups are the weakest case.
- **Vocabulary-dependent retrieval:** a query using terms absent from the corpus
  retrieves poorly (e.g. "word2vec" matches weakly because the paper says "skip-gram"
  / "CBOW"). Query rewriting or hybrid (keyword + semantic) search would address this.
- **Threshold calibrated on few examples** — illustrative, not rigorously validated.
- **Naive top-k ranking:** a lexically-similar but off-topic chunk can outrank the
  relevant one. A cross-encoder reranker (retrieve wider, re-score, keep top few) is
  the natural next step.

## Next steps

- Add a reranker to fix top-k ranking quality.
- Hybrid search (BM25 + semantic) for exact-term queries.
- Larger eval set to properly validate the relevance threshold.

## How to run

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. add your Gemini key to a .env file
echo "GEMINI_API_KEY=your_key_here" > .env

# 3. put PDFs in data/, then build the index (run once)
python ingest.py

# 4. launch the app
streamlit run app.py
```

## Evaluation

| Question | Type | Expected | Result |
|----------|------|----------|--------|
| What is positional encoding? | in-corpus | cited answer | ✅ answered, cited p.6 |
| What is the capital of France? | out-of-corpus | refusal | ✅ refused (dist 1.5+) |
| What is word2vec? | in-corpus | cited answer | ✅ answered, cited p.12 |
| How does skip-gram work? | in-corpus | cited answer | ✅ answered, cited p.15 |
| What is the capital of Germany? | out-of-corpus | refusal | ✅ refused (dist 1.6+) |