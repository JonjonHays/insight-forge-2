# 03 - PDF RAG with Chroma

Files:
- [`src/insight_forge/data/pdf_loader.py`](../src/insight_forge/data/pdf_loader.py) - chunking
- [`src/insight_forge/retrieval/pdf_vectorstore.py`](../src/insight_forge/retrieval/pdf_vectorstore.py) - Chroma build/load/query
- [`scripts/ingest_pdfs.py`](../scripts/ingest_pdfs.py) - one-shot ingestion CLI

## What "RAG" actually means here

RAG = Retrieval-Augmented Generation. The pattern is one sentence long:

> Before answering, fetch the most relevant snippets from a corpus and put them in the prompt.

That's it. The interesting decisions are *what's the corpus*, *how do you index it*, and *what counts as "most relevant"*.

For InsightForge:

- **Corpus**: the four PDFs in `data/raw/PDF Folder/` (BI methodology, Walmart sales analysis, time-series prediction, AI BI strategy).
- **Index**: a Chroma collection of OpenAI embeddings over ~1000-character chunks.
- **Relevance**: cosine similarity, top `k=4` chunks.

## Why Chroma

We picked it because:

- It persists to disk by default, no extra server.
- The `langchain_chroma` package gives you a clean integration.
- It plays well with both small (~hundreds of chunks) and medium (~hundreds of thousands) collections.

The two main alternatives:

- **FAISS** is in-memory by default; you'd have to handle persistence yourself.
- A hosted vector DB (Pinecone, Weaviate Cloud, Qdrant Cloud) is more powerful but needs an account and a network round-trip.

## Ingestion lifecycle

```mermaid
flowchart LR
    PDFs[PDF Folder] --> Discover[discover_pdfs]
    Discover --> Load[PyPDFLoader<br/>page-level Documents]
    Load --> Chunk[RecursiveCharacterTextSplitter<br/>1000 chars / 150 overlap]
    Chunk --> Embed[OpenAIEmbeddings<br/>text-embedding-3-small]
    Embed --> Store[Chroma collection<br/>data/processed/chroma_db]
```

Run with `python scripts/ingest_pdfs.py`. It's idempotent - rerunning replaces the collection.

## Querying

The agent never builds the store; it loads it via `get_pdf_retriever()`. That returns a `VectorStoreRetriever`, the same `BaseRetriever` interface our custom `SalesRetriever` implements - so the rest of the pipeline doesn't know or care which retriever is which.

## Why we don't use a similarity-score threshold

Cosine-distance thresholds are *fragile*: the same threshold that excludes garbage on one corpus is too strict on another. We instead pull a fixed `k=4` and rely on the prompt's "say I don't know if context is weak" rule (see `INSIGHT_SYSTEM` in `chains/prompts.py`). This trade-off matters when you tune.

## Notebook + tests

- Sandbox: [`notebooks/02_explore_pdfs.ipynb`](../notebooks/02_explore_pdfs.ipynb) experiments with chunk sizes and inspects raw embeddings.
- Tests: [`tests/test_pdf_loader.py`](../tests/test_pdf_loader.py) covers the discover/chunk path. Vector-store integration is tested informally via the notebook.
