# 00 - Overview & architecture

## What InsightForge is

A Business Intelligence assistant that can:

1. **Answer numeric questions** about a company's sales (CSV) deterministically.
2. **Ground recommendations and explanations** in BI literature retrieved from a small library of PDFs.
3. **Remember** the current chat turn-to-turn.
4. **Show** trends and segmentation through interactive charts.
5. **Be evaluated** with `QAEvalChain` so quality is a number, not a vibe.

Each capability maps to one requirement in the problem statement; see
[99_requirements_traceability.md](99_requirements_traceability.md).

## The big idea: dual-retrieval RAG

A traditional RAG system has one vector store. We have two retrieval paths:

```mermaid
flowchart LR
    User[User question] --> Router[Router]
    Router -->|numeric?| SalesRet[SalesRetriever - pandas]
    Router -->|conceptual?| PDFRet[Chroma over PDFs]
    SalesRet --> Chain[Insight chain - LCEL]
    PDFRet --> Chain
    Memory[Conversation memory] --> Chain
    Chain --> LLM[ChatOpenAI]
    LLM --> Answer
```

Why two? Because the questions a BI user asks are not all the same shape:

- *"What was Q3 revenue in the South?"* needs **exact arithmetic**, not a probabilistic guess.
- *"Why might the South be outperforming?"* needs **interpretive context** the CSV can't supply.

We use the right tool for each: pandas for the math, vector RAG for the prose. The LLM sees both and writes an answer that respects both.

## Why this design avoids common RAG pitfalls

- **No hallucinated numbers.** Every figure the LLM cites is computed by Python before being put in the prompt.
- **Cheap and fast.** Aggregations don't cost OpenAI tokens.
- **Debuggable.** When an answer is wrong you can ask: "did the router pick the wrong path?", "did the metric function compute the wrong number?", or "did the prompt mislead the model?". Each is testable in isolation.

## Where to go next

- To *use* the assistant: read [`README.md`](../README.md), set up
  `.env`, run the ingest script, then `streamlit run`.
- To *understand a layer*: start at [01_data_layer.md](01_data_layer.md)
  and walk forward.
- To see *which requirement is implemented where*: skip to
  [99_requirements_traceability.md](99_requirements_traceability.md).
