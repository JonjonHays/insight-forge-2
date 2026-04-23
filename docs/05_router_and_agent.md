# 05 - Router and agent

Files:
- [`src/insight_forge/retrieval/router.py`](../src/insight_forge/retrieval/router.py)
- [`src/insight_forge/agents/bi_agent.py`](../src/insight_forge/agents/bi_agent.py)

## What the router does

`route_query(query, sales_retriever, pdf_retriever)` decides which of the two retrievers to fire for a given question and returns the union of their `Document` lists.

Strategy:

- Detect *numeric intent* (keywords like "trend", "median", "by region").
- Detect *conceptual intent* (keywords like "why", "how should", "best practice").
- If neither fires, run **both** retrievers (LLMs are cheap to feed, missing context is expensive).

Returning `RoutedDocs(stats_docs=[...], pdf_docs=[...])` keeps the two streams separate so the prompt template can format them under their own headings - this matters for citation quality.

## Why not LangChain's `MultiRetrievalQAChain`

That class uses an LLM call to pick a retriever. Pros: smarter routing on long-tail questions. Cons: another LLM call on every turn, non-determinism, harder to test. Our rule-based router is the right starting point; the file is structured so swapping it later is one import change.

## What the agent does

`BIAgent.ask(question)` runs the four steps:

1. Route -> retrieve.
2. Load chat history from memory.
3. Invoke the insight chain.
4. Save the turn into memory.

That's the entire job. By keeping the agent thin we avoid both LangChain's `AgentExecutor` complexity and any "magic" the user has to learn.

```mermaid
sequenceDiagram
    participant U as User
    participant A as BIAgent
    participant R as Router
    participant SR as SalesRetriever
    participant PR as Chroma retriever
    participant M as Memory
    participant C as Insight chain
    participant LLM
    U->>A: ask("question")
    A->>R: route_query
    R->>SR: invoke (if numeric)
    R->>PR: invoke (if conceptual)
    R-->>A: RoutedDocs
    A->>M: load_history
    M-->>A: previous turns
    A->>C: invoke({question, stats_docs, pdf_docs, history})
    C->>LLM: chat completion
    LLM-->>C: text
    C-->>A: text
    A->>M: save_turn
    A-->>U: text
```

## Why a thin custom agent over `AgentExecutor`

`AgentExecutor` is for cases where the model itself decides which tool to call (ReAct loops, multi-step reasoning). We don't need that - the routing decision is structural, not reasoning-time. A small dataclass that owns the wiring is more honest about what's happening.

## Notebook + tests

- Sandbox: [`notebooks/03_retriever_sandbox.ipynb`](../notebooks/03_retriever_sandbox.ipynb) demonstrates the router on different question shapes.
- Tests: [`tests/test_router.py`](../tests/test_router.py) covers hint detection and (after you implement `route_query`) the routing decisions.
