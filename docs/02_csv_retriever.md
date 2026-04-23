# 02 - Custom CSV retriever

Files:
- [`src/insight_forge/retrieval/sales_metrics.py`](../src/insight_forge/retrieval/sales_metrics.py) - pure pandas math
- [`src/insight_forge/retrieval/sales_retriever.py`](../src/insight_forge/retrieval/sales_retriever.py) - LangChain `BaseRetriever` wrapping the math
- [`src/insight_forge/retrieval/base.py`](../src/insight_forge/retrieval/base.py) - shared helpers

## What this layer is for

Every numeric thing the assistant says ends up as a call into one of the functions in `sales_metrics.py`. The retriever is a thin adapter that turns a natural-language question into a function call and wraps the result in `Document` objects so it plugs into the rest of LangChain.

## Why two files instead of one

`sales_metrics.py` is **pure pandas, no LangChain**. That means:

- It's trivially unit-testable (see `tests/test_sales_metrics.py`).
- The visualization layer can call the same functions without going through a retriever.
- If we ever rip out LangChain, the math survives.

`sales_retriever.py` is the LangChain-aware glue. It has a tiny rule-based classifier (`_classify_query`) and a per-intent dispatch.

This split is the canonical *core vs. shell* (or *functional core, imperative shell*) pattern.

## Why a custom retriever instead of `create_pandas_dataframe_agent`

Three reasons, in increasing importance:

1. **Cost.** The pandas agent calls the LLM once just to figure out which aggregation to run. We do that for free with rules.
2. **Determinism.** Same question -> same code path -> same answer. Pandas agents will sometimes write different code on different runs.
3. **Safety.** Pandas agents `exec()` LLM-generated Python on your DataFrame. Fine for a prototype, terrifying for anything closer to production.

The course problem statement explicitly says *"develop a custom retriever to extract relevant statistics"*. The whole point of the exercise is to internalize the pattern.

## How `_classify_query` works

A simple keyword check. Five intents (`time`, `product`, `region`, `demographics`, `stats`) plus a `headline` fallback. The order matters: more specific intents come first so e.g. *"std dev of product sales"* resolves to `stats` rather than `product`.

When you outgrow rules, swap this function for an LLM classifier without touching `sales_metrics.py` or the rest of the pipeline.

## Why each handler builds a `Document`

LangChain chains are uniform: they take `list[Document]` and that's it. By giving every handler the same return type we keep the insight chain (chapter 04) simple - it doesn't care whether a `Document` came from pandas or from Chroma; it just formats it into the prompt.

The `metadata["payload"]` slot lets the chart code recover the raw numbers without re-parsing the page content.

## Notebook + tests

- Sandbox: [`notebooks/03_retriever_sandbox.ipynb`](../notebooks/03_retriever_sandbox.ipynb).
- Math tests: [`tests/test_sales_metrics.py`](../tests/test_sales_metrics.py).
- Wiring tests: [`tests/test_sales_retriever.py`](../tests/test_sales_retriever.py).
