# InsightForge - Guided Walkthrough

This is the **table of contents** for learning the project. Each chapter is a
self-contained explanation of one architectural layer, with links to the
files you'll be reading and editing.

## How to use this walkthrough

1. Read the chapter top-to-bottom.
2. Open the linked module(s) and read the docstring + inline comments.
3. Implement the `# TODO(you): ...` blocks.
4. Run the relevant tests (`pytest tests/test_<module>.py`).
5. (Optional) Iterate in the matching notebook in `notebooks/`.

The chapters are ordered so each one only depends on what came before. If you
ever want to skip ahead, the requirements-traceability chapter (99) tells you
exactly which file implements which course requirement.

## Chapters

- [00 - Overview & architecture](docs/00_overview.md) - the big picture and
  the dual-retrieval RAG idea.
- [01 - Data layer](docs/01_data_layer.md) - typed loading of `sales_data.csv`
  and PDF chunking. Files: [`src/insight_forge/data/sales_loader.py`](src/insight_forge/data/sales_loader.py),
  [`src/insight_forge/data/pdf_loader.py`](src/insight_forge/data/pdf_loader.py).
- [02 - Custom CSV retriever](docs/02_csv_retriever.md) - pure-pandas
  aggregations and a LangChain `BaseRetriever` over them. Files:
  [`src/insight_forge/retrieval/sales_metrics.py`](src/insight_forge/retrieval/sales_metrics.py),
  [`src/insight_forge/retrieval/sales_retriever.py`](src/insight_forge/retrieval/sales_retriever.py).
- [03 - PDF RAG with Chroma](docs/03_pdf_rag.md) - embeddings, persistence,
  and similarity search. Files:
  [`src/insight_forge/retrieval/pdf_vectorstore.py`](src/insight_forge/retrieval/pdf_vectorstore.py),
  [`scripts/ingest_pdfs.py`](scripts/ingest_pdfs.py).
- [04 - Chains and memory](docs/04_chains_and_memory.md) - prompt templates,
  LCEL composition, and `ConversationSummaryBufferMemory`. Files:
  [`src/insight_forge/chains/prompts.py`](src/insight_forge/chains/prompts.py),
  [`src/insight_forge/chains/summary_chain.py`](src/insight_forge/chains/summary_chain.py),
  [`src/insight_forge/chains/insight_chain.py`](src/insight_forge/chains/insight_chain.py),
  [`src/insight_forge/chains/memory.py`](src/insight_forge/chains/memory.py).
- [05 - Router and agent](docs/05_router_and_agent.md) - picking the right
  retriever per query and orchestrating the full pipeline. Files:
  [`src/insight_forge/retrieval/router.py`](src/insight_forge/retrieval/router.py),
  [`src/insight_forge/agents/bi_agent.py`](src/insight_forge/agents/bi_agent.py).
- [06 - Evaluation with QAEvalChain](docs/06_evaluation.md) - building an
  eval set and grading model answers. Files:
  [`src/insight_forge/eval/qa_dataset.py`](src/insight_forge/eval/qa_dataset.py),
  [`src/insight_forge/eval/qa_eval.py`](src/insight_forge/eval/qa_eval.py),
  [`scripts/run_eval.py`](scripts/run_eval.py).
- [07 - Streamlit UI](docs/07_ui.md) - chat, dataset summary, and interactive
  charts. Files: [`src/insight_forge/ui/streamlit_app.py`](src/insight_forge/ui/streamlit_app.py).
- [99 - Requirements traceability](docs/99_requirements_traceability.md) -
  every course requirement mapped to its implementation and rationale.

## Companion notebooks

Each notebook is a sandbox for the concept introduced in a chapter:

- [`notebooks/01_explore_sales_data.ipynb`](notebooks/01_explore_sales_data.ipynb)
- [`notebooks/02_explore_pdfs.ipynb`](notebooks/02_explore_pdfs.ipynb)
- [`notebooks/03_retriever_sandbox.ipynb`](notebooks/03_retriever_sandbox.ipynb)
- [`notebooks/04_prompt_iteration.ipynb`](notebooks/04_prompt_iteration.ipynb)
- [`notebooks/05_evaluation_runs.ipynb`](notebooks/05_evaluation_runs.ipynb)
