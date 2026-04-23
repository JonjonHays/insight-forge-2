# 99 - Requirements traceability

This chapter maps every requirement in the capstone problem statement to the file(s) that implement it and the design choice we made there.

The course problem statement is split into two parts and seven numbered steps; we follow that numbering exactly.

---

## Part 1 - AI-Powered Business Intelligence Assistant

### Step 1 - Data preparation

> **Requirement (verbatim):** "Focus on analyzing and extracting insights from pre-prepared data, rather than on data cleaning."

- **Implements:** [`src/insight_forge/data/sales_loader.py`](../src/insight_forge/data/sales_loader.py)
- **Design choice:** typed load + schema validation, *no* cleaning.
- **Why:** The spec scopes out cleaning, but downstream code (metrics, retriever, viz) still needs to trust the DataFrame's shape. We do the smallest amount of work that makes "trust" justified - validate columns and coerce dtypes - and stop there. Schema constants in `SCHEMA = SalesSchema()` are the single source of truth so column-name changes are one-line.

---

### Step 2 - Knowledge base creation

> **Requirement:** "Load and explore the dataset / Organize the data into a structured format suitable for retrieval and analysis."

- **Implements:**
  - [`src/insight_forge/data/sales_loader.py`](../src/insight_forge/data/sales_loader.py)
  - [`src/insight_forge/data/pdf_loader.py`](../src/insight_forge/data/pdf_loader.py)
  - [`src/insight_forge/retrieval/pdf_vectorstore.py`](../src/insight_forge/retrieval/pdf_vectorstore.py)
  - Notebooks [`01_explore_sales_data.ipynb`](../notebooks/01_explore_sales_data.ipynb) and [`02_explore_pdfs.ipynb`](../notebooks/02_explore_pdfs.ipynb).
- **Design choice:** *Two* knowledge bases - structured (`pandas.DataFrame`) and unstructured (Chroma vector store).
- **Why:** The course's `Datasets_New/` ships **both** `sales_data.csv` and a `PDF Folder/`. Treating them with one storage layer would mean either (a) shoving CSV rows into a vector store (dumb - we'd lose exact arithmetic) or (b) ignoring the PDFs (wastes provided material). The dual-knowledge-base design lets each medium do what it's best at: arithmetic for the CSV, semantic search for prose.

---

### Step 3 - LLM application development

#### Sub-requirement: Advanced data summary

> **Requirement:** "Identify key metrics and trends, including: Sales performance by time period; Product and regional analysis; Customer segmentation by demographics; Statistical measures (e.g., median, standard deviation)."

- **Implements:** [`src/insight_forge/retrieval/sales_metrics.py`](../src/insight_forge/retrieval/sales_metrics.py) (one function per bullet) plus [`src/insight_forge/chains/summary_chain.py`](../src/insight_forge/chains/summary_chain.py) for the LLM-written summary.
- **Design choice:** every metric is a *pure pandas function* with no LangChain dependency. The LLM only verbalizes pre-computed numbers.
- **Why:** Hallucination resistance. The model can't invent a number that wasn't in its prompt; we make sure the prompt has only correct numbers by computing them in Python. As a bonus, every aggregation is unit-testable in [`tests/test_sales_metrics.py`](../tests/test_sales_metrics.py) and free to run.

#### Sub-requirement: Integration with RAG System

> **Requirement:** "Utilize pandas for data processing / Develop a custom retriever to extract relevant statistics / Implement prompt engineering to guide the LLM in generating accurate responses."

- **Implements:**
  - [`src/insight_forge/retrieval/sales_retriever.py`](../src/insight_forge/retrieval/sales_retriever.py) - `BaseRetriever` wrapping the pure functions.
  - [`src/insight_forge/chains/prompts.py`](../src/insight_forge/chains/prompts.py) - prompt templates with rationale comments.
- **Design choice:** rule-based query classifier dispatches to one of six handlers; each returns `Document` objects with both a textual summary and a raw payload.
- **Why:** A custom `BaseRetriever` plugs into every standard LangChain primitive without modification, *and* gives us deterministic, debuggable, testable retrieval - which a `create_pandas_dataframe_agent` would not. We rejected the LLM-driven pandas agent because it's non-deterministic, costs an extra LLM call per query, and `exec()`s LLM-written Python on the dataframe.

---

### Step 4 - Chain prompts

> **Requirement:** "Design prompts to ensure the LLM produces coherent and contextually relevant responses."

- **Implements:**
  - [`src/insight_forge/chains/prompts.py`](../src/insight_forge/chains/prompts.py)
  - [`src/insight_forge/chains/summary_chain.py`](../src/insight_forge/chains/summary_chain.py)
  - [`src/insight_forge/chains/insight_chain.py`](../src/insight_forge/chains/insight_chain.py)
- **Design choice:** Prompts live in their own module, separated from the chain code. Chains are composed with LCEL (`prompt | llm | parser`).
- **Why:** Prompts are the most-edited piece of an LLM app. Putting them in their own file makes diffing prompt-only changes painless, lets you iterate in [`notebooks/04_prompt_iteration.ipynb`](../notebooks/04_prompt_iteration.ipynb), and keeps the rationale comments next to the templates. LCEL is the modern composition style and gives streaming + async + tracing for free.

---

### Step 5 - RAG system setup

> **Requirement:** "Implement the RAG system to enhance the LLM's ability to generate detailed and accurate responses based on retrieved data."

- **Implements:**
  - [`src/insight_forge/retrieval/pdf_vectorstore.py`](../src/insight_forge/retrieval/pdf_vectorstore.py) - Chroma build/load/query.
  - [`scripts/ingest_pdfs.py`](../scripts/ingest_pdfs.py) - one-shot CLI to build the index.
  - [`src/insight_forge/retrieval/router.py`](../src/insight_forge/retrieval/router.py) - decides per-query which retriever(s) to fire.
  - [`src/insight_forge/agents/bi_agent.py`](../src/insight_forge/agents/bi_agent.py) - orchestration.
- **Design choice:** Persistent Chroma store (default location `data/processed/chroma_db/`); `RecursiveCharacterTextSplitter` with `chunk_size=1000, chunk_overlap=150`; `text-embedding-3-small`; `k=4` similarity search; rule-based router.
- **Why:** Chroma persists to disk by default, no server. The chunk size matches the standard LangChain RAG tutorial and works well for short business prose. `text-embedding-3-small` is cheap and plenty for ~hundreds of chunks. `k=4` is a balance between context volume and prompt crowding. We didn't set a similarity threshold because cosine thresholds are fragile across corpora; the prompt's "say I don't know" rule handles low-quality retrievals.

---

### Step 6 - Memory integration

> **Requirement:** "Integrate memory systems to enable the model to retain and use contextual information from previous interactions, thereby improving the relevance of responses."

- **Implements:** [`src/insight_forge/chains/memory.py`](../src/insight_forge/chains/memory.py); plugged into the prompt via `MessagesPlaceholder("history")` in [`prompts.py`](../src/insight_forge/chains/prompts.py).
- **Design choice:** `ConversationSummaryBufferMemory(max_token_limit=1500, return_messages=True)`.
- **Why:** Of the four common memory classes (Buffer, Window, SummaryBuffer, Entity), SummaryBuffer is the only one that keeps recent turns verbatim *and* bounds total tokens by summarizing older turns. That's exactly the trade-off Streamlit chat sessions need. The module docstring lays out the trade-offs against each alternative.

---

## Part 2 - LLMOps

### Step 7 - External tool integration

#### Sub-requirement: Model evaluation

> **Requirement:** "Apply QAEvalChain to assess the model's performance and accuracy."

- **Implements:**
  - [`src/insight_forge/eval/qa_dataset.py`](../src/insight_forge/eval/qa_dataset.py) - hand-curated `QAItem`s split into numeric / conceptual / mixed.
  - [`src/insight_forge/eval/qa_eval.py`](../src/insight_forge/eval/qa_eval.py) - `QAEvalChain` wiring + per-category aggregation.
  - [`scripts/run_eval.py`](../scripts/run_eval.py) - CLI for running and reporting.
- **Design choice:** Hand-curated dataset over a small but coverage-balanced set; LLM-as-a-judge grading via `QAEvalChain`; per-category accuracy in the report.
- **Why:** The course problem statement names `QAEvalChain` explicitly. Hand-curated examples beat synthetic ones at small scale because every failure is informative. Splitting into numeric / conceptual / mixed lets the per-category accuracy point you at the broken layer when something fails (numeric drop -> retriever or metrics; conceptual drop -> chunking or embeddings; mixed drop -> router).

#### Sub-requirement: Data visualization

> **Requirement:** "Create various plots and visualizations to present insights, including: Sales trends over time; Product performance comparisons; Regional analysis; Customer demographics and segmentation."

- **Implements:**
  - [`src/insight_forge/viz/sales_plots.py`](../src/insight_forge/viz/sales_plots.py) - one builder per bullet for the first three.
  - [`src/insight_forge/viz/segmentation.py`](../src/insight_forge/viz/segmentation.py) - demographics builders.
- **Design choice:** Plotly figure-builder functions (functions return figures; they don't display them).
- **Why:** Plotly is interactive in the browser (hover, zoom) and is Streamlit's native chart format (`st.plotly_chart`). Functions that return figures are unit-testable and reusable from notebooks, the UI, or a future report writer. Splitting demographics into its own module keeps the segmentation requirement obvious.

#### Sub-requirement: Streamlit UI

> **Requirement:** "Develop an intuitive user interface using Streamlit, allowing users to interact with the AI assistant and access visualizations and insights."

- **Implements:** [`src/insight_forge/ui/streamlit_app.py`](../src/insight_forge/ui/streamlit_app.py)
- **Design choice:** Single page with a sidebar (status + dataset metadata + clear-chat button), a KPI strip (`st.metric` tiles), and two tabs (`Chat`, `Charts`). Agent + DataFrame are cached with `st.cache_resource` and `st.cache_data`.
- **Why:** Two tabs satisfy "interact with the assistant **and** access visualizations" without crowding. KPI tiles up top give the user instant value before they ask anything. Caching the agent at session scope means each browser tab keeps its own conversation memory without sharing across users.
