# InsightForge

> An AI-powered Business Intelligence assistant that grounds answers in
> both structured sales data and unstructured BI literature, with
> conversational memory and a Streamlit UI.

InsightForge implements a **dual-retrieval RAG architecture**:

- a custom pandas-backed retriever that answers quantitative questions
  about `sales_data.csv` deterministically, and
- a Chroma vector-store retriever over a small library of BI/time-series
  PDFs for qualitative interpretation and recommendations.

Both retrieval paths feed the same LLM through prompt chains with
conversation memory. Model quality is tracked with `QAEvalChain` against
a curated Q/A set, and the whole pipeline is exposed through a Streamlit
chat + dashboard UI.

---

## Quickstart

```bash
# 1. Create a virtual env and install
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 2. Configure secrets
cp .env.example .env
# then edit .env and paste your OPENAI_API_KEY

# 3. Drop the raw data into data/raw/
#    - sales_data.csv
#    - PDF Folder/  (the four provided PDFs)

# 4. Build the PDF vector store (Chroma)
python scripts/ingest_pdfs.py

# 5. Run the Streamlit app
streamlit run src/insight_forge/ui/streamlit_app.py

# 6. (Optional) run the QA evaluation
python scripts/run_eval.py
```

The `Makefile` wraps the same commands: `make setup`, `make ingest`,
`make run`, `make test`, `make eval`.

---

## Project organization

[`WALKTHROUGH.md`](WALKTHROUGH.md) is the chaptered tour of the
codebase. It links to the documentation in [`docs/`](docs/), one chapter
per architectural layer, including a **requirements traceability**
chapter that maps every requirement in the problem statement to the
file that implements it.

---

## Repo layout

```
insight-forge-2/
├── README.md                  # you are here
├── WALKTHROUGH.md             # chaptered code tour
├── docs/                      # one chapter per architectural layer
├── notebooks/                 # exploratory Jupyter notebooks
├── src/insight_forge/         # the library (production-style package)
│   ├── data/                  # loaders for CSV + PDFs
│   ├── retrieval/             # custom retrievers, vector store, router
│   ├── chains/                # prompts, LCEL chains, memory
│   ├── agents/                # the orchestrating BI agent
│   ├── viz/                   # plot builders
│   ├── eval/                  # QAEvalChain + curated Q/A dataset
│   └── ui/                    # Streamlit app
├── scripts/                   # CLIs (ingest, eval)
└── tests/                     # pytest suite
```

For a precise mapping between every requirement in the problem statement
and the file(s) that implement it, see
[`docs/99_requirements_traceability.md`](docs/99_requirements_traceability.md).
