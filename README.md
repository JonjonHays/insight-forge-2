# InsightForge

> An AI-powered Business Intelligence assistant that grounds answers in both
> structured sales data and unstructured BI literature, with conversational
> memory and Streamlit UI.

InsightForge is the capstone project for the Advanced Generative AI course. It
demonstrates a **dual-retrieval RAG architecture**:

- a custom pandas-backed retriever that answers quantitative questions about
  `sales_data.csv` deterministically, and
- a Chroma vector store retriever over a small library of BI/time-series PDFs
  for qualitative interpretation and recommendations.

Both retrieval paths feed the same LLM through prompt chains with conversation
memory. Model quality is tracked with `QAEvalChain` against a curated Q/A set,
and the whole thing is exposed through a Streamlit chat + dashboard UI.

---

## Quickstart

```bash
# 1. Create a virtual env and install
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .   # installs the insight_forge package in editable mode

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

## How to learn from this repo

Open [`WALKTHROUGH.md`](WALKTHROUGH.md). It is the table of contents for the
chaptered tutorial in [`docs/`](docs/). Each chapter explains *why* a layer
exists, walks you to the relevant module, and points to the `# TODO(you):`
markers you implement.

Every Python module starts with a docstring covering:

- **Purpose** - what this module does
- **Why this design** - alternatives considered and trade-offs
- **Further reading** - canonical doc links

The bodies of business logic functions are intentionally left as TODOs so the
work of building the system stays with you. The scaffolding around them
(types, signatures, tests, wiring) is provided.

---

## Repo layout

```
insight-forge-2/
├── README.md                  # you are here
├── WALKTHROUGH.md             # chaptered tutorial index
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

---

## Course capstone mapping

For a precise mapping between every requirement in the course problem
statement and the file(s) that implement it, see
[`docs/99_requirements_traceability.md`](docs/99_requirements_traceability.md).
