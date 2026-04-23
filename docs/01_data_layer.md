# 01 - Data layer

The data layer is everything that turns *files on disk* into *Python objects we trust*.

Files:
- [`src/insight_forge/data/sales_loader.py`](../src/insight_forge/data/sales_loader.py)
- [`src/insight_forge/data/pdf_loader.py`](../src/insight_forge/data/pdf_loader.py)

## Why this layer matters

Every higher layer assumes the data has a known shape. The metrics functions assume `Sales` is numeric; the PDF retriever assumes `metadata["source"]` is a clean filename. If we don't enforce those assumptions *here*, every other layer has to defend against bad input - or worse, it doesn't, and you debug a downstream weirdness for an hour.

This is the *parse, don't validate* pattern: the boundary between "untrusted data" and "trusted data" should be obvious and explicit. After `load_sales_data()` returns, every other function in the package is allowed to be naive.

## `sales_loader.py`

Reads `data/raw/sales_data.csv`, validates that all 7 expected columns are present, coerces dtypes, sorts by `Date`, returns a `pandas.DataFrame`.

The `SCHEMA = SalesSchema()` constant is the **single source of truth** for column names. Anywhere the rest of the code mentions `"Date"` or `"Sales"`, it does so via `SCHEMA.date` or `SCHEMA.sales`. If the course ever ships a CSV with renamed columns, you change one place.

## `pdf_loader.py`

Three pieces:

1. `discover_pdfs()` - just `glob("*.pdf")` over the folder.
2. `load_pdfs_as_documents()` - `PyPDFLoader` per file, one `Document` per page.
3. `chunk_documents()` - `RecursiveCharacterTextSplitter` with the defaults documented in `ChunkingConfig`.

Why `RecursiveCharacterTextSplitter` and `chunk_size=1000, chunk_overlap=150`? See the module docstring - the defaults come straight from LangChain's published RAG tutorial and work well for short business prose. Notebook [`02_explore_pdfs.ipynb`](../notebooks/02_explore_pdfs.ipynb) lets you experiment.

## Notebook companion

[`notebooks/01_explore_sales_data.ipynb`](../notebooks/01_explore_sales_data.ipynb) walks the CSV with you and rehearses the metric recipes you'll later put in `sales_metrics.py`.

## Tests

[`tests/test_pdf_loader.py`](../tests/test_pdf_loader.py) covers `ChunkingConfig` defaults and `discover_pdfs` filesystem behaviour. The end-to-end load+chunk path is marked `@pytest.mark.integration` so CI without the data skips it.
