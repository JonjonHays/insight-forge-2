# Makefile - thin wrappers around the project's most common commands.
# Run `make help` to list targets.

PYTHON ?= python3
VENV   ?= .venv
ACT    := source $(VENV)/bin/activate

.PHONY: help setup install ingest run test eval writeup lint clean

help:
	@echo "InsightForge - common commands"
	@echo "  make setup     Create .venv and install deps + the package (editable)"
	@echo "  make install   Reinstall deps into existing .venv"
	@echo "  make ingest    Build the Chroma vector store from data/raw/PDF Folder/"
	@echo "  make run       Launch the Streamlit UI"
	@echo "  make test      Run pytest"
	@echo "  make eval      Run the QAEvalChain suite"
	@echo "  make writeup   Build insight-forge-writeup.pdf from docs/*.md"
	@echo "  make clean     Remove caches and the Chroma index"

setup:
	$(PYTHON) -m venv $(VENV)
	$(ACT) && pip install --upgrade pip && pip install -r requirements.txt && pip install -e .

install:
	$(ACT) && pip install -r requirements.txt && pip install -e .

ingest:
	$(ACT) && $(PYTHON) scripts/ingest_pdfs.py

run:
	$(ACT) && streamlit run src/insight_forge/ui/streamlit_app.py

test:
	$(ACT) && pytest

eval:
	$(ACT) && $(PYTHON) scripts/run_eval.py

writeup:
	$(ACT) && $(PYTHON) scripts/build_insight_forge_writeup_pdf.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	rm -rf data/processed/chroma_db
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
