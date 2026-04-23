"""insight_forge - capstone BI assistant package.

Public surface kept intentionally small. Sub-packages:

- ``insight_forge.data``       - load + validate raw inputs
- ``insight_forge.retrieval``  - structured + vector retrievers, router
- ``insight_forge.chains``     - prompts, LCEL chains, memory
- ``insight_forge.agents``     - top-level orchestration
- ``insight_forge.viz``        - chart builders
- ``insight_forge.eval``       - QAEvalChain evaluation harness
- ``insight_forge.ui``         - Streamlit app

See ``WALKTHROUGH.md`` at the repo root for the guided tour.
"""
__version__ = "0.1.0"
