# 06 - Evaluation with QAEvalChain

Files:
- [`src/insight_forge/eval/qa_dataset.py`](../src/insight_forge/eval/qa_dataset.py)
- [`src/insight_forge/eval/qa_eval.py`](../src/insight_forge/eval/qa_eval.py)
- [`scripts/run_eval.py`](../scripts/run_eval.py)

## Why bother evaluating

Without an eval, "is this thing any good?" is a vibe. With an eval - even a small one - it's a number you can move. Eval-driven development is to LLM apps what test-driven development is to backend code.

The problem statement names `QAEvalChain` specifically; we use it.

## Anatomy of `QAEvalChain`

Three inputs per example:

- `query` - the question.
- `answer` - your *reference* answer (ground truth).
- `result` - the assistant's actual answer.

One output: `"CORRECT"` or `"INCORRECT"`. Behind the scenes an LLM grades the
assistant's answer against the reference using our
[`QA_EVAL_JUDGE_PROMPT`](../src/insight_forge/chains/prompts.py) (not the
library default), so numeric references can embed computed CSV numbers
without confusing the judge.

It can be swapped one-for-one with the modern `langchain.evaluation.load_evaluator("qa")` API; we use the older `QAEvalChain` name because the problem statement asks for it.

## What's in the dataset

A small **hand-curated** set of `QAItem`s split into three categories:

- `numeric` - exercises `SalesRetriever`. Reference answers embed **ground truth from the same `sales_data.csv` aggregations as production** (median, totals, leading region, etc.) so the judge compares the assistant to authoritative figures, not vague rubrics.
- `conceptual` - exercises the PDF retriever. Reference answers are short statements grounded in the BI literature.
- `mixed` - exercises both. References include both a number and a concept.

Hand-curated beats LLM-generated at this size: with seven examples every failure is informative. Synthetic generation can be layered on once the rubric is solid.

## Reading the report

`EvalReport.to_text()` prints overall accuracy, per-category accuracy, and one line per example:

```
QAEvalChain report: 4/6 (67%)

By category:
  - conceptual  2/2 (100%)
  - mixed       0/1 (0%)
  - numeric     2/3 (67%)

[1] CORRECT    | Which product generates the highest total sales...
[2] INCORRECT  | What is the median order value?
...
```

Failures point at the broken layer. A wrong number on a numeric question usually means the metric function or the retriever is off. A wrong citation on a conceptual question usually means chunking is too coarse. An LLM that says *"I don't know"* with strong context in front of it usually means the prompt's "say I don't know" rule is too aggressive.

## CLI and notebook

- CLI: `python scripts/run_eval.py --category conceptual` (use `--no-pdfs` to run without a Chroma store).
- Notebook: [`notebooks/05_evaluation_runs.ipynb`](../notebooks/05_evaluation_runs.ipynb) for interactive failure inspection.
