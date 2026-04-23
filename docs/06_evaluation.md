# 06 - Evaluation with QAEvalChain

Files:
- [`src/insight_forge/eval/qa_dataset.py`](../src/insight_forge/eval/qa_dataset.py)
- [`src/insight_forge/eval/qa_eval.py`](../src/insight_forge/eval/qa_eval.py)
- [`scripts/run_eval.py`](../scripts/run_eval.py)

## Why bother evaluating

Without an eval, "is this thing any good?" is a vibe. With an eval - even a small one - it's a number you can move. Eval-driven development is to LLM apps what test-driven development is to backend code.

The course problem statement names `QAEvalChain` specifically; we use it.

## Anatomy of `QAEvalChain`

Three inputs per example:

- `query` - the question.
- `answer` - your *reference* answer (ground truth).
- `result` - the assistant's actual answer.

One output: `"CORRECT"` or `"INCORRECT"`. Behind the scenes it's just an LLM grading the assistant's answer against the reference using a built-in rubric.

We could replace it with the modern `langchain.evaluation.load_evaluator("qa")` API in one line; the course materials use the older name, so we mirror that for clarity.

## What's in the dataset

A small **hand-curated** set of `QAItem`s split into three categories:

- `numeric` - exercises `SalesRetriever`. Reference answers are computed from the CSV.
- `conceptual` - exercises the PDF retriever. Reference answers are short statements grounded in the BI literature.
- `mixed` - exercises both. Reference answers reference both a number and a concept.

Hand-curated beats LLM-generated for a project this size: with 6 examples you can read every failure and learn something. Once the rubric is solid, you can scale up with synthetic examples.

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

Failures point you straight at the broken layer. A wrong number on a numeric question usually means the metric function or the retriever is off. A wrong citation on a conceptual question usually means chunking is too coarse. An LLM that says *"I don't know"* on a question with strong context usually means the prompt's "say I don't know" rule is too aggressive.

## Notebook + script

- CLI: `python scripts/run_eval.py --category conceptual` (no Chroma store needed if you use `--no-pdfs`).
- Notebook: [`notebooks/05_evaluation_runs.ipynb`](../notebooks/05_evaluation_runs.ipynb) for interactive failure inspection.
