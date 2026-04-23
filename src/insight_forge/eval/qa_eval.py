"""insight_forge.eval.qa_eval - run the BI agent against the curated Q/A set.

Purpose
-------
Take the questions in :mod:`insight_forge.eval.qa_dataset`, ask the agent
each one, and grade the answers against their reference answers using
``QAEvalChain``.

About ``QAEvalChain``
---------------------
``QAEvalChain`` is a small LangChain chain that calls an LLM-as-a-judge to
decide whether a model's answer is *consistent* with a reference answer.
It expects three inputs per example:

- ``query``: the original question
- ``answer``: the *reference* answer (your ground truth)
- ``result``: the model's actual answer

It returns a string verdict, typically ``"CORRECT"`` or ``"INCORRECT"``.
The course problem statement specifically names this chain in step 7
("Apply QAEvalChain to assess the model's performance and accuracy").

Why an LLM judge instead of string matching?
--------------------------------------------
For factual short-form Q&A, exact string matching only works if your
references are templated. Real BI answers vary in wording but should be
*semantically* equivalent. An LLM judge captures that, at the cost of one
extra LLM call per example.

Trade-off: LLM judges have their own biases (verbosity bias, sycophancy).
For production you'd run multiple judges and report agreement; for a
capstone, the single-judge result with a clear rubric is enough.

Modern alternative
------------------
Newer code uses ``langchain.evaluation.load_evaluator("qa")``, which is a
thin wrapper around the same idea with a cleaner API. We use the explicit
``QAEvalChain`` here because the course problem statement mentions it by
name. The migration is one-line if you want it.

Further reading
---------------
- ``QAEvalChain``:
  https://python.langchain.com/api_reference/langchain/evaluation/langchain.evaluation.qa.eval_chain.QAEvalChain.html
- "Evaluation" overview:
  https://python.langchain.com/docs/concepts/evaluation/
- "LLM-as-a-judge" survey:
  https://arxiv.org/abs/2306.05685
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from insight_forge.agents.bi_agent import BIAgent
from insight_forge.chains.summary_chain import _llm
from insight_forge.eval.qa_dataset import QA_DATASET, QAItem


logger = logging.getLogger(__name__)


@dataclass
class GradedExample:
    """One example after grading."""

    item: QAItem
    actual_answer: str
    verdict: str


@dataclass
class EvalReport:
    """Aggregate over many graded examples."""

    examples: list[GradedExample]

    @property
    def n(self) -> int:
        return len(self.examples)

    @property
    def n_correct(self) -> int:
        return sum(1 for e in self.examples if e.verdict.upper().startswith("CORRECT"))

    @property
    def accuracy(self) -> float:
        return self.n_correct / self.n if self.n else 0.0

    def per_category(self) -> dict[str, tuple[int, int]]:
        """Returns ``{category: (n_correct, n_total)}``."""
        totals = Counter(e.item.category for e in self.examples)
        correct = Counter(
            e.item.category
            for e in self.examples
            if e.verdict.upper().startswith("CORRECT")
        )
        return {cat: (correct.get(cat, 0), totals[cat]) for cat in totals}

    def to_text(self) -> str:
        lines = [
            f"QAEvalChain report: {self.n_correct}/{self.n} ({self.accuracy:.0%})",
            "",
            "By category:",
        ]
        for cat, (correct, total) in sorted(self.per_category().items()):
            pct = (correct / total) if total else 0.0
            lines.append(f"  - {cat:<11s} {correct}/{total} ({pct:.0%})")
        lines.append("")
        for i, e in enumerate(self.examples, 1):
            lines.append(f"[{i}] {e.verdict.upper():<10s} | {e.item.question}")
        return "\n".join(lines)


def run_qa_eval(
    agent: BIAgent,
    dataset: Iterable[QAItem] = QA_DATASET,
) -> EvalReport:
    """Run every Q&A example through the agent and grade with QAEvalChain.

    Parameters
    ----------
    agent
        The wired-up BI agent (see :func:`build_default_agent`).
    dataset
        Iterable of :class:`QAItem`. Defaults to the full curated set.
    """
    # TODO(you): implement the eval loop.
    # Hint:
    #
    #   from langchain.evaluation.qa import QAEvalChain
    #
    #   eval_chain = QAEvalChain.from_llm(_llm())
    #
    #   actuals: list[str] = []
    #   examples: list[dict] = []
    #   predictions: list[dict] = []
    #
    #   items = list(dataset)
    #   for item in items:
    #       answer = agent.ask(item.question)
    #       actuals.append(answer)
    #       examples.append({"query": item.question, "answer": item.reference_answer})
    #       predictions.append({"query": item.question, "result": answer})
    #
    #   verdicts = eval_chain.evaluate(examples, predictions)
    #
    #   graded = [
    #       GradedExample(item=item, actual_answer=actual,
    #                     verdict=v.get("results", "UNKNOWN"))
    #       for item, actual, v in zip(items, actuals, verdicts)
    #   ]
    #   return EvalReport(examples=graded)
    raise NotImplementedError("Implement run_qa_eval per the docstring above.")
