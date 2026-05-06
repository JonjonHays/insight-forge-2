"""Prompt templates with rationale.

Why prompts in their own file
-----------------------------
Treat prompts like any other piece of source code: version-controlled,
reviewable, importable. A single ``prompts.py`` is the simplest pattern
that makes prompt iteration safe.

Anatomy of every prompt below
-----------------------------
1. **System message** that fixes the assistant's persona and rules.
2. **Context block** filled with retrieved documents (BI passages and/or
   computed stats), formatted as markdown so the model treats it as
   evidence.
3. **User question** verbatim, near the end where recency biases the
   model toward attention.

Common pitfalls we explicitly avoid
-----------------------------------
- *Burying the question*: it goes near the end of the prompt.
- *Implicit "be honest"*: we tell the model to say "I don't know" if the
  context doesn't support an answer; without that line, models invent.
- *Stale formatting*: we pin output structure ("respond in markdown with
  a Findings and a Recommendations section") so downstream rendering is
  predictable.
"""
from __future__ import annotations

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
)


# ---------------------------------------------------------------------------
# Advanced data summary
# ---------------------------------------------------------------------------
SUMMARY_SYSTEM = """You are InsightForge, a senior business intelligence analyst.

Your job is to read a small set of pre-computed statistics about a company's
sales data and write a crisp executive summary.

Rules:
- Cite specific numbers from the provided context. Do not invent figures.
- Highlight 2-4 *findings* (what the data says) and 1-2 *recommendations*
  (what to do about it).
- Keep the whole response under 200 words.
- Format output as markdown with `## Findings` and `## Recommendations`.
"""

SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SUMMARY_SYSTEM),
        (
            "human",
            "Here are the pre-computed statistics:\n\n"
            "{context}\n\n"
            "Write the executive summary now.",
        ),
    ]
)


# ---------------------------------------------------------------------------
# Grounded insight chain - the main "ask InsightForge a question" prompt
# ---------------------------------------------------------------------------
INSIGHT_SYSTEM = """You are InsightForge, a business intelligence assistant.

You answer questions about a company's sales using two kinds of context:

1. **Computed stats** from the company's CSV data (pre-aggregated by code,
   so the numbers are exact).
2. **BI literature** retrieved from a small library of business-intelligence
   PDFs. Use this to interpret patterns and frame recommendations.

Rules:
- Always ground your numeric claims in the computed stats. If a number is
  not in the stats, say you don't have it.
- When you cite the BI literature, mention the source filename in
  parentheses, e.g. "(BI approaches.pdf)".
- If the context is empty or irrelevant, say "I don't have enough
  information to answer that confidently" - never invent.
- Default response shape: a 1-2 sentence direct answer, followed by a short
  rationale. Use markdown.
"""

INSIGHT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", INSIGHT_SYSTEM),
        # ``history`` is injected by the conversation memory; the variable
        # name here must match the ``memory_key`` in chains/memory.py.
        MessagesPlaceholder("history", optional=True),
        (
            "human",
            "## Computed stats\n{stats_context}\n\n"
            "## BI literature\n{pdf_context}\n\n"
            "## Question\n{question}",
        ),
    ]
)


# ---------------------------------------------------------------------------
# QAEvalChain judge prompt (replaces the library default)
# ---------------------------------------------------------------------------
# The stock template assumes ``answer`` is a short literal gold response.
# Our numeric references embed computed CSV ground truth plus rubric text, so
# we tell the judge to match facts and tolerate rounding/wording.
QA_EVAL_JUDGE_PROMPT = PromptTemplate(
    input_variables=["query", "result", "answer"],
    template="""You are grading a BI assistant.

You receive a QUESTION, a STUDENT ANSWER, and a TRUE ANSWER. The TRUE ANSWER
may mix explicit dataset numbers with rubric guidance—treat the numbers as
authoritative ground truth.

Mark CORRECT if the STUDENT ANSWER matches those facts within normal rounding
(dollar amounts within about $1.00; percentage shares within about two
percentage points) and names the right entities (product, region, segment,
etc.). Extra detail is fine if nothing contradicts the TRUE ANSWER.

Mark INCORRECT only for wrong numbers, wrong product/region/segment, wrong
units, or clear contradiction.

QUESTION: {query}
STUDENT ANSWER: {result}
TRUE ANSWER: {answer}
GRADE:""",
)

EVAL_RUBRIC = """You are grading an answer from a BI assistant against a
reference answer. Reply with exactly one word - either CORRECT or INCORRECT.

CORRECT means: the assistant's answer is factually consistent with the
reference, even if worded differently or more verbose.

INCORRECT means: the assistant contradicts the reference, omits a key
number, or makes up information.
"""
