"""insight_forge.chains.prompts - prompt templates with rationale.

Why prompts live in their own file
----------------------------------
Treat prompts like any other piece of source code: version-controlled,
reviewable, importable. Inlining them inside a chain function makes them
hard to A/B test and tempts you to micro-edit them per call site. A single
``prompts.py`` is the simplest pattern that makes prompt iteration safe.

Anatomy of every prompt below
-----------------------------
Each template has three parts:

1. **System message** that fixes the assistant's persona and rules.
2. **Context block** filled with retrieved documents (BI passages and/or
   computed stats). The format is intentionally markdown-ish so the model
   recognizes it as evidence.
3. **User question** verbatim.

Common pitfalls we explicitly avoid
-----------------------------------
- *Burying the question.* The user question goes near the **end** of the
  prompt; recency strongly affects what the model focuses on.
- *Implicit "be honest".* We tell the model to say "I don't know" if the
  context doesn't support an answer; without that line, models invent.
- *Stale formatting instructions.* We pin output structure ("respond in
  markdown with a Findings and a Recommendations section") so downstream
  rendering is predictable.

Further reading
---------------
- LangChain prompt templates:
  https://python.langchain.com/docs/concepts/prompt_templates/
- Anthropic prompt-engineering guide (the principles transfer to OpenAI
  models too): https://docs.anthropic.com/claude/docs/prompt-engineering
- "Best practices for prompt engineering" (OpenAI):
  https://platform.openai.com/docs/guides/prompt-engineering
"""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


# ---------------------------------------------------------------------------
# 1. Advanced data summary - capstone step 3, sub-bullet "Advanced data summary"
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
# 2. Grounded insight chain - the main "ask InsightForge a question" prompt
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
        # MessagesPlaceholder is how chat_history from memory gets injected
        # into the prompt without manual string concatenation. The variable
        # name "history" matches the memory_key used in chains/memory.py.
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
# 3. QAEvalChain prompt - ships with LangChain, but we expose it here so you
#    can see exactly what it looks like and tweak the grading rubric.
# ---------------------------------------------------------------------------
EVAL_RUBRIC = """You are grading an answer from a BI assistant against a
reference answer. Reply with exactly one word - either CORRECT or INCORRECT.

CORRECT means: the assistant's answer is factually consistent with the
reference, even if worded differently or more verbose.

INCORRECT means: the assistant contradicts the reference, omits a key
number, or makes up information.
"""
