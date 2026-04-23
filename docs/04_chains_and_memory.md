# 04 - Chains and memory

Files:
- [`src/insight_forge/chains/prompts.py`](../src/insight_forge/chains/prompts.py)
- [`src/insight_forge/chains/summary_chain.py`](../src/insight_forge/chains/summary_chain.py)
- [`src/insight_forge/chains/insight_chain.py`](../src/insight_forge/chains/insight_chain.py)
- [`src/insight_forge/chains/memory.py`](../src/insight_forge/chains/memory.py)

## What a "chain" is in LangChain

A chain is just a function from input to output, but composed from smaller pieces:

```
prompt | llm | parser
```

The `|` is overloaded by `Runnable`s in LangChain Expression Language (LCEL). Each piece does one thing:

- **Prompt template** turns a dict of inputs into a list of chat messages.
- **LLM** turns chat messages into a chat message response.
- **Parser** turns the response into a Python type (string, JSON, Pydantic model, ...).

We use LCEL because it gets you streaming, async, and tracing for free. The legacy `LLMChain` class works but is being phased out.

## Two chains in this project

`summary_chain.py` is the *minimum viable* chain: take a stat dict, write an executive summary. It's the first thing to read because there's nothing else going on.

`insight_chain.py` is the *real* chain: take a question + stats docs + literature docs + history, write a grounded answer. It demonstrates `RunnablePassthrough.assign` for pre-processing inputs without losing keys.

Both share the same LLM factory (`_llm()`) so changing the model name in `.env` updates everything.

## Prompts as code

`prompts.py` keeps every prompt template in one place. This isn't just tidiness - it lets you:

- Diff prompt changes in PRs.
- Run them in isolation in [`notebooks/04_prompt_iteration.ipynb`](../notebooks/04_prompt_iteration.ipynb).
- Share rationale comments next to the template, not buried in a chain function.

Each prompt is a `ChatPromptTemplate` with three layers: a system rule message, optional history (via `MessagesPlaceholder`), and the human turn. The placement of `MessagesPlaceholder("history")` is what plugs the conversation memory in.

## Memory

`ConversationSummaryBufferMemory` keeps recent turns verbatim and rolls older turns into an LLM-generated summary so prompts stay bounded. The trade-offs against `Buffer` / `Window` / `Entity` memory are written into the `chains/memory.py` docstring.

The memory's variable name (`history`) **must** match the placeholder in `INSIGHT_PROMPT`. They are coupled by string. Constants like `MEMORY_KEY` keep that coupling visible.

## Why a single insight chain rather than one per retriever

We tried separating "stats answer" and "literature answer" and merging them. The result was thin (no synthesis between numeric and conceptual context) and slow (two LLM calls). One prompt with two distinct context sections (`{stats_context}` and `{pdf_context}`) gives the model enough structure to keep them straight.

## Notebook + tests

- Notebook: [`notebooks/04_prompt_iteration.ipynb`](../notebooks/04_prompt_iteration.ipynb) renders the production prompt and runs the chain on a fixed example.
- Tests: [`tests/test_chains.py`](../tests/test_chains.py) covers the pure helpers; the live chain test is `@pytest.mark.integration`.
