"""Conversation memory factory.

Gives the assistant a working memory of the current chat session so a
user can ask follow-ups (*"break that down by region"*) without re-stating
the previous question.

Why ``ConversationSummaryBufferMemory``
---------------------------------------
- ``ConversationBufferMemory`` keeps the entire transcript verbatim.
  Highest recall, unbounded cost.
- ``ConversationBufferWindowMemory`` keeps only the last *k* turns.
  Bounded cost, but anything older than k is gone.
- ``ConversationSummaryBufferMemory`` keeps recent turns verbatim AND a
  rolling LLM-generated summary of older turns. Bounded cost, soft
  recall.

We pick ``ConversationSummaryBufferMemory`` with a ``max_token_limit`` of
1500: enough to remember a meaningful conversation, small enough that the
summary keeps prompts under control.
"""
from __future__ import annotations

from insight_forge.chains.summary_chain import _llm


MEMORY_KEY = "history"
"""Variable name the prompt's ``MessagesPlaceholder`` expects.

Keep this string in lock-step with the placeholder in
``chains/prompts.py:INSIGHT_PROMPT``.
"""


def build_memory(max_token_limit: int = 1500):
    """Construct a fresh ``ConversationSummaryBufferMemory``.

    Each Streamlit session should hold one memory in ``st.session_state``;
    don't share it across users.
    """
    from langchain_classic.memory import ConversationSummaryBufferMemory

    return ConversationSummaryBufferMemory(
        llm=_llm(),
        memory_key=MEMORY_KEY,
        max_token_limit=max_token_limit,
        return_messages=True,
    )


def load_history(memory) -> list:
    """Return the structured chat history list to plug into LCEL chains."""
    return memory.load_memory_variables({})[MEMORY_KEY]


def save_turn(memory, *, user_input: str, ai_output: str) -> None:
    """Persist one user/assistant exchange into the memory."""
    memory.save_context({"input": user_input}, {"output": ai_output})
