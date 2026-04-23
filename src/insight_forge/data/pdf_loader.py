"""insight_forge.data.pdf_loader - load and chunk the BI PDF library.

Purpose
-------
Turn the four PDFs in ``data/raw/PDF Folder/`` into a list of
``langchain_core.documents.Document`` objects suitable for embedding into
a Chroma vector store.

The pipeline has three steps:

1. **Discover**: list every ``*.pdf`` in the PDF folder.
2. **Load**: parse each PDF into per-page ``Document`` objects with
   ``langchain_community.document_loaders.PyPDFLoader``. Each page becomes
   one ``Document`` whose ``metadata`` includes ``source`` (file path) and
   ``page`` (0-indexed page number).
3. **Chunk**: split each page into overlapping chunks with
   ``RecursiveCharacterTextSplitter``. Chunks are what we actually embed.

Why chunking matters
--------------------
Embedding models have a fixed context window, and similarity search works
better on small focused passages. If you embed an entire 30-page PDF as one
vector, the signal of any one paragraph is washed out. Chunking is the lever
that controls that trade-off.

Why ``RecursiveCharacterTextSplitter``?
---------------------------------------
It tries a list of separators in order (paragraphs -> sentences -> words ->
characters), so chunks usually break on natural boundaries. Token-based
splitters (``TokenTextSplitter``) are also fine; recursive char is the
LangChain default for prose because it doesn't need a tokenizer at split
time.

Why these chunk sizes?
----------------------
- ``chunk_size=1000`` characters (~ 200 tokens) keeps every chunk well under
  the 8k-token limit of ``text-embedding-3-small``, fits a few in the chat
  prompt without crowding, and is the value most LangChain tutorials use.
- ``chunk_overlap=150`` (~ 15%) softens the edges so a sentence split across
  two chunks still contributes to retrieval for both.

These are tunable. ``notebooks/02_explore_pdfs.ipynb`` lets you experiment.

Further reading
---------------
- LangChain text splitters:
  https://python.langchain.com/docs/concepts/text_splitters/
- ``RecursiveCharacterTextSplitter`` API:
  https://python.langchain.com/api_reference/text_splitters/character/langchain_text_splitters.character.RecursiveCharacterTextSplitter.html
- PyPDFLoader:
  https://python.langchain.com/docs/integrations/document_loaders/pypdfloader/
- A nice intro to chunking trade-offs:
  https://www.pinecone.io/learn/chunking-strategies/
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from langchain_core.documents import Document

from insight_forge.config import get_settings


@dataclass(frozen=True)
class ChunkingConfig:
    """Knobs you'd realistically want to tune in a notebook.

    Defaults are the LangChain-tutorial standard. See the module docstring
    for the rationale behind each value.
    """

    chunk_size: int = 1000
    chunk_overlap: int = 150
    # The default separator list of RecursiveCharacterTextSplitter is
    # ["\n\n", "\n", " ", ""], which works well for prose. We keep it
    # implicit; override here if you switch to e.g. markdown or code.


DEFAULT_CHUNKING = ChunkingConfig()


def discover_pdfs(pdf_dir: Optional[Path] = None) -> list[Path]:
    """Return every ``*.pdf`` directly inside ``pdf_dir`` (no recursion).

    No recursion is intentional - if you ever add subfolders for
    domain-specific corpora, you'll want to label them in metadata, which a
    blind ``rglob`` would prevent.
    """
    folder = pdf_dir or get_settings().pdf_dir
    if not folder.exists():
        raise FileNotFoundError(
            f"PDF folder not found at {folder}. "
            "Copy the course's PDF Folder/ into data/raw/."
        )
    return sorted(folder.glob("*.pdf"))


def load_pdfs_as_documents(pdf_paths: Iterable[Path]) -> list[Document]:
    """Parse each PDF into per-page ``Document`` objects.

    Notes
    -----
    - We use :class:`PyPDFLoader` (under ``langchain_community``) which wraps
      ``pypdf``. It's pure-Python and works without any system dependencies,
      which matters for cross-platform teaching.
    - Each yielded ``Document`` has ``metadata = {"source": "<path>", "page": <int>}``.
      We later enrich ``source`` with just the basename so prompts cite a
      readable filename instead of an absolute path.
    """
    # Import here so test collection doesn't pull in the heavy community
    # package unless we're actually loading PDFs.
    from langchain_community.document_loaders import PyPDFLoader

    docs: list[Document] = []
    for path in pdf_paths:
        # TODO(you): load the PDF with PyPDFLoader and extend `docs`.
        # Hint:
        #   loader = PyPDFLoader(str(path))
        #   pages = loader.load()
        #   for d in pages:
        #       d.metadata["source"] = path.name  # short, citable name
        #   docs.extend(pages)
        raise NotImplementedError(
            "Implement load_pdfs_as_documents per the docstring above."
        )
    return docs


def chunk_documents(
    docs: list[Document],
    config: ChunkingConfig = DEFAULT_CHUNKING,
) -> list[Document]:
    """Split per-page documents into ~``chunk_size``-char overlapping chunks.

    The splitter preserves and merges metadata, so each chunk still knows
    which file and page it came from.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        length_function=len,  # character count; switch to a tokenizer if needed
        add_start_index=True,  # records each chunk's character offset
    )
    # TODO(you): call splitter.split_documents(docs) and return the result.
    # Hint: this is one line. We're keeping it as a TODO so you read the
    # source of `split_documents` and see how metadata is preserved.
    raise NotImplementedError("Implement chunk_documents per the docstring above.")


def load_and_chunk(
    pdf_dir: Optional[Path] = None,
    config: ChunkingConfig = DEFAULT_CHUNKING,
) -> list[Document]:
    """Convenience: discover -> load -> chunk in one call.

    This is the function the ingestion script and the notebooks call.
    """
    paths = discover_pdfs(pdf_dir)
    page_docs = load_pdfs_as_documents(paths)
    return chunk_documents(page_docs, config)
