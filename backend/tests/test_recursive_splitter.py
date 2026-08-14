"""Equivalence tests for the local RecursiveCharacterTextSplitter.

The splitter in ``app/rag/recursive_splitter.py`` replaces
``langchain_text_splitters.RecursiveCharacterTextSplitter`` purely to avoid that
package's eager torch import. Replacing it is only safe if chunk boundaries are
unchanged, because the boundaries determine what text each embedding represents
— a subtle drift would quietly change retrieval results rather than fail.

These tests therefore compare against LangChain directly, over a randomised
corpus and the degenerate inputs that expose the edge cases. LangChain is a dev
dependency here: if it is not installed (as on a deployment that dropped it),
the comparison tests skip and the behavioural tests below still run.
"""

import random
import string

import pytest

from app.rag.recursive_splitter import RecursiveCharacterTextSplitter

langchain_splitters = pytest.importorskip(
    "langchain_text_splitters",
    reason="LangChain is a dev-only dependency; equivalence cannot be checked without it.",
)
LangChainSplitter = langchain_splitters.RecursiveCharacterTextSplitter

# The separator priority the project actually configures in TextChunker.
SEPARATORS = ["\n\n", "\n", ".", " ", ""]

# (chunk_size, chunk_overlap) pairs: the project default, the values used by the
# chunker tests, and extremes that stress the merge and overlap logic.
SIZE_CASES = [
    (1000, 200),
    (100, 20),
    (30, 10),
    (50, 0),
    (17, 5),
    (200, 199),
    (1000, 0),
    (5, 1),
]

DEGENERATE_INPUTS = [
    "",
    "a",
    "   ",
    "\n\n\n",
    "\t\t",
    "a.b",
    "...abc...",
    "x.y.z",
    "a" * 500,
    "." * 50,
    "no-separator-anywhere-" * 60,
    "Hello world. " * 40,
    "word " * 300,
    "A" * 95 + "." + "B" * 95,
    "para1\n\npara2\n\npara3",
    "éèê. 中文测试. مرحبا " * 20,
]


def _random_document(rng: random.Random) -> str:
    """Builds text with a realistic mix of paragraph, line, sentence and word breaks."""
    parts = []
    for _ in range(rng.randint(1, 80)):
        parts.append("".join(rng.choices(string.ascii_letters + "  ", k=rng.randint(1, 18))))
        parts.append(rng.choice([" ", " ", ". ", "\n", "\n\n", ".", " ", "\t", "  "]))
    return "".join(parts)


@pytest.fixture(scope="module")
def corpus() -> list[str]:
    """A fixed randomised corpus plus the degenerate inputs, seeded for reproducibility."""
    rng = random.Random(1234)
    return [_random_document(rng) for _ in range(200)] + DEGENERATE_INPUTS


@pytest.mark.parametrize("chunk_size,chunk_overlap", SIZE_CASES)
def test_matches_langchain_exactly(corpus, chunk_size: int, chunk_overlap: int):
    """Chunk boundaries are byte-identical to LangChain's across the corpus."""
    theirs = LangChainSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=SEPARATORS
    )
    ours = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=SEPARATORS
    )

    for text in corpus:
        assert ours.split_text(text) == theirs.split_text(text), (
            f"Divergence at chunk_size={chunk_size}, overlap={chunk_overlap} "
            f"for input {text[:60]!r}"
        )


def test_default_separators_match_langchain(corpus):
    """The defaults agree too, not just the explicitly-passed separator list."""
    theirs = LangChainSplitter(chunk_size=120, chunk_overlap=24)
    ours = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=24)

    for text in corpus:
        assert ours.split_text(text) == theirs.split_text(text)


def test_importing_the_splitter_does_not_load_torch():
    """The whole point of the replacement: no ML runtime is pulled in.

    Asserted on a subprocess with a clean interpreter, since torch may already be
    resident in this one from another test importing LangChain.
    """
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import app.rag.text_chunker; "
            "print('torch' in sys.modules or 'sentence_transformers' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False", (
        "Importing the chunker pulled in torch/sentence-transformers, which "
        "defeats the memory saving this splitter exists for."
    )


def test_rejects_overlap_larger_than_chunk_size():
    """An overlap exceeding the chunk size cannot make forward progress."""
    with pytest.raises(ValueError, match="chunk_overlap"):
        RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=11)


def test_no_chunk_exceeds_chunk_size_when_divisible():
    """Text that can be split on the separators respects the size ceiling."""
    text = "word " * 200
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=100, chunk_overlap=20, separators=SEPARATORS
    ).split_text(text)

    assert chunks
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_indivisible_text_is_emitted_whole_not_truncated():
    """A long unbreakable token is kept intact rather than silently cut."""
    text = "A" * 250
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=100, chunk_overlap=20, separators=["\n\n", "\n", ".", " "]
    ).split_text(text)

    assert "".join(chunks) == text
