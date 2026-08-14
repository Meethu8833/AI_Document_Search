"""Recursive character text splitter, without the LangChain dependency.

A drop-in replacement for ``langchain_text_splitters.RecursiveCharacterTextSplitter``
covering the character-based splitting this project uses.

The reason it exists is import cost, not behaviour. ``langchain_text_splitters``
eagerly imports its own ``sentence_transformers`` submodule from the package
``__init__``, which pulls in torch — roughly 740MB of resident memory — merely to
construct a splitter that does plain string arithmetic and needs no model at
all. Importing the submodule directly does not help, because the package
``__init__`` runs either way. That cost is what made a small-container
deployment impossible, so the logic is reimplemented here.

The algorithm mirrors LangChain's, including the edge cases that are easy to get
wrong and that change chunk text when missed:

* Separators are tried in order; the first one found in the text is used, and the
  lower-priority ones are carried forward for recursion into oversized pieces.
* ``""`` (the conventional final separator) splits between every character,
  which is what guarantees termination on text containing no separator.
* ``keep_separator`` defaults to ``True`` here, matching
  ``RecursiveCharacterTextSplitter`` (which overrides the ``False`` default of
  its own base class). The separator therefore stays attached to the start of
  the piece that follows it, and is *not* re-inserted during merging — so a
  chunk can legitimately begin with a separator such as ``.``.
* Merged chunks are **whitespace-stripped**, and chunks that strip to empty are
  dropped entirely.
* Merging is greedy, carrying ``chunk_overlap`` characters between chunks, and a
  single indivisible piece longer than ``chunk_size`` is emitted whole rather
  than truncated, so no text is lost.

Equivalence with LangChain is not assumed: ``tests/test_recursive_splitter.py``
asserts identical output across a large randomised corpus and the project's
chunk-size settings.
"""

import logging
import re
from typing import Callable, List

logger = logging.getLogger(__name__)

# Matches LangChain's defaults exactly (note: no "." — sentence splitting is
# opt-in via the separators argument, which TextChunker passes explicitly).
DEFAULT_SEPARATORS = ["\n\n", "\n", " ", ""]


def _split_text_with_separator(text: str, separator: str, keep_separator: bool) -> List[str]:
    """Splits text on a literal separator, dropping empty pieces.

    Mirrors LangChain's ``_split_text_with_regex`` for the literal (non-regex)
    case: an empty separator splits into individual characters, and with
    ``keep_separator`` the delimiter is retained at the start of each following
    piece.
    """
    if not separator:
        return [piece for piece in list(text) if piece]

    pattern = re.escape(separator)

    if keep_separator:
        # The capture group keeps the delimiters in the result, which are then
        # re-attached to the piece that follows them.
        parts = re.split(f"({pattern})", text)
        splits = [parts[i] + parts[i + 1] for i in range(1, len(parts), 2)]
        if len(parts) % 2 == 0:
            splits += parts[-1:]
        splits = [parts[0], *splits]
    else:
        splits = re.split(pattern, text)

    return [piece for piece in splits if piece]


class RecursiveCharacterTextSplitter:
    """Splits text on a descending priority list of separators."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: List[str] | None = None,
        keep_separator: bool = True,
        strip_whitespace: bool = True,
        length_function: Callable[[str], int] = len,
    ) -> None:
        """Initializes the splitter.

        Defaults match LangChain's, so substituting one for the other does not
        change chunk boundaries.

        Args:
            chunk_size: Maximum length per chunk, as measured by
                ``length_function``.
            chunk_overlap: Characters carried from the end of one chunk into the
                next. Must not exceed ``chunk_size``.
            separators: Split points in descending priority. Defaults to
                paragraph, line, word, character — LangChain's list, which has no
                sentence separator.
            keep_separator: Whether the separator stays attached to the
                following piece instead of being re-inserted during merging.
                Defaults to True, matching RecursiveCharacterTextSplitter rather
                than the ``False`` on its base class.
            strip_whitespace: Whether to strip leading and trailing whitespace
                from each finished chunk.
            length_function: How a piece's length is measured.

        Raises:
            ValueError: If the overlap exceeds the chunk size, which would leave
                merging unable to make forward progress.
        """
        if chunk_overlap > chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must not be greater than "
                f"chunk_size ({chunk_size})."
            )

        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._separators = list(separators) if separators else list(DEFAULT_SEPARATORS)
        self._keep_separator = keep_separator
        self._strip_whitespace = strip_whitespace
        self._length_function = length_function

    def split_text(self, text: str) -> List[str]:
        """Splits text into chunks of at most ``chunk_size``."""
        return self._split_text(text, self._separators)

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively splits text, descending the separator list as needed."""
        final_chunks: List[str] = []

        # Choose the highest-priority separator present, keeping the rest for
        # recursion into pieces that are still too large.
        separator = separators[-1] if separators else ""
        new_separators: List[str] = []
        for index, candidate in enumerate(separators):
            if not candidate:
                separator = candidate
                break
            if re.search(re.escape(candidate), text):
                separator = candidate
                new_separators = separators[index + 1 :]
                break

        splits = _split_text_with_separator(text, separator, self._keep_separator)

        # Pieces that already fit accumulate for merging; oversized ones are
        # split again with the remaining separators.
        merge_separator = "" if self._keep_separator else separator
        good_splits: List[str] = []
        for piece in splits:
            if self._length_function(piece) < self._chunk_size:
                good_splits.append(piece)
                continue

            # Flush what fits first, so output order follows the source text.
            if good_splits:
                final_chunks.extend(self._merge_splits(good_splits, merge_separator))
                good_splits = []

            if not new_separators:
                # Nothing finer to split on: emit whole rather than truncate.
                final_chunks.append(piece)
            else:
                final_chunks.extend(self._split_text(piece, new_separators))

        if good_splits:
            final_chunks.extend(self._merge_splits(good_splits, merge_separator))

        return final_chunks

    def _join_docs(self, docs: List[str], separator: str) -> str | None:
        """Joins packed pieces into a chunk, returning None if nothing remains."""
        text = separator.join(docs)
        if self._strip_whitespace:
            text = text.strip()
        return text or None

    def _merge_splits(self, splits: List[str], separator: str) -> List[str]:
        """Greedily packs splits into chunks, carrying ``chunk_overlap`` between them."""
        separator_len = self._length_function(separator)

        docs: List[str] = []
        current_doc: List[str] = []
        total = 0

        for piece in splits:
            piece_len = self._length_function(piece)

            if total + piece_len + (separator_len if current_doc else 0) > self._chunk_size:
                if total > self._chunk_size:
                    logger.warning(
                        "Created a chunk of size %d, which is longer than the specified %d",
                        total,
                        self._chunk_size,
                    )

                if current_doc:
                    doc = self._join_docs(current_doc, separator)
                    if doc is not None:
                        docs.append(doc)

                    # Pop from the front until the retained tail is within the
                    # overlap budget and the incoming piece fits.
                    while total > self._chunk_overlap or (
                        total + piece_len + (separator_len if current_doc else 0)
                        > self._chunk_size
                        and total > 0
                    ):
                        total -= self._length_function(current_doc[0]) + (
                            separator_len if len(current_doc) > 1 else 0
                        )
                        current_doc = current_doc[1:]

            current_doc.append(piece)
            total += piece_len + (separator_len if len(current_doc) > 1 else 0)

        doc = self._join_docs(current_doc, separator)
        if doc is not None:
            docs.append(doc)

        return docs
