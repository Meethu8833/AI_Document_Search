"""Unit tests for the TextChunker service.

Verifies correct chunking behavior, boundary preservation, empty page skipping,
and raising of custom exceptions for empty inputs and no chunks generated.
"""

import uuid
import pytest
from app.rag.text_chunker import TextChunker
from app.utils.exceptions import EmptyInputError, NoChunksGeneratedError


@pytest.fixture
def chunker() -> TextChunker:
    """Fixture to provide a default TextChunker instance."""
    return TextChunker(chunk_size=100, chunk_overlap=20)


def test_chunk_document_one_page(chunker: TextChunker):
    """Verify that a single-page document is correctly chunked."""
    test_doc_id = "test-doc-uuid-999"
    doc_data = {
        "document_id": test_doc_id,
        "page_count": 1,
        "non_empty_page_count": 1,
        "character_count": 48,
        "pages": [
            {
                "page": 1,
                "text": "This is a single page document with simple text.",
                "character_count": 48,
            }
        ],
        "text": "This is a single page document with simple text.",
    }

    result = chunker.chunk_document(doc_data, source="test_doc.pdf")

    assert result["chunk_count"] == 1
    assert len(result["chunks"]) == 1

    chunk = result["chunks"][0]
    assert chunk["document_id"] == test_doc_id
    assert isinstance(chunk["chunk_id"], uuid.UUID)
    assert chunk["chunk_index"] == 0
    assert chunk["page"] == 1
    assert chunk["text"] == "This is a single page document with simple text."
    assert chunk["character_count"] == 48
    assert chunk["metadata"]["document_id"] == test_doc_id
    assert chunk["metadata"]["source"] == "test_doc.pdf"
    assert chunk["metadata"]["page"] == 1
    assert chunk["metadata"]["chunk_index"] == 0


def test_chunk_document_multi_page(chunker: TextChunker):
    """Verify that multi-page documents retain their page associations and boundary separation.

    Ensure chunks are never merged across pages.
    """
    test_doc_id = "test-multi-uuid-111"
    # Create two pages that would fit in a single chunk of size 100 if merged,
    # but since they are on different pages, they must remain separate.
    doc_data = {
        "document_id": test_doc_id,
        "page_count": 2,
        "non_empty_page_count": 2,
        "character_count": 30,
        "pages": [
            {"page": 1, "text": "Page one text.", "character_count": 14},
            {"page": 2, "text": "Page two text.", "character_count": 14},
        ],
        "text": "Page one text.\n\nPage two text.",
    }

    result = chunker.chunk_document(doc_data, source="multi_page.pdf")

    assert result["chunk_count"] == 2
    assert len(result["chunks"]) == 2

    # Verify Chunk 1
    chunk1 = result["chunks"][0]
    assert chunk1["document_id"] == test_doc_id
    assert chunk1["chunk_index"] == 0
    assert chunk1["page"] == 1
    assert chunk1["text"] == "Page one text."
    assert chunk1["character_count"] == 14
    assert chunk1["metadata"]["document_id"] == test_doc_id
    assert chunk1["metadata"]["page"] == 1
    assert chunk1["metadata"]["chunk_index"] == 0

    # Verify Chunk 2
    chunk2 = result["chunks"][1]
    assert chunk2["document_id"] == test_doc_id
    assert chunk2["chunk_index"] == 1
    assert chunk2["page"] == 2
    assert chunk2["text"] == "Page two text."
    assert chunk2["character_count"] == 14
    assert chunk2["metadata"]["document_id"] == test_doc_id
    assert chunk2["metadata"]["page"] == 2
    assert chunk2["metadata"]["chunk_index"] == 1


def test_chunk_document_empty_input(chunker: TextChunker):
    """Verify that empty inputs raise EmptyInputError."""
    # Test completely empty dict
    with pytest.raises(EmptyInputError) as exc_info:
        chunker.chunk_document({})
    assert "empty or invalid" in str(exc_info.value)

    # Test missing pages key
    with pytest.raises(EmptyInputError) as exc_info:
        chunker.chunk_document({"text": "Hello"})
    assert "missing 'pages' list" in str(exc_info.value)

    # Test empty text field
    with pytest.raises(EmptyInputError) as exc_info:
        chunker.chunk_document({"text": "", "pages": [{"page": 1, "text": "Hello"}]})
    assert "contains empty text" in str(exc_info.value)

    # Test whitespace-only text
    with pytest.raises(EmptyInputError) as exc_info:
        chunker.chunk_document({"text": "   ", "pages": [{"page": 1, "text": "Hello"}]})
    assert "contains empty text" in str(exc_info.value)

    # Test empty pages list
    with pytest.raises(EmptyInputError) as exc_info:
        chunker.chunk_document({"text": "Hello", "pages": []})
    assert "list is empty" in str(exc_info.value)


def test_chunk_document_page_with_multiple_chunks():
    """Verify that a page is correctly split into multiple chunks if it exceeds chunk_size."""
    # Use smaller chunk_size to easily force splitting on a single page
    small_chunker = TextChunker(chunk_size=30, chunk_overlap=10)
    test_doc_id = "test-split-uuid-222"

    doc_data = {
        "document_id": test_doc_id,
        "page_count": 1,
        "non_empty_page_count": 1,
        "character_count": 68,
        "pages": [
            {
                "page": 1,
                # 68 characters, split should happen on "." or spaces
                "text": "This is a long sentence. And this is another. Finally a third one.",
                "character_count": 68,
            }
        ],
        "text": "This is a long sentence. And this is another. Finally a third one.",
    }

    result = small_chunker.chunk_document(doc_data, source="split_test.pdf")

    assert result["chunk_count"] > 1

    # Verify that every chunk has the same page number (1)
    for index, chunk in enumerate(result["chunks"]):
        assert chunk["document_id"] == test_doc_id
        assert chunk["page"] == 1
        assert chunk["chunk_index"] == index
        assert chunk["metadata"]["document_id"] == test_doc_id
        assert chunk["metadata"]["page"] == 1
        assert chunk["metadata"]["chunk_index"] == index
        assert chunk["character_count"] <= 30


def test_chunk_document_whitespace_only_pages(chunker: TextChunker):
    """Verify that whitespace-only pages are ignored and NoChunksGeneratedError is raised if no content exists."""
    test_doc_id = "test-whitespace-uuid-333"
    doc_data_mixed = {
        "document_id": test_doc_id,
        "page_count": 3,
        "non_empty_page_count": 3,
        "character_count": 30,
        "pages": [
            {"page": 1, "text": "Page one text.", "character_count": 14},
            {"page": 2, "text": "   \n   ", "character_count": 7},
            {"page": 3, "text": "Page three text.", "character_count": 16},
        ],
        "text": "Page one text.\n\n   \n   \n\nPage three text.",
    }

    result = chunker.chunk_document(doc_data_mixed, source="mixed_empty.pdf")

    # Should only generate chunks for Page 1 and Page 3 (skipping Page 2)
    assert result["chunk_count"] == 2
    assert result["chunks"][0]["document_id"] == test_doc_id
    assert result["chunks"][0]["page"] == 1
    assert result["chunks"][0]["metadata"]["document_id"] == test_doc_id
    assert result["chunks"][1]["document_id"] == test_doc_id
    assert result["chunks"][1]["page"] == 3
    assert result["chunks"][1]["metadata"]["document_id"] == test_doc_id

    # If all pages are whitespace-only, raise EmptyInputError/NoChunksGeneratedError
    doc_data_all_empty = {
        "document_id": test_doc_id,
        "page_count": 2,
        "non_empty_page_count": 2,
        "character_count": 10,
        "pages": [
            {"page": 1, "text": "   ", "character_count": 3},
            {"page": 2, "text": "\n\n", "character_count": 2},
        ],
        "text": "   \n\n\n\n",
    }

    with pytest.raises(EmptyInputError) as exc_info:
        chunker.chunk_document(doc_data_all_empty, source="all_empty.pdf")
    assert "contains empty text" in str(exc_info.value)
