from backend.rag_engine import (
    is_comparison_question,
    balance_document_chunks
)


def test_comparison_question():

    assert is_comparison_question(
        "Compare my uploaded documents"
    )


def test_normal_question():

    assert not is_comparison_question(
        "Explain image compression"
    )


def test_document_balancing():

    chunks = [
        {"document_name": "A.pdf", "text": "A1"},
        {"document_name": "A.pdf", "text": "A2"},
        {"document_name": "A.pdf", "text": "A3"},
        {"document_name": "B.pdf", "text": "B1"},
        {"document_name": "B.pdf", "text": "B2"},
    ]

    result = balance_document_chunks(chunks, 4)

    document_names = [
        chunk["document_name"]
        for chunk in result
    ]

    assert len(result) == 4
    assert "A.pdf" in document_names
    assert "B.pdf" in document_names


def test_duplicate_chunks():

    chunks = [
        {"document_name": "A.pdf", "text": "Same content"},
        {"document_name": "A.pdf", "text": "Same content"},
        {"document_name": "B.pdf", "text": "Other content"},
    ]

    result = balance_document_chunks(chunks, 5)

    assert len(result) == 2