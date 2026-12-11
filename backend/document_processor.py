from io import BytesIO
from pypdf import PdfReader

from backend.embeddings import generate_embeddings
from backend.vector_store import VectorStore


# ==========================================
# VECTOR DATABASE
# ==========================================

vector_store = VectorStore(dimension=384)


# ==========================================
# PROCESS PDF WITH PAGE NUMBERS
# ==========================================

def process_pdf(
    file_content,
    document_name="Unknown.pdf",
    user_id=None
):

    if user_id is None:
        raise ValueError(
            "Authenticated user ID is required."
        )

    # ==========================================
    # READ PDF
    # ==========================================

    pdf = PdfReader(BytesIO(file_content))

    chunks = []
    page_numbers = []

    # ==========================================
    # PAGE-BY-PAGE TEXT EXTRACTION
    # ==========================================

    chunk_size = 500
    overlap = 50

    for page_index, page in enumerate(pdf.pages):

        # PDF page numbers start from 1.
        page_number = page_index + 1

        page_text = page.extract_text() or ""

        page_text = page_text.strip()

        if not page_text:
            continue

        # ==========================================
        # CHUNK TEXT
        # ==========================================

        start = 0

        while start < len(page_text):

            end = start + chunk_size

            chunk = page_text[start:end].strip()

            if chunk:

                chunks.append(chunk)

                # Store original PDF page number.
                page_numbers.append(page_number)

            start += chunk_size - overlap

    # ==========================================
    # CHECK EXTRACTED CONTENT
    # ==========================================

    if not chunks:

        return {
            "message": "No readable text found in this PDF.",
            "chunks_created": 0,
            "document_name": document_name
        }

    # ==========================================
    # GENERATE EMBEDDINGS
    # ==========================================

    embeddings = generate_embeddings(chunks)

    # ==========================================
    # SAVE DOCUMENT WITH PAGE METADATA
    # ==========================================

    vector_store.add_embeddings(
        embeddings=embeddings,
        text_chunks=chunks,
        document_name=document_name,
        user_id=user_id,
        page_numbers=page_numbers
    )

    # ==========================================
    # SUCCESS RESPONSE
    # ==========================================

    return {
        "message": "PDF processed successfully.",
        "document_name": document_name,
        "chunks_created": len(chunks),
        "pages_processed": len(pdf.pages),
        "uploaded_by_user_id": user_id
    }