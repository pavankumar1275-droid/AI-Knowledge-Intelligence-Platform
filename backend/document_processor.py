
from io import BytesIO
import threading

from pypdf import PdfReader

from backend.embeddings import generate_embeddings


# ============================================================
# 1. VECTOR DATABASE CONFIGURATION
# ============================================================

vector_store = None
vector_store_lock = threading.Lock()


def get_vector_store():
    """
    Initialize the FAISS vector database only when required.
    Reuse the same instance throughout the application.
    """

    global vector_store

    if vector_store is None:

        with vector_store_lock:

            if vector_store is None:

                print("Initializing FAISS vector database...")

                # Import only when required to reduce startup loading.
                from backend.vector_store import VectorStore

                vector_store = VectorStore(dimension=384)

                print("FAISS vector database initialized.")

    return vector_store


# ============================================================
# 2. PDF PROCESSING
# ============================================================

def process_pdf(
    file_content,
    document_name="Unknown.pdf",
    user_id=None
):
    """
    Extract PDF text, create chunks, generate embeddings,
    and store the document in the user's vector database.
    """

    if user_id is None:
        raise ValueError("Authenticated user ID is required.")

    if not file_content:
        raise ValueError("Uploaded PDF is empty.")

    # --------------------------------------------------------
    # Read PDF
    # --------------------------------------------------------

    pdf = PdfReader(BytesIO(file_content))

    chunks = []
    page_numbers = []

    # --------------------------------------------------------
    # Chunking configuration
    # --------------------------------------------------------

    chunk_size = 500
    overlap = 50
    step_size = chunk_size - overlap

    # --------------------------------------------------------
    # Extract text page by page
    # --------------------------------------------------------

    for page_index, page in enumerate(pdf.pages):

        page_number = page_index + 1

        page_text = page.extract_text() or ""
        page_text = page_text.strip()

        if not page_text:
            continue

        start = 0

        while start < len(page_text):

            end = start + chunk_size

            chunk = page_text[start:end].strip()

            if chunk:

                chunks.append(chunk)
                page_numbers.append(page_number)

            start += step_size

    # --------------------------------------------------------
    # Handle empty PDF
    # --------------------------------------------------------

    if not chunks:

        return {
            "message": "No readable text found in this PDF.",
            "chunks_created": 0,
            "document_name": document_name,
            "pages_processed": len(pdf.pages)
        }

    # --------------------------------------------------------
    # Generate embeddings
    # --------------------------------------------------------

    print(f"Generating embeddings for {len(chunks)} chunks...")

    embeddings = generate_embeddings(chunks)

    # --------------------------------------------------------
    # Initialize vector database when needed
    # --------------------------------------------------------

    store = get_vector_store()

    # --------------------------------------------------------
    # Store document with user and page metadata
    # --------------------------------------------------------

    store.add_embeddings(
        embeddings=embeddings,
        text_chunks=chunks,
        document_name=document_name,
        user_id=user_id,
        page_numbers=page_numbers
    )

    print(f"Successfully processed: {document_name}")

    # --------------------------------------------------------
    # Return processing information
    # --------------------------------------------------------

    return {
        "message": "PDF processed successfully.",
        "document_name": document_name,
        "chunks_created": len(chunks),
        "pages_processed": len(pdf.pages),
        "uploaded_by_user_id": user_id
    }