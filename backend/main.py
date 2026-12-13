import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Depends
)
from pydantic import BaseModel, Field

# ============================================================
# 1. LOGGING
# ============================================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ============================================================
# 2. PROJECT MODULES
# ============================================================

from backend.document_processor import (
    process_pdf,
    get_vector_store
)

from backend.rag_engine import answer_question

from backend.conversation_memory import conversation_memory

from backend.analytics_store import analytics_store


# ============================================================
# 3. AUTHENTICATION MODULES
# ============================================================

from backend.auth.database import Base, engine

# Import models so SQLAlchemy registers the User table.
from backend.auth import models

from backend.auth.routes import (
    router as auth_router,
    get_current_user
)

from backend.auth.models import User


# ============================================================
# 4. DATABASE INITIALIZATION
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    try:
        logger.info("Initializing database tables...")

        Base.metadata.create_all(bind=engine)

        logger.info("Database initialization successful.")

    except Exception:
        logger.exception("Database initialization failed.")
        raise

    yield

    logger.info("Application shutdown completed.")


# ============================================================
# 5. FASTAPI CONFIGURATION
# ============================================================

app = FastAPI(
    title="AI Knowledge Intelligence Platform",

    description=(
        "An AI-powered document intelligence platform "
        "with JWT authentication, PDF processing, hybrid RAG, "
        "semantic search, keyword search, citation verification, "
        "conversation memory and user-specific analytics."
    ),

    version="2.8.0",

    lifespan=lifespan
)


# ============================================================
# 6. AUTHENTICATION ROUTER
# ============================================================

app.include_router(auth_router)


# ============================================================
# 7. QUESTION REQUEST MODEL
# ============================================================

class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=10000
    )

    mode: Literal["document", "ai"] = "document"

    conversation_id: str = Field(
        default="default",
        min_length=1,
        max_length=100
    )


# ============================================================
# 8. HOME
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Welcome to AI Knowledge Intelligence Platform",

        "status": "Running successfully",

        "version": "2.8.0",

        "features": [
            "JWT Authentication",
            "PostgreSQL Database",
            "PDF Document Processing",
            "Hybrid RAG Retrieval",
            "Semantic Search",
            "Keyword Search",
            "Reciprocal Rank Fusion",
            "Cross-Encoder Reranking",
            "Page-Aware Retrieval",
            "Citation Verification",
            "Conversation Memory",
            "User-Specific Analytics",
            "Lazy Vector Store Initialization"
        ]
    }


# ============================================================
# 9. HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",

        "service": "AI Knowledge Intelligence Platform",

        "version": "2.8.0"
    }


# ============================================================
# 10. UPLOAD PDF - USER SPECIFIC
# ============================================================

@app.post("/upload-pdf")
async def upload_pdf(

    current_user: User = Depends(get_current_user),

    file: UploadFile | None = File(default=None),

    files: list[UploadFile] | None = File(default=None)

):

    uploaded_files = files or ([file] if file else [])

    if not uploaded_files:

        raise HTTPException(
            status_code=400,
            detail="Please upload at least one PDF file."
        )

    results = []

    for uploaded_file in uploaded_files:

        try:

            # Validate filename.
            if (
                not uploaded_file.filename
                or not uploaded_file.filename.lower().endswith(".pdf")
            ):

                raise HTTPException(
                    status_code=400,
                    detail="Only PDF files are allowed."
                )

            # Read uploaded file.
            file_content = await uploaded_file.read()

            # Validate empty file.
            if not file_content:

                raise HTTPException(
                    status_code=400,
                    detail=f"{uploaded_file.filename} is empty."
                )

            # Maximum file size: 10 MB.
            if len(file_content) > 10 * 1024 * 1024:

                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"{uploaded_file.filename} "
                        "exceeds the 10 MB limit."
                    )
                )

            # Process PDF for the logged-in user.
            result = process_pdf(
                file_content=file_content,

                document_name=uploaded_file.filename,

                user_id=current_user.id
            )

            # Record upload in user-specific analytics.
            chunks_created = result.get("chunks_created", 0)

            if chunks_created > 0:

                analytics_store.record_upload(
                    uploaded_file.filename,
                    chunks_created,
                    user_id=current_user.id
                )

            results.append({
                "filename": uploaded_file.filename,
                **result
            })

            logger.info(
                "PDF processed successfully for user_id=%s",
                current_user.id
            )

        except HTTPException:
            raise

        except Exception:

            logger.exception(
                "PDF processing failed for user_id=%s",
                current_user.id
            )

            raise HTTPException(
                status_code=500,
                detail="PDF processing failed. Please try again."
            )

        finally:

            await uploaded_file.close()

    return {

        "message": "PDF upload processing completed.",

        "uploaded_by": current_user.email,

        "user_id": current_user.id,

        "documents_processed": len(results),

        "results": results
    }


# ============================================================
# 11. GET DOCUMENTS - USER SPECIFIC
# ============================================================

@app.get("/documents")
def get_documents(

    current_user: User = Depends(get_current_user)

):

    try:

        store = get_vector_store()

        documents = store.list_documents(
            user_id=current_user.id
        )

        return {

            "user_id": current_user.id,

            "total_documents": len(documents),

            "documents": documents
        }

    except Exception:

        logger.exception(
            "Document retrieval failed for user_id=%s",
            current_user.id
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve documents."
        )


# ============================================================
# 12. DELETE DOCUMENT - USER SPECIFIC
# ============================================================

@app.delete("/documents/{document_name}")
def delete_document(

    document_name: str,

    current_user: User = Depends(get_current_user)

):

    try:

        store = get_vector_store()

        result = store.delete_document(
            document_name=document_name,
            user_id=current_user.id
        )

        if not result.get("success"):

            raise HTTPException(
                status_code=404,
                detail="Document not found in your account."
            )

        # Record deletion for this user.
        analytics_store.record_deletion(
            document_name,
            user_id=current_user.id
        )

        return result

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Document deletion failed for user_id=%s",
            current_user.id
        )

        raise HTTPException(
            status_code=500,
            detail="Document deletion failed."
        )


# ============================================================
# 13. ASK QUESTION - USER SPECIFIC
# ============================================================

@app.post("/ask")
def ask_question(

    request: QuestionRequest,

    current_user: User = Depends(get_current_user)

):

    if not request.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    try:

        # Create a user-specific conversation ID.
        user_conversation_id = (
            f"user-{current_user.id}:{request.conversation_id}"
        )

        # Retrieve conversation history.
        history = conversation_memory.get_history(
            user_conversation_id
        )

        # Generate answer using RAG engine.
        result = answer_question(

            question=request.question,

            user_id=current_user.id,

            mode=request.mode,

            conversation_history=history

        )

        # Record question in user-specific analytics.
        analytics_store.record_question(

            request.mode,

            result.get("source_documents", []),

            user_id=current_user.id

        )

        # Save user message.
        conversation_memory.add_message(

            user_conversation_id,

            "user",

            request.question

        )

        # Save assistant response.
        conversation_memory.add_message(

            user_conversation_id,

            "assistant",

            result["answer"]

        )

        return result

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Question processing failed for user_id=%s",
            current_user.id
        )

        raise HTTPException(
            status_code=500,
            detail="Question processing failed. Please try again."
        )


# ============================================================
# 14. GET CONVERSATION - USER SPECIFIC
# ============================================================

@app.get("/conversations/{conversation_id}")
def get_conversation(

    conversation_id: str,

    current_user: User = Depends(get_current_user)

):

    user_conversation_id = (
        f"user-{current_user.id}:{conversation_id}"
    )

    history = conversation_memory.get_history(
        user_conversation_id
    )

    return {

        "conversation_id": conversation_id,

        "total_messages": len(history),

        "history": history

    }


# ============================================================
# 15. CLEAR CONVERSATION - USER SPECIFIC
# ============================================================

@app.delete("/conversations/{conversation_id}")
def clear_conversation(

    conversation_id: str,

    current_user: User = Depends(get_current_user)

):

    user_conversation_id = (
        f"user-{current_user.id}:{conversation_id}"
    )

    return conversation_memory.clear_history(
        user_conversation_id
    )


# ============================================================
# 16. ANALYTICS - USER SPECIFIC
# ============================================================

@app.get("/analytics")
def get_analytics(

    current_user: User = Depends(get_current_user)

):

    try:

        # Return analytics belonging only to this user.
        return analytics_store.get_analytics(
            user_id=current_user.id
        )

    except Exception:

        logger.exception(
            "Analytics retrieval failed for user_id=%s",
            current_user.id
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve analytics."
        )