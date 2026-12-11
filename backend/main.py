from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from pydantic import BaseModel
from typing import Literal

# ==========================================
# EXISTING PROJECT MODULES
# ==========================================

from backend.document_processor import process_pdf, vector_store
from backend.rag_engine import answer_question
from backend.conversation_memory import conversation_memory
from backend.analytics_store import analytics_store

# ==========================================
# AUTHENTICATION MODULES
# ==========================================

from backend.auth.database import Base, engine
from backend.auth import models
from backend.auth.routes import router as auth_router, get_current_user
from backend.auth.models import User


# ==========================================
# DATABASE INITIALIZATION
# ==========================================

Base.metadata.create_all(bind=engine)


# ==========================================
# FASTAPI CONFIGURATION
# ==========================================

app = FastAPI(
    title="AI Knowledge Intelligence Platform",
    description="An AI-powered document intelligence system",
    version="2.7.0"
)


# ==========================================
# AUTHENTICATION ROUTER
# ==========================================

app.include_router(auth_router)


# ==========================================
# QUESTION REQUEST MODEL
# ==========================================

class QuestionRequest(BaseModel):
    question: str
    mode: Literal["document", "ai"] = "document"
    conversation_id: str = "default"


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to AI Knowledge Intelligence Platform",
        "status": "Running successfully",
        "version": "2.7.0"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():
    return {"status": "healthy"}


# ==========================================
# UPLOAD PDF - USER SPECIFIC
# ==========================================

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

        if (
            not uploaded_file.filename
            or not uploaded_file.filename.lower().endswith(".pdf")
        ):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are allowed."
            )

        file_content = await uploaded_file.read()

        if len(file_content) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail=f"{uploaded_file.filename} exceeds the 10 MB limit."
            )

        try:

            result = process_pdf(
                file_content=file_content,
                document_name=uploaded_file.filename,
                user_id=current_user.id
            )

            if result.get("chunks_created", 0) > 0:

                analytics_store.record_upload(
                    uploaded_file.filename,
                    result["chunks_created"]
                )

            results.append({
                "filename": uploaded_file.filename,
                **result
            })

        except Exception as error:

            raise HTTPException(
                status_code=400,
                detail=f"PDF processing failed: {str(error)}"
            )

    return {
        "message": "PDF upload processing completed.",
        "uploaded_by": current_user.email,
        "user_id": current_user.id,
        "documents_processed": len(results),
        "results": results
    }


# ==========================================
# GET DOCUMENTS - USER SPECIFIC
# ==========================================

@app.get("/documents")
def get_documents(
    current_user: User = Depends(get_current_user)
):

    try:

        documents = vector_store.list_documents(
            user_id=current_user.id
        )

        return {
            "user_id": current_user.id,
            "total_documents": len(documents),
            "documents": documents
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve documents: {str(error)}"
        )


# ==========================================
# DELETE DOCUMENT - USER SPECIFIC
# ==========================================

@app.delete("/documents/{document_name}")
def delete_document(
    document_name: str,
    current_user: User = Depends(get_current_user)
):

    try:

        result = vector_store.delete_document(
            document_name=document_name,
            user_id=current_user.id
        )

        if not result["success"]:

            raise HTTPException(
                status_code=404,
                detail="Document not found in your account."
            )

        analytics_store.record_deletion(document_name)

        return result

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Document deletion failed: {str(error)}"
        )


# ==========================================
# ASK QUESTION - USER SPECIFIC
# ==========================================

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

        user_conversation_id = (
            f"user-{current_user.id}:{request.conversation_id}"
        )

        history = conversation_memory.get_history(
            user_conversation_id
        )

        result = answer_question(
            question=request.question,
            user_id=current_user.id,
            mode=request.mode,
            conversation_history=history
        )

        analytics_store.record_question(
            request.mode,
            result.get("source_documents", [])
        )

        conversation_memory.add_message(
            user_conversation_id,
            "user",
            request.question
        )

        conversation_memory.add_message(
            user_conversation_id,
            "assistant",
            result["answer"]
        )

        return result

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Question processing failed: {str(error)}"
        )


# ==========================================
# GET CONVERSATION - USER SPECIFIC
# ==========================================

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


# ==========================================
# CLEAR CONVERSATION - USER SPECIFIC
# ==========================================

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


# ==========================================
# ANALYTICS - AUTHENTICATED
# ==========================================

@app.get("/analytics")
def get_analytics(
    current_user: User = Depends(get_current_user)
):

    try:

        return analytics_store.get_analytics()

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve analytics: {str(error)}"
        )