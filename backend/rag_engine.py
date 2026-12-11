import re
import math
from collections import defaultdict

from backend.embeddings import generate_embeddings
from backend.document_processor import vector_store
from backend.answer_generator import generate_answer
from backend.reranker import rerank_chunks
from backend.citation_verifier import verify_answer

# ==========================================
# 1. DETECT COMPARISON QUESTIONS
# ==========================================

def is_comparison_question(question):

    comparison_words = [
        "compare",
        "comparison",
        "difference",
        "differences",
        "both documents",
        "all documents",
        "multiple documents",
        "uploaded documents",
        "compare documents",
        "across documents",
        "between documents",
        "two documents",
        "versus",
        " vs "
    ]

    question = f" {question.lower()} "

    return any(
        word in question
        for word in comparison_words
    )


# ==========================================
# 2. TOKENIZE TEXT
# ==========================================

def tokenize(text):

    return re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )


# ==========================================
# 3. KEYWORD SEARCH
# ==========================================

def keyword_search(question, user_id, top_k=20):

    if user_id is None:
        raise ValueError(
            "Authenticated user ID is required."
        )

    query_terms = set(tokenize(question))

    if not query_terms:
        return []

    documents = []

    for index, text in enumerate(vector_store.text_chunks):

        if vector_store.document_user_ids[index] != int(user_id):
            continue

        tokens = tokenize(text)

        if not tokens:
            continue

        token_set = set(tokens)

        matched_terms = query_terms.intersection(token_set)

        if not matched_terms:
            continue

        coverage = len(matched_terms) / len(query_terms)

        frequency = sum(
            tokens.count(term)
            for term in matched_terms
        )

        score = coverage + (
            0.1 * math.log1p(frequency)
        )

        documents.append({
            "text": text,
            "document_name": vector_store.document_names[index],
            "user_id": int(user_id),
            "page_number": vector_store.page_numbers[index],
            "keyword_score": score
        })

    documents.sort(
        key=lambda item: item["keyword_score"],
        reverse=True
    )

    return documents[:top_k]


# ==========================================
# 4. SEMANTIC SEARCH
# ==========================================

def semantic_search(question, user_id, top_k=20):

    if user_id is None:
        raise ValueError(
            "Authenticated user ID is required."
        )

    question_embedding = generate_embeddings(
        [question]
    )[0]

    return vector_store.search_with_metadata(
        query_embedding=question_embedding,
        top_k=top_k,
        user_id=user_id
    )


# ==========================================
# 5. RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    k=60
):

    combined = {}

    # Semantic ranking
    for rank, chunk in enumerate(
        semantic_results,
        start=1
    ):

        key = (
            chunk["document_name"],
            chunk["text"],
            chunk.get("page_number")
        )

        if key not in combined:

            combined[key] = {
                **chunk,
                "semantic_score": 0.0,
                "keyword_rank_score": 0.0,
                "fusion_score": 0.0
            }

        combined[key]["semantic_score"] = (
            1.0 / (k + rank)
        )

    # Keyword ranking
    for rank, chunk in enumerate(
        keyword_results,
        start=1
    ):

        key = (
            chunk["document_name"],
            chunk["text"],
            chunk.get("page_number")
        )

        if key not in combined:

            combined[key] = {
                **chunk,
                "semantic_score": 0.0,
                "keyword_rank_score": 0.0,
                "fusion_score": 0.0
            }

        combined[key]["keyword_rank_score"] = (
            1.0 / (k + rank)
        )

    # Combine rankings
    for chunk in combined.values():

        chunk["fusion_score"] = (
            chunk["semantic_score"]
            + chunk["keyword_rank_score"]
        )

    return sorted(
        combined.values(),
        key=lambda item: item["fusion_score"],
        reverse=True
    )


# ==========================================
# 6. BALANCE RESULTS ACROSS DOCUMENTS
# ==========================================

def balance_document_chunks(chunks, limit):

    documents = defaultdict(list)

    seen_chunks = set()

    for chunk in chunks:

        document_name = chunk.get(
            "document_name",
            "Unknown document"
        )

        chunk_text = chunk.get(
            "text",
            ""
        ).strip()

        if not chunk_text:
            continue

        key = (
            document_name,
            chunk_text,
            chunk.get("page_number")
        )

        if key in seen_chunks:
            continue

        seen_chunks.add(key)

        documents[document_name].append(chunk)

    selected_chunks = []

    document_names = list(documents.keys())

    max_chunks = max(
        (len(items) for items in documents.values()),
        default=0
    )

    # Round-robin selection
    for index in range(max_chunks):

        for document_name in document_names:

            document_chunks = documents[document_name]

            if index < len(document_chunks):

                selected_chunks.append(
                    document_chunks[index]
                )

                if len(selected_chunks) >= limit:
                    return selected_chunks

    return selected_chunks


# ==========================================
# 7. ADVANCED HYBRID RETRIEVAL
# ==========================================

def retrieve_relevant_chunks(
    question,
    user_id,
    top_k=3
):

    if user_id is None:
        raise ValueError(
            "Authenticated user ID is required."
        )

    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1."
        )

    comparison = is_comparison_question(question)

    result_limit = (
        max(top_k, 8)
        if comparison
        else top_k
    )

    candidate_limit = max(
        result_limit * 10,
        50
    )

    # STEP 1: Semantic search
    semantic_results = semantic_search(
        question=question,
        user_id=user_id,
        top_k=candidate_limit
    )

    # STEP 2: Keyword search
    keyword_results = keyword_search(
        question=question,
        user_id=user_id,
        top_k=candidate_limit
    )

    # STEP 3: Reciprocal Rank Fusion
    fused_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )

    if not fused_results:
        return []

    # STEP 4: Cross-Encoder reranking
    reranked_results = rerank_chunks(
        question=question,
        chunks=fused_results,
        top_k=len(fused_results)
    )

    # STEP 5: Balance comparison results
    if comparison:

        relevant_chunks = balance_document_chunks(
            reranked_results,
            result_limit
        )

    else:

        relevant_chunks = reranked_results[:result_limit]

    return relevant_chunks


# ==========================================
# 8. BUILD PAGE-AWARE DOCUMENT CONTEXT
# ==========================================

def build_document_context(relevant_chunks):

    context_parts = []

    for index, chunk in enumerate(
        relevant_chunks,
        start=1
    ):

        document_name = chunk.get(
            "document_name",
            "Unknown document"
        )

        page_number = chunk.get("page_number")

        if page_number is not None:

            page_info = (
                f"PAGE NUMBER: {page_number}"
            )

        else:

            page_info = (
                "PAGE NUMBER: Not available "
                "for this older document"
            )

        context_parts.append(
            f"""
SOURCE {index}

DOCUMENT: {document_name}

{page_info}

CONTENT:
{chunk['text']}
"""
        )

    return "\n\n".join(context_parts)


# ==========================================
# 9. IDENTIFY SOURCE DOCUMENTS
# ==========================================

def identify_source_documents(relevant_chunks):

    return sorted({
        chunk["document_name"]
        for chunk in relevant_chunks
    })


# ==========================================
# 10. IDENTIFY SOURCE PAGES
# ==========================================

def identify_source_pages(relevant_chunks):

    source_pages = []

    seen_pages = set()

    for chunk in relevant_chunks:

        page_number = chunk.get("page_number")

        if page_number is None:
            continue

        page_reference = {
            "document_name": chunk.get("document_name"),
            "page_number": page_number
        }

        page_key = (
            page_reference["document_name"],
            page_reference["page_number"]
        )

        if page_key not in seen_pages:

            seen_pages.add(page_key)

            source_pages.append(page_reference)

    return source_pages


# ==========================================
# 11. CITATION VERIFICATION
# ==========================================

def evaluate_citations(
    answer,
    relevant_chunks,
    mode="document"
):

    verification = verify_answer(
        answer=answer,
        source_chunks=relevant_chunks,
        mode=mode
    )

    verification["verification_scope"] = (
        "Checks lexical evidence overlap against "
        "retrieved uploaded-document passages."
    )

    if mode == "ai":

        verification["assessment_note"] = (
            "AI mode may include general knowledge. "
            "This assessment checks support from uploaded "
            "documents only. An unsupported claim is not "
            "necessarily incorrect."
        )

    else:

        verification["assessment_note"] = (
            "This is an automated lexical evidence check. "
            "It does not guarantee factual accuracy or "
            "prove that every statement is correct."
        )

    return verification


# ==========================================
# 12. ANSWER QUESTION
# ==========================================

def answer_question(
    question,
    user_id,
    mode="document",
    top_k=3,
    conversation_history=None
):

    if user_id is None:
        raise ValueError(
            "Authenticated user ID is required."
        )

    if conversation_history is None:
        conversation_history = []

    # ======================================
    # RETRIEVE PREVIOUS USER QUESTIONS
    # ======================================

    previous_questions = [
        message["content"]
        for message in conversation_history
        if message.get("role") == "user"
        and message.get("content")
    ][-2:]

    retrieval_question = " ".join(
        previous_questions + [question]
    )

    # ======================================
    # RETRIEVE RELEVANT CHUNKS
    # ======================================

    relevant_chunks = retrieve_relevant_chunks(
        question=retrieval_question,
        user_id=user_id,
        top_k=top_k
    )

    # ======================================
    # HANDLE MISSING INFORMATION
    # ======================================

    if not relevant_chunks:

        answer = (
            "No relevant information found "
            "in your uploaded documents."
        )

        return {
            "question": question,
            "mode": mode,
            "answer": answer,
            "source_documents": [],
            "source_chunks": [],
            "source_pages": [],
            "citation_verification": {
                "verification_status": "not_evaluated",
                "grounding_score": 0.0,
                "total_claims": 0,
                "supported_claims": 0,
                "partially_supported_claims": 0,
                "unsupported_claims": 0,
                "claims": [],
                "verification_method": (
                    "Lexical evidence matching"
                ),
                "assessment_note": (
                    "No relevant document passages "
                    "were retrieved."
                )
            },
            "retrieval_method": (
                "Hybrid Search + RRF + Cross-Encoder"
            )
        }

    # ======================================
    # BUILD DOCUMENT CONTEXT
    # ======================================

    context = build_document_context(
        relevant_chunks
    )

    # ======================================
    # GENERATE GEMINI ANSWER
    # ======================================

    answer = generate_answer(
        question=question,
        context=context,
        mode=mode,
        conversation_history=conversation_history
    )

    # ======================================
    # IDENTIFY SOURCE DOCUMENTS
    # ======================================

    source_documents = identify_source_documents(
        relevant_chunks
    )

    # ======================================
    # IDENTIFY SOURCE PAGES
    # ======================================

    source_pages = identify_source_pages(
        relevant_chunks
    )

    # ======================================
    # VERIFY ANSWER CLAIMS
    # ======================================

    citation_verification = evaluate_citations(
        answer=answer,
        relevant_chunks=relevant_chunks,
        mode=mode
    )

    # ======================================
    # FINAL RESPONSE
    # ======================================

    return {
        "question": question,
        "mode": mode,
        "answer": answer,
        "source_documents": source_documents,
        "source_chunks": relevant_chunks,
        "source_pages": source_pages,
        "citation_verification": citation_verification,
        "retrieval_method": (
            "Hybrid Search + Reciprocal Rank Fusion "
            "+ Cross-Encoder Reranking "
            "+ Page-Aware Retrieval "
            "+ Citation Verification"
        )
    }