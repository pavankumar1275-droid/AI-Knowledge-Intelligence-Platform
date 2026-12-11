import re
import math

from collections import defaultdict

from backend.embeddings import generate_embeddings
from backend.document_processor import get_vector_store
from backend.answer_generator import generate_answer
from backend.reranker import rerank_chunks
from backend.citation_verifier import verify_answer


# ============================================================
# 1. DETECT COMPARISON QUESTIONS
# ============================================================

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

    return any(word in question for word in comparison_words)


# ============================================================
# 2. TOKENIZE TEXT
# ============================================================

def tokenize(text):

    return re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )


# ============================================================
# 3. DETECT REQUESTED DOCUMENT
# ============================================================

def detect_requested_document(question, user_id):

    if user_id is None:
        raise ValueError("Authenticated user ID is required.")

    store = get_vector_store()

    question_lower = question.lower()

    available_documents = set()

    for index, document_name in enumerate(store.document_names):

        owner_id = store.document_user_ids[index]

        if owner_id is None:
            continue

        if int(owner_id) != int(user_id):
            continue

        available_documents.add(document_name)

    # Don't restrict retrieval for comparison questions.
    if is_comparison_question(question):
        return None

    # Match complete filenames, not partial words.
    for document_name in sorted(
        available_documents,
        key=len,
        reverse=True
    ):

        if document_name.lower() in question_lower:
            return document_name

    return None


# ============================================================
# 4. KEYWORD SEARCH
# ============================================================

def keyword_search(
    question,
    user_id,
    top_k=20,
    document_name=None
):

    if user_id is None:
        raise ValueError("Authenticated user ID is required.")

    if top_k <= 0:
        return []

    store = get_vector_store()

    query_terms = set(tokenize(question))

    if not query_terms:
        return []

    results = []

    for index, text in enumerate(store.text_chunks):

        owner_id = store.document_user_ids[index]

        if owner_id is None or int(owner_id) != int(user_id):
            continue

        current_document = store.document_names[index]

        if (
            document_name is not None
            and current_document != document_name
        ):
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

        results.append({

            "text": text,

            "document_name": current_document,

            "user_id": int(user_id),

            "page_number": store.page_numbers[index],

            "keyword_score": score

        })

    results.sort(
        key=lambda item: item["keyword_score"],
        reverse=True
    )

    return results[:top_k]


# ============================================================
# 5. SEMANTIC SEARCH
# ============================================================

def semantic_search(
    question,
    user_id,
    top_k=20,
    document_name=None
):

    if user_id is None:
        raise ValueError("Authenticated user ID is required.")

    if top_k <= 0:
        return []

    store = get_vector_store()

    question_embedding = generate_embeddings(
        [question],
        task_type="RETRIEVAL_QUERY"
    )[0]

    # Retrieve enough candidates before applying
    # document-specific filtering.
    search_limit = max(
        top_k,
        len(store.text_chunks)
        if document_name is not None
        else top_k
    )

    results = store.search_with_metadata(
        query_embedding=question_embedding,
        top_k=search_limit,
        user_id=user_id
    )

    filtered_results = []

    for chunk in results:

        if (
            document_name is not None
            and chunk.get("document_name") != document_name
        ):
            continue

        filtered_results.append(chunk)

    return filtered_results[:top_k]


# ============================================================
# 6. RECIPROCAL RANK FUSION
# ============================================================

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

    # Combine ranking scores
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


# ============================================================
# 7. REMOVE DUPLICATE CHUNKS
# ============================================================

def remove_duplicate_chunks(chunks):

    unique_chunks = []
    seen = set()

    for chunk in chunks:

        text = chunk.get("text", "").strip()

        key = (
            chunk.get("document_name"),
            re.sub(r"\s+", " ", text).lower()
        )

        if not text or key in seen:
            continue

        seen.add(key)

        unique_chunks.append(chunk)

    return unique_chunks


# ============================================================
# 8. BALANCE RESULTS ACROSS DOCUMENTS
# ============================================================

def balance_document_chunks(chunks, limit):

    if limit <= 0:
        return []

    # Remove duplicate chunks from the same document
    unique_chunks = []
    seen_chunks = set()

    for chunk in chunks:

        document_name = chunk.get(
            "document_name",
            "Unknown document"
        )

        text = " ".join(
            str(chunk.get("text", "")).split()
        ).casefold()

        # Preserve chunks that have no text
        if not text:
            unique_chunks.append(chunk)
            continue

        duplicate_key = (
            document_name,
            text
        )

        if duplicate_key not in seen_chunks:

            seen_chunks.add(duplicate_key)
            unique_chunks.append(chunk)

    # Group unique chunks by document
    documents = defaultdict(list)

    for chunk in unique_chunks:

        document_name = chunk.get(
            "document_name",
            "Unknown document"
        )

        documents[document_name].append(chunk)

    selected_chunks = []

    document_names = list(documents.keys())

    max_chunks = max(
        (
            len(items)
            for items in documents.values()
        ),
        default=0
    )

    # Balance chunks across documents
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

# ============================================================
# 9. ADVANCED HYBRID RETRIEVAL
# ============================================================

def retrieve_relevant_chunks(
    question,
    user_id,
    top_k=3,
    document_name=None
):

    if user_id is None:
        raise ValueError("Authenticated user ID is required.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    comparison = is_comparison_question(question)

    # Automatically identify a requested PDF.
    if document_name is None and not comparison:

        document_name = detect_requested_document(
            question,
            user_id
        )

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
        top_k=candidate_limit,
        document_name=document_name
    )

    # STEP 2: Keyword search
    keyword_results = keyword_search(
        question=question,
        user_id=user_id,
        top_k=candidate_limit,
        document_name=document_name
    )

    # STEP 3: Reciprocal Rank Fusion
    fused_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )

    if not fused_results:
        return []

    # STEP 4: Remove duplicates
    fused_results = remove_duplicate_chunks(
        fused_results
    )

    # STEP 5: Cross-Encoder reranking
    reranked_results = rerank_chunks(
        question=question,
        chunks=fused_results,
        top_k=len(fused_results)
    )

    # STEP 6: Remove duplicates again
    reranked_results = remove_duplicate_chunks(
        reranked_results
    )

    # STEP 7: Balance comparison results
    if comparison:

        relevant_chunks = balance_document_chunks(
            reranked_results,
            result_limit
        )

    else:

        relevant_chunks = reranked_results[:result_limit]

    return relevant_chunks


# ============================================================
# 10. BUILD PAGE-AWARE DOCUMENT CONTEXT
# ============================================================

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

            page_info = f"PAGE NUMBER: {page_number}"

        else:

            page_info = "PAGE NUMBER: Not available"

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


# ============================================================
# 11. IDENTIFY SOURCE DOCUMENTS
# ============================================================

def identify_source_documents(relevant_chunks):

    return sorted({
        chunk["document_name"]
        for chunk in relevant_chunks
    })


# ============================================================
# 12. IDENTIFY SOURCE PAGES
# ============================================================

def identify_source_pages(relevant_chunks):

    source_pages = []

    seen_pages = set()

    for chunk in relevant_chunks:

        page_number = chunk.get("page_number")

        if page_number is None:
            continue

        document_name = chunk.get("document_name")

        page_key = (
            document_name,
            page_number
        )

        if page_key in seen_pages:
            continue

        seen_pages.add(page_key)

        source_pages.append({

            "document_name": document_name,

            "page_number": page_number

        })

    return source_pages


# ============================================================
# 13. CITATION VERIFICATION
# ============================================================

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
        "Checks lexical and semantic evidence "
        "against retrieved uploaded-document passages."
    )

    if mode == "ai":

        verification["assessment_note"] = (
            "AI mode may include general knowledge. "
            "This assessment checks support from uploaded "
            "documents only. Unsupported claims are not "
            "necessarily incorrect."
        )

    else:

        verification["assessment_note"] = (
            "This is an automated evidence check. "
            "It does not guarantee factual accuracy "
            "or prove that every statement is correct."
        )

    return verification


# ============================================================
# 14. ANSWER QUESTION
# ============================================================

def answer_question(
    question,
    user_id,
    mode="document",
    top_k=3,
    conversation_history=None
):

    if user_id is None:
        raise ValueError("Authenticated user ID is required.")

    if mode not in ("document", "ai"):
        raise ValueError(
            "Mode must be 'document' or 'ai'."
        )

    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1."
        )

    if conversation_history is None:
        conversation_history = []

    # Use the current question for retrieval.
    # Previous questions remain available to Gemini
    # for conversational context.

    relevant_chunks = retrieve_relevant_chunks(
        question=question,
        user_id=user_id,
        top_k=top_k
    )

    # HANDLE MISSING INFORMATION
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
                    "No claims evaluated"
                ),

                "assessment_note": (
                    "No relevant document passages "
                    "were retrieved."
                ),

                "mode": mode

            },

            "retrieval_method": (
                "Gemini Embeddings + Hybrid Search "
                "+ RRF + Cross-Encoder Reranking "
                "+ Document Filtering"
            )

        }

    # BUILD DOCUMENT CONTEXT
    context = build_document_context(
        relevant_chunks
    )

    # GENERATE ANSWER
    answer = generate_answer(
        question=question,
        context=context,
        mode=mode,
        conversation_history=conversation_history
    )

    # IDENTIFY SOURCE DOCUMENTS
    source_documents = identify_source_documents(
        relevant_chunks
    )

    # IDENTIFY SOURCE PAGES
    source_pages = identify_source_pages(
        relevant_chunks
    )

    # VERIFY CITATIONS
    citation_verification = evaluate_citations(
        answer=answer,
        relevant_chunks=relevant_chunks,
        mode=mode
    )

    # FINAL RESPONSE
    return {

        "question": question,

        "mode": mode,

        "answer": answer,

        "source_documents": source_documents,

        "source_chunks": relevant_chunks,

        "source_pages": source_pages,

        "citation_verification": citation_verification,

        "retrieval_method": (
            "Gemini Embeddings + Hybrid Search "
            "+ Reciprocal Rank Fusion "
            "+ Cross-Encoder Reranking "
            "+ Document-Aware Retrieval "
            "+ Page-Aware Retrieval "
            "+ Citation Verification"
        )

    }