from sentence_transformers import CrossEncoder


# ==========================================
# CROSS-ENCODER RERANKER
# ==========================================

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker = None


# ==========================================
# LOAD MODEL
# ==========================================

def get_reranker():

    global _reranker

    if _reranker is None:

        print("Loading Cross-Encoder reranking model...")

        _reranker = CrossEncoder(
            MODEL_NAME,
            max_length=512
        )

        print("Cross-Encoder model loaded successfully.")

    return _reranker


# ==========================================
# RERANK DOCUMENT CHUNKS
# ==========================================

def rerank_chunks(
    question,
    chunks,
    top_k=5
):

    if not chunks:
        return []

    try:

        model = get_reranker()

        # Create question-document pairs.
        pairs = [
            [question, chunk["text"]]
            for chunk in chunks
        ]

        # Calculate relevance scores.
        scores = model.predict(pairs)

        # Attach scores to chunks.
        ranked_chunks = []

        for chunk, score in zip(chunks, scores):

            result = chunk.copy()

            result["rerank_score"] = float(score)

            ranked_chunks.append(result)

        # Sort by highest relevance.
        ranked_chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return ranked_chunks[:top_k]

    except Exception as error:

        print(
            f"Reranking failed. Using original results: {error}"
        )

        return chunks[:top_k]