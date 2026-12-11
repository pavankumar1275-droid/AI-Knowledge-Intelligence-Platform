import os
import threading

# Reranking configuration
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Disable reranking by default on low-memory hosting.
ENABLE_RERANKER = (
    os.getenv("ENABLE_RERANKER", "false").lower() == "true"
)

_reranker = None
_reranker_lock = threading.Lock()


def get_reranker():
    """
    Load the CrossEncoder only when reranking is enabled.
    """
    global _reranker

    if not ENABLE_RERANKER:
        return None

    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                print("Loading Cross-Encoder reranking model...")

                from sentence_transformers import CrossEncoder

                _reranker = CrossEncoder(
                    MODEL_NAME,
                    max_length=256,
                    device="cpu"
                )

                print("Cross-Encoder model loaded successfully.")

    return _reranker


def rerank_chunks(question, chunks, top_k=5):

    if not chunks:
        return []

    # Use original retrieval results when reranking is disabled.
    if not ENABLE_RERANKER:
        return chunks[:top_k]

    try:
        model = get_reranker()

        if model is None:
            return chunks[:top_k]

        pairs = [
            [question, chunk["text"]]
            for chunk in chunks[:20]
        ]

        scores = model.predict(
            pairs,
            batch_size=4,
            show_progress_bar=False
        )

        ranked_chunks = []

        for chunk, score in zip(chunks[:20], scores):
            result = chunk.copy()
            result["rerank_score"] = float(score)
            ranked_chunks.append(result)

        ranked_chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return ranked_chunks[:top_k]

    except Exception as error:
        print(f"Reranking failed: {error}")
        return chunks[:top_k]