from sentence_transformers import SentenceTransformer
import torch
import threading

# Reduce CPU thread usage
torch.set_num_threads(1)

# Model configuration
MODEL_NAME = "all-MiniLM-L6-v2"

# Lazy model loading
model = None
model_lock = threading.Lock()


def get_embedding_model():
    """
    Load the embedding model only when required.
    """
    global model

    if model is None:
        with model_lock:
            if model is None:
                model = SentenceTransformer(
                    MODEL_NAME,
                    device="cpu"
                )

    return model


def generate_embeddings(text_chunks):
    """
    Convert text chunks into numerical vectors
    using memory-efficient batch processing.
    """

    if not text_chunks:
        return []

    embedding_model = get_embedding_model()

    embeddings = embedding_model.encode(
        text_chunks,
        convert_to_numpy=True,
        batch_size=8,
        show_progress_bar=False
    )

    return embeddings