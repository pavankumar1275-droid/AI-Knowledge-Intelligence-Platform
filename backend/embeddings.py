import threading

MODEL_NAME = "all-MiniLM-L6-v2"

model = None
model_lock = threading.Lock()


def get_embedding_model():
    global model

    if model is None:
        with model_lock:
            if model is None:
                import torch
                from sentence_transformers import SentenceTransformer

                torch.set_num_threads(1)

                print("Loading embedding model...")

                model = SentenceTransformer(
                    MODEL_NAME,
                    device="cpu"
                )

                print("Embedding model loaded.")

    return model


def generate_embeddings(text_chunks):

    if not text_chunks:
        return []

    embedding_model = get_embedding_model()

    return embedding_model.encode(
        text_chunks,
        convert_to_numpy=True,
        batch_size=4,
        show_progress_bar=False
    )