import os
import time
import random
import numpy as np

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv()


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "gemini-embedding-001"

EMBEDDING_DIMENSION = 384

BATCH_SIZE = 16

MAX_RETRIES = 5

_client = None


# ==========================================
# GEMINI CLIENT
# ==========================================

def get_embedding_client():
    global _client

    if _client is None:

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. "
                "Please check your .env file."
            )

        _client = genai.Client(
            api_key=api_key
        )

    return _client


# ==========================================
# EMBEDDING GENERATION WITH RETRY
# ==========================================

def generate_embeddings(
    text_chunks,
    task_type="RETRIEVAL_DOCUMENT"
):

    if not text_chunks:
        return np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32
        )

    client = get_embedding_client()

    all_embeddings = []

    total_batches = (
        len(text_chunks) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    print(
        f"\nGenerating Gemini embeddings..."
    )

    print(
        f"Total texts: {len(text_chunks)}"
    )

    print(
        f"Total batches: {total_batches}"
    )

    # ======================================
    # PROCESS BATCHES
    # ======================================

    for batch_number, start in enumerate(
        range(0, len(text_chunks), BATCH_SIZE),
        start=1
    ):

        batch = text_chunks[
            start:start + BATCH_SIZE
        ]

        print(
            f"\nProcessing batch "
            f"{batch_number}/{total_batches}..."
        )

        response = None

        # ==================================
        # RETRY LOGIC
        # ==================================

        for attempt in range(MAX_RETRIES):

            try:

                response = client.models.embed_content(

                    model=MODEL_NAME,

                    contents=batch,

                    config=types.EmbedContentConfig(

                        task_type=task_type,

                        output_dimensionality=(
                            EMBEDDING_DIMENSION
                        )

                    )

                )

                break

            except APIError as error:

                error_code = getattr(
                    error,
                    "code",
                    None
                )

                is_rate_limit = (
                    error_code == 429
                    or "429" in str(error)
                    or "RESOURCE_EXHAUSTED" in str(error)
                )

                if not is_rate_limit:
                    raise

                if attempt == MAX_RETRIES - 1:

                    raise RuntimeError(
                        "Gemini embedding rate limit "
                        "persisted after maximum retries. "
                        "Please wait before trying again."
                    ) from error

                wait_time = (
                    20 * (2 ** attempt)
                    + random.uniform(1, 5)
                )

                print(
                    f"Gemini rate limit reached. "
                    f"Retry {attempt + 1}/{MAX_RETRIES - 1}. "
                    f"Waiting {wait_time:.1f} seconds..."
                )

                time.sleep(wait_time)

        if response is None or not response.embeddings:

            raise RuntimeError(
                f"No embeddings returned for batch "
                f"{batch_number}."
            )

        if len(response.embeddings) != len(batch):

            raise ValueError(
                f"Embedding count mismatch in batch "
                f"{batch_number}."
            )

        # ==================================
        # COLLECT EMBEDDINGS
        # ==================================

        for embedding in response.embeddings:

            all_embeddings.append(
                embedding.values
            )

        print(
            f"Batch {batch_number}/{total_batches} "
            f"completed successfully."
        )

    # ======================================
    # CONVERT TO NUMPY
    # ======================================

    embeddings = np.asarray(
        all_embeddings,
        dtype=np.float32
    )

    # ======================================
    # VALIDATION
    # ======================================

    expected_shape = (
        len(text_chunks),
        EMBEDDING_DIMENSION
    )

    if embeddings.shape != expected_shape:

        raise ValueError(
            f"Unexpected embedding shape: "
            f"{embeddings.shape}. "
            f"Expected: {expected_shape}"
        )

    if not np.isfinite(embeddings).all():

        raise ValueError(
            "Invalid embedding values detected."
        )

    print(
        "\nGemini embedding generation completed!"
    )

    print(
        "Embedding shape:",
        embeddings.shape
    )

    print(
        "Embedding dimension:",
        EMBEDDING_DIMENSION
    )

    return embeddings