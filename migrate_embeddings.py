import os
import json
import faiss
import numpy as np

from backend.embeddings import generate_embeddings

# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = "data/vector_store"

CHUNKS_FILE = os.path.join(DATA_DIR, "text_chunks.json")
INDEX_FILE = os.path.join(DATA_DIR, "faiss_index.bin")

TEMP_INDEX = os.path.join(DATA_DIR, "faiss_index_gemini.tmp")
TEMP_CHUNKS = os.path.join(DATA_DIR, "text_chunks_gemini.tmp")

DIMENSION = 384

# ==========================================
# LOAD ORIGINAL DOCUMENT RECORDS
# ==========================================

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    records = json.load(file)

print("Original records:", len(records))

if not records:
    raise ValueError("No document records found.")

# ==========================================
# EXTRACT TEXT
# ==========================================

texts = [
    record["text"] if isinstance(record, dict) else record
    for record in records
]

# ==========================================
# GENERATE GEMINI EMBEDDINGS
# ==========================================

print("Generating Gemini embeddings...")

embeddings = generate_embeddings(
    texts,
    task_type="RETRIEVAL_DOCUMENT"
)

embeddings = np.asarray(embeddings, dtype=np.float32)

if embeddings.shape != (len(records), DIMENSION):
    raise ValueError(
        f"Unexpected embedding shape: {embeddings.shape}"
    )

if not np.isfinite(embeddings).all():
    raise ValueError("Invalid embedding values detected.")

print("Embedding shape:", embeddings.shape)

# ==========================================
# BUILD NEW FAISS INDEX
# ==========================================

new_index = faiss.IndexFlatL2(DIMENSION)

new_index.add(embeddings)

if new_index.ntotal != len(records):
    raise ValueError("FAISS record count mismatch.")

# ==========================================
# SAVE TEMPORARY DATABASE
# ==========================================

faiss.write_index(new_index, TEMP_INDEX)

with open(TEMP_CHUNKS, "w", encoding="utf-8") as file:
    json.dump(records, file, ensure_ascii=False, indent=4)

# ==========================================
# VALIDATE TEMPORARY DATABASE
# ==========================================

check_index = faiss.read_index(TEMP_INDEX)

with open(TEMP_CHUNKS, "r", encoding="utf-8") as file:
    check_records = json.load(file)

if check_index.ntotal != len(check_records):
    raise ValueError("Temporary database validation failed.")

if check_index.d != DIMENSION:
    raise ValueError("Temporary embedding dimension mismatch.")

# ==========================================
# REPLACE ORIGINAL DATABASE
# ==========================================

os.replace(TEMP_INDEX, INDEX_FILE)
os.replace(TEMP_CHUNKS, CHUNKS_FILE)

print("\nMigration completed successfully!")

print("Total migrated records:", new_index.ntotal)
print("Embedding dimension:", new_index.d)
print("Original document metadata preserved.")