import os
import json
import shutil
from pathlib import Path
from datetime import datetime

import faiss
import numpy as np


# =========================================
# DATABASE PATHS
# =========================================

ROOT = Path.cwd()

CURRENT_DIR = ROOT / "data" / "vector_store"
BACKUP_DIR = ROOT / "backup_rag_20261210" / "vector_store"

CURRENT_INDEX = CURRENT_DIR / "faiss_index.bin"
CURRENT_JSON = CURRENT_DIR / "text_chunks.json"

BACKUP_INDEX = BACKUP_DIR / "faiss_index.bin"
BACKUP_JSON = BACKUP_DIR / "text_chunks.json"


# =========================================
# RECORD IDENTIFICATION
# =========================================

def record_key(record):
    user_id = record.get("user_id")

    if user_id is not None:
        user_id = int(user_id)

    return (
        record.get("document_name", "Unknown"),
        user_id,
        record["text"]
    )


# =========================================
# VERIFY FILES
# =========================================

for path in [
    CURRENT_INDEX,
    CURRENT_JSON,
    BACKUP_INDEX,
    BACKUP_JSON
]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required database file missing: {path}"
        )


print("\nReading current database...")

current_records = json.loads(
    CURRENT_JSON.read_text(encoding="utf-8")
)

backup_records = json.loads(
    BACKUP_JSON.read_text(encoding="utf-8")
)

current_index = faiss.read_index(str(CURRENT_INDEX))
backup_index = faiss.read_index(str(BACKUP_INDEX))


# =========================================
# SAFETY VALIDATION
# =========================================

if current_index.d != 384 or backup_index.d != 384:
    raise ValueError("Unexpected embedding dimension.")

if current_index.ntotal != len(current_records):
    raise ValueError("Current database is inconsistent.")

if backup_index.ntotal != len(backup_records):
    raise ValueError("Backup database is inconsistent.")

if len(current_records) != 44:
    raise ValueError("Current database count changed. Recovery stopped.")

if len(backup_records) != 209:
    raise ValueError("Backup database count changed. Recovery stopped.")


# =========================================
# IDENTIFY MISSING RECORDS
# =========================================

current_keys = {
    record_key(record)
    for record in current_records
}

missing_records = []
missing_vectors = []

for position, record in enumerate(backup_records):

    key = record_key(record)

    if key not in current_keys:

        owner_id = record.get("user_id")

        if owner_id is None or int(owner_id) != 3:
            raise ValueError(
                "Unexpected document ownership. Recovery stopped."
            )

        missing_records.append(record)

        missing_vectors.append(
            backup_index.reconstruct(position)
        )

        current_keys.add(key)


print("Current records:", len(current_records))
print("Backup records:", len(backup_records))
print("Missing records:", len(missing_records))


if len(missing_records) != 169:
    raise ValueError(
        "Expected exactly 169 missing records. Recovery stopped."
    )


# =========================================
# CREATE A SAFETY BACKUP
# =========================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

recovery_backup = ROOT / f"backup_before_recovery_{timestamp}"

recovery_backup.mkdir(parents=True, exist_ok=True)

shutil.copy2(
    CURRENT_INDEX,
    recovery_backup / "faiss_index.bin"
)

shutil.copy2(
    CURRENT_JSON,
    recovery_backup / "text_chunks.json"
)

print("Safety backup created:", recovery_backup)


# =========================================
# MERGE FAISS VECTORS
# =========================================

if missing_vectors:

    vectors = np.asarray(
        missing_vectors,
        dtype=np.float32
    )

    current_index.add(vectors)

merged_records = current_records + missing_records


# =========================================
# WRITE TEMPORARY FILES
# =========================================

temp_index = CURRENT_DIR / "faiss_index_recovery.tmp"
temp_json = CURRENT_DIR / "text_chunks_recovery.tmp"

faiss.write_index(
    current_index,
    str(temp_index)
)

temp_json.write_text(
    json.dumps(
        merged_records,
        ensure_ascii=False,
        indent=4
    ),
    encoding="utf-8"
)


# =========================================
# VERIFY RECOVERED FILES
# =========================================

verified_index = faiss.read_index(str(temp_index))

verified_records = json.loads(
    temp_json.read_text(encoding="utf-8")
)

if verified_index.ntotal != 213:
    raise ValueError("Recovered FAISS count is incorrect.")

if len(verified_records) != 213:
    raise ValueError("Recovered metadata count is incorrect.")

if verified_index.ntotal != len(verified_records):
    raise ValueError("Recovered database is inconsistent.")


# =========================================
# REPLACE CURRENT DATABASE
# =========================================

os.replace(temp_index, CURRENT_INDEX)
os.replace(temp_json, CURRENT_JSON)


print("\n===================================")
print("DATABASE RECOVERY SUCCESSFUL")
print("===================================")

print("Original current records:", len(current_records))
print("Recovered records:", len(missing_records))
print("Final total records:", len(verified_records))
print("FAISS vectors:", current_index.ntotal)
print("Safety backup:", recovery_backup)

print("\nYour database is now synchronized.")