import json
import re
import os
import shutil
from pathlib import Path
from datetime import datetime

import faiss
from pypdf import PdfReader


# =========================================
# FILE PATHS
# =========================================

PDF_PATH = Path(
    r"C:\Users\thepa\Downloads\PK CSP FINAL DOCUMENT...C0.pdf"
)

JSON_PATH = Path("data/vector_store/text_chunks.json")

FAISS_PATH = Path("data/vector_store/faiss_index.bin")


# =========================================
# TEXT NORMALIZATION
# =========================================

def normalize(text):
    return re.sub(
        r"\s+",
        " ",
        text
    ).strip().lower()


# =========================================
# VALIDATE FILES
# =========================================

if not PDF_PATH.exists():
    raise FileNotFoundError("Original PDF not found.")

if not JSON_PATH.exists():
    raise FileNotFoundError("Vector metadata JSON not found.")

if not FAISS_PATH.exists():
    raise FileNotFoundError("FAISS index not found.")


# =========================================
# LOAD ORIGINAL DATABASE
# =========================================

with open(JSON_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)

original_count = len(records)

original_index = faiss.read_index(str(FAISS_PATH))
original_vectors = original_index.ntotal

print("Original JSON records:", original_count)
print("Original FAISS vectors:", original_vectors)

if original_count != original_vectors:
    raise ValueError("Database counts do not match. Recovery stopped.")


# =========================================
# IDENTIFY TARGET DOCUMENT
# =========================================

target_indices = [
    i for i, record in enumerate(records)
    if isinstance(record, dict)
    and "PK CSP FINAL DOCUMENT" in record.get(
        "document_name", ""
    )
]

if len(target_indices) != 152:
    raise ValueError(
        f"Expected 152 target chunks, found {len(target_indices)}. "
        "Recovery stopped."
    )


# =========================================
# READ PDF PAGE BY PAGE
# =========================================

pdf = PdfReader(str(PDF_PATH))

pages = [
    normalize(page.extract_text() or "")
    for page in pdf.pages
]

full_text = ""
page_ranges = []

for page_number, page_text in enumerate(pages, start=1):

    start = len(full_text)

    full_text += page_text + " "

    end = len(full_text)

    page_ranges.append(
        (start, end, page_number)
    )


# =========================================
# MATCH ALL 152 CHUNKS
# =========================================

search_from = 0
recovered_pages = {}

for record_index in target_indices:

    chunk = normalize(records[record_index]["text"])

    position = full_text.find(
        chunk,
        search_from
    )

    if position == -1:
        raise ValueError(
            f"Chunk at record {record_index} could not be matched. "
            "Recovery stopped."
        )

    page_number = next(
        page
        for start, end, page in page_ranges
        if start <= position < end
    )

    recovered_pages[record_index] = page_number

    # Preserve overlapping chunks.
    search_from = position + 1


if len(recovered_pages) != 152:
    raise ValueError("Not all 152 chunks were matched.")


# =========================================
# CREATE BACKUP
# =========================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup_dir = Path("backup_page_recovery") / timestamp

backup_dir.mkdir(
    parents=True,
    exist_ok=True
)

shutil.copy2(JSON_PATH, backup_dir / "text_chunks.json")

shutil.copy2(FAISS_PATH, backup_dir / "faiss_index.bin")

print("\nBackup created:", backup_dir)


# =========================================
# UPDATE PAGE NUMBERS
# =========================================

updated_records = json.loads(json.dumps(records))

for record_index, page_number in recovered_pages.items():

    updated_records[record_index]["page_number"] = page_number


# =========================================
# SAVE JSON SAFELY
# =========================================

temporary_path = JSON_PATH.with_suffix(".tmp")

with open(
    temporary_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        updated_records,
        file,
        ensure_ascii=False,
        indent=4
    )

os.replace(temporary_path, JSON_PATH)


# =========================================
# VERIFY DATABASE
# =========================================

with open(JSON_PATH, "r", encoding="utf-8") as file:
    verified_records = json.load(file)

verified_index = faiss.read_index(str(FAISS_PATH))

verified_target_pages = [
    record.get("page_number")
    for record in verified_records
    if isinstance(record, dict)
    and "PK CSP FINAL DOCUMENT" in record.get(
        "document_name", ""
    )
]

if len(verified_records) != original_count:
    raise ValueError("JSON record count changed!")

if verified_index.ntotal != original_vectors:
    raise ValueError("FAISS vector count changed!")

if len(verified_target_pages) != 152:
    raise ValueError("Target document count changed!")

if any(page is None for page in verified_target_pages):
    raise ValueError("Some page numbers are still missing!")

print("\n================================")
print("PAGE NUMBER RECOVERY SUCCESSFUL")
print("================================")

print("Total JSON records:", len(verified_records))
print("Total FAISS vectors:", verified_index.ntotal)
print("Recovered page numbers:", len(verified_target_pages))
print("Missing target page numbers:", 0)
print("Unique PDF pages:", sorted(set(verified_target_pages)))
print("Backup location:", backup_dir)

print("\nFAISS embeddings were not modified.")