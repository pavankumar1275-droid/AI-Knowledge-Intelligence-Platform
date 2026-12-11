import json
import re
from pypdf import PdfReader

PDF_PATH = r"C:\Users\thepa\Downloads\PK CSP FINAL DOCUMENT...C0.pdf"
JSON_PATH = "data/vector_store/text_chunks.json"


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().lower()


pdf = PdfReader(PDF_PATH)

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
    page_ranges.append((start, end, page_number))

with open(JSON_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)

target_records = [
    record for record in records
    if isinstance(record, dict)
    and "PK CSP FINAL DOCUMENT" in record.get("document_name", "")
]

search_from = 0
results = []

for record in target_records:

    chunk = normalize(record.get("text", ""))

    position = full_text.find(chunk, search_from)

    if position == -1:
        position = full_text.find(chunk)

    if position == -1:
        print("UNMATCHED CHUNK:", chunk[:80])
        continue

    page_number = next(
        page for start, end, page in page_ranges
        if start <= position < end
    )

    results.append(page_number)
    search_from = position + 1

print("\nPAGE NUMBER PREVIEW")
print("Total matched:", len(results))
print("First 20 page numbers:", results[:20])
print("Last 20 page numbers:", results[-20:])
print("Unique pages:", sorted(set(results)))

print("\nDATABASE NOT MODIFIED.")