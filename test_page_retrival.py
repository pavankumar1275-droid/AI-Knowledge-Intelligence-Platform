from backend.rag_engine import retrieve_relevant_chunks


# Use your existing user ID
USER_ID = 3

QUESTION = "What are the main objectives of the mini-project?"


print("\n================================")
print("PAGE-AWARE RAG RETRIEVAL TEST")
print("================================")

results = retrieve_relevant_chunks(
    question=QUESTION,
    user_id=USER_ID,
    top_k=5
)

print("\nTotal retrieved chunks:", len(results))

for index, chunk in enumerate(results, start=1):

    print("\n------------------------------")
    print("RESULT:", index)

    print("Document:", chunk.get("document_name"))

    print("Page number:", chunk.get("page_number"))

    print("Rerank score:", chunk.get("rerank_score"))

    print("Content preview:")
    print(chunk.get("text", "")[:250])

print("\n================================")
print("TEST COMPLETED")
print("================================")