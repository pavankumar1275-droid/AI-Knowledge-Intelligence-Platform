import faiss
import numpy as np
import json
import os
import tempfile


class VectorStore:

    def __init__(self, dimension):

        self.dimension = dimension

        # =====================================
        # STORAGE CONFIGURATION
        # =====================================

        if os.getenv("VECTOR_STORE_PATH"):
            self.storage_path = os.getenv("VECTOR_STORE_PATH")

        elif os.getenv("VERCEL") == "1":
            self.storage_path = "/tmp/ai_knowledge_platform/vector_store"

        else:
            project_dir = os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))
            )

            self.storage_path = os.path.join(
                project_dir,
                "data",
                "vector_store"
            )

        os.makedirs(self.storage_path, exist_ok=True)

        self.index_path = os.path.join(
            self.storage_path,
            "faiss_index.bin"
        )

        self.chunks_path = os.path.join(
            self.storage_path,
            "text_chunks.json"
        )

        self.index = faiss.IndexFlatL2(dimension)

        self.text_chunks = []
        self.document_names = []
        self.document_user_ids = []
        self.page_numbers = []

        self.load()

    # =====================================
    # ADD EMBEDDINGS
    # =====================================

    def add_embeddings(
        self,
        embeddings,
        text_chunks,
        document_name="Unknown",
        user_id=None,
        page_numbers=None
    ):

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        if len(embeddings) != len(text_chunks):
            raise ValueError("Embeddings and chunks count mismatch.")

        if user_id is None:
            raise ValueError("A valid user_id is required.")

        if not text_chunks:
            raise ValueError("No text chunks provided.")

        if page_numbers is None:
            page_numbers = [None] * len(text_chunks)

        if len(page_numbers) != len(text_chunks):
            raise ValueError("Page numbers and chunks count mismatch.")

        page_numbers = [
            int(page) if page is not None else None
            for page in page_numbers
        ]

        self.index.add(embeddings)

        self.text_chunks.extend(text_chunks)

        self.document_names.extend(
            [document_name] * len(text_chunks)
        )

        self.document_user_ids.extend(
            [int(user_id)] * len(text_chunks)
        )

        self.page_numbers.extend(page_numbers)

        self.save()

    # =====================================
    # BASIC SEARCH
    # =====================================

    def search(
        self,
        query_embedding,
        top_k=3,
        user_id=None
    ):

        results = self.search_with_metadata(
            query_embedding=query_embedding,
            top_k=top_k,
            user_id=user_id
        )

        return [
            item["text"]
            for item in results
        ]

    # =====================================
    # SEARCH WITH METADATA
    # =====================================

    def search_with_metadata(
        self,
        query_embedding,
        top_k=3,
        user_id=None
    ):

        if user_id is None:
            raise ValueError("Authentication required for search.")

        if top_k <= 0 or self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if (
            query_embedding.ndim != 2
            or query_embedding.shape[1] != self.dimension
        ):
            raise ValueError("Query embedding dimension mismatch.")

        distances, indices = self.index.search(
            query_embedding,
            self.index.ntotal
        )

        results = []
        requested_user_id = int(user_id)

        for position, vector_index in enumerate(indices[0]):

            if vector_index == -1:
                continue

            owner_id = self.document_user_ids[vector_index]

            if owner_id is None:
                continue

            if int(owner_id) != requested_user_id:
                continue

            results.append({
                "text": self.text_chunks[vector_index],
                "document_name": self.document_names[vector_index],
                "user_id": int(owner_id),
                "page_number": self.page_numbers[vector_index],
                "distance": float(distances[0][position])
            })

            if len(results) >= top_k:
                break

        return results

    # =====================================
    # LIST USER DOCUMENTS
    # =====================================

    def list_documents(self, user_id=None):

        if user_id is None:
            raise ValueError("Authentication required.")

        documents = {}

        for name, owner_id in zip(
            self.document_names,
            self.document_user_ids
        ):

            if owner_id is None:
                continue

            if int(owner_id) != int(user_id):
                continue

            documents[name] = documents.get(name, 0) + 1

        return [
            {
                "document_name": name,
                "total_chunks": count
            }
            for name, count in documents.items()
        ]

    # =====================================
    # DELETE USER DOCUMENT
    # =====================================

    def delete_document(
        self,
        document_name,
        user_id=None
    ):

        if user_id is None:
            return {
                "success": False,
                "message": "Authentication is required."
            }

        remaining_vectors = []
        remaining_chunks = []
        remaining_names = []
        remaining_user_ids = []
        remaining_page_numbers = []

        deleted_count = 0

        for index in range(self.index.ntotal):

            name = self.document_names[index]
            owner_id = self.document_user_ids[index]

            if (
                name == document_name
                and owner_id is not None
                and int(owner_id) == int(user_id)
            ):
                deleted_count += 1
                continue

            remaining_vectors.append(
                self.index.reconstruct(index)
            )

            remaining_chunks.append(
                self.text_chunks[index]
            )

            remaining_names.append(name)
            remaining_user_ids.append(owner_id)

            remaining_page_numbers.append(
                self.page_numbers[index]
            )

        if deleted_count == 0:
            return {
                "success": False,
                "message": "Document not found."
            }

        new_index = faiss.IndexFlatL2(self.dimension)

        if remaining_vectors:
            vectors = np.asarray(
                remaining_vectors,
                dtype=np.float32
            )

            new_index.add(vectors)

        self.index = new_index
        self.text_chunks = remaining_chunks
        self.document_names = remaining_names
        self.document_user_ids = remaining_user_ids
        self.page_numbers = remaining_page_numbers

        self.save()

        return {
            "success": True,
            "message": f"{document_name} deleted successfully."
        }

    # =====================================
    # SAVE DATABASE
    # =====================================

    def save(self):

        if not (
            len(self.text_chunks)
            == len(self.document_names)
            == len(self.document_user_ids)
            == len(self.page_numbers)
            == self.index.ntotal
        ):
            raise ValueError(
                "Vector database metadata is inconsistent."
            )

        os.makedirs(self.storage_path, exist_ok=True)

        records = []

        for text, name, user_id, page_number in zip(
            self.text_chunks,
            self.document_names,
            self.document_user_ids,
            self.page_numbers
        ):

            records.append({
                "text": text,
                "document_name": name,
                "user_id": user_id,
                "page_number": page_number
            })

        # Write temporary files before replacing saved files.
        temp_index = tempfile.NamedTemporaryFile(
            dir=self.storage_path,
            suffix=".bin",
            delete=False
        )

        temp_chunks = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.storage_path,
            suffix=".json",
            delete=False
        )

        try:
            temp_index.close()

            faiss.write_index(
                self.index,
                temp_index.name
            )

            with temp_chunks:
                json.dump(
                    records,
                    temp_chunks,
                    ensure_ascii=False,
                    indent=4
                )

            os.replace(temp_index.name, self.index_path)
            os.replace(temp_chunks.name, self.chunks_path)

        finally:
            for path in (temp_index.name, temp_chunks.name):
                if os.path.exists(path):
                    os.remove(path)

        print("Vector database saved successfully.")

    # =====================================
    # LOAD DATABASE
    # =====================================

    def load(self):

        if not (
            os.path.exists(self.index_path)
            and os.path.exists(self.chunks_path)
        ):
            print("No previous database found. Starting fresh.")
            return

        loaded_index = faiss.read_index(self.index_path)

        if loaded_index.d != self.dimension:
            raise ValueError("Saved FAISS dimension mismatch.")

        with open(
            self.chunks_path,
            "r",
            encoding="utf-8"
        ) as file:

            records = json.load(file)

        chunks = []
        names = []
        user_ids = []
        pages = []

        for record in records:

            if isinstance(record, str):

                chunks.append(record)
                names.append("Previously uploaded PDF")
                user_ids.append(None)
                pages.append(None)

            elif isinstance(record, dict):

                chunks.append(record.get("text", ""))

                names.append(
                    record.get(
                        "document_name",
                        "Previously uploaded PDF"
                    )
                )

                owner_id = record.get("user_id")

                user_ids.append(
                    int(owner_id)
                    if owner_id is not None
                    else None
                )

                page = record.get("page_number")

                pages.append(
                    int(page)
                    if page is not None
                    else None
                )

            else:
                raise ValueError(
                    "Unsupported database record format."
                )

        if (
            loaded_index.ntotal != len(chunks)
            or len(chunks) != len(names)
            or len(chunks) != len(user_ids)
            or len(chunks) != len(pages)
        ):
            raise ValueError(
                "FAISS index and document metadata are inconsistent."
            )

        self.index = loaded_index
        self.text_chunks = chunks
        self.document_names = names
        self.document_user_ids = user_ids
        self.page_numbers = pages

        print(
            f"Vector database loaded successfully: "
            f"{self.index.ntotal} records."
        )