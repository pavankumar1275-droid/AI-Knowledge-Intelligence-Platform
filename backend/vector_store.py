import os
import json
import tempfile

import faiss
import numpy as np

from sqlalchemy import text

from backend.auth.database import engine


class VectorStore:

    def __init__(self, dimension=384):

        self.dimension = dimension
        self.use_postgres = engine.dialect.name == "postgresql"

        project_dir = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )

        if os.getenv("VECTOR_STORE_PATH"):
            self.storage_path = os.getenv("VECTOR_STORE_PATH")

        elif os.getenv("VERCEL") == "1":
            self.storage_path = "/tmp/ai_knowledge_platform/vector_store"

        else:
            self.storage_path = os.path.join(
                project_dir,
                "data",
                "vector_store"
            )
        os.makedirs(self.storage_path, exist_ok=True)

        self.index_path = os.path.join(
            self.storage_path, "faiss_index.bin"
        )

        self.chunks_path = os.path.join(
            self.storage_path, "text_chunks.json"
        )

        if self.use_postgres:
            self._initialize_postgres()
            print("Neon pgvector database initialized.")
        else:
            self.index = faiss.IndexFlatL2(dimension)
            self.text_chunks = []
            self.document_names = []
            self.document_user_ids = []
            self.page_numbers = []
            self.load()

    # ==========================================
    # POSTGRESQL INITIALIZATION
    # ==========================================

    def _initialize_postgres(self):

        with engine.begin() as connection:

            connection.execute(text(
                "CREATE EXTENSION IF NOT EXISTS vector"
            ))

            connection.execute(text(f"""
                CREATE TABLE IF NOT EXISTS akip_document_chunks (
                    id BIGSERIAL PRIMARY KEY,
                    user_id BIGINT NOT NULL,
                    document_name TEXT NOT NULL,
                    page_number INTEGER,
                    content TEXT NOT NULL,
                    embedding vector({self.dimension}) NOT NULL
                )
            """))

            connection.execute(text("""
                CREATE INDEX IF NOT EXISTS
                akip_chunks_user_idx
                ON akip_document_chunks(user_id)
            """))

            connection.execute(text("""
                CREATE INDEX IF NOT EXISTS
                akip_chunks_document_idx
                ON akip_document_chunks(user_id, document_name)
            """))

    # ==========================================
    # ADD EMBEDDINGS
    # ==========================================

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
            raise ValueError("Embeddings must be 2D.")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        if len(embeddings) != len(text_chunks):
            raise ValueError("Embedding and chunk count mismatch.")

        if user_id is None:
            raise ValueError("Authenticated user ID required.")

        if page_numbers is None:
            page_numbers = [None] * len(text_chunks)

        if len(page_numbers) != len(text_chunks):
            raise ValueError("Page number count mismatch.")

        if self.use_postgres:

            records = []

            for embedding, chunk, page in zip(
                embeddings, text_chunks, page_numbers
            ):

                records.append({
                    "user_id": int(user_id),
                    "document_name": document_name,
                    "page_number": page,
                    "content": chunk,
                    "embedding": "[" + ",".join(
                        map(str, embedding.tolist())
                    ) + "]"
                })

            with engine.begin() as connection:

                # Replace only this user's copy of this document.
                connection.execute(
                    text("""
                        DELETE FROM akip_document_chunks
                        WHERE user_id = :user_id
                        AND document_name = :document_name
                    """),
                    {
                        "user_id": int(user_id),
                        "document_name": document_name
                    }
                )

                connection.execute(
                    text(f"""
                        INSERT INTO akip_document_chunks
                        (
                            user_id,
                            document_name,
                            page_number,
                            content,
                            embedding
                        )
                        VALUES
                        (
                            :user_id,
                            :document_name,
                            :page_number,
                            :content,
                            CAST(:embedding AS vector({self.dimension}))
                        )
                    """),
                    records
                )

            print(
                f"Saved {len(records)} chunks to Neon."
            )

        else:

            self.index.add(embeddings)

            self.text_chunks.extend(text_chunks)
            self.document_names.extend(
                [document_name] * len(text_chunks)
            )
            self.document_user_ids.extend(
                [int(user_id)] * len(text_chunks)
            )
            self.page_numbers.extend([
                int(p) if p is not None else None
                for p in page_numbers
            ])

            self.save()

    # ==========================================
    # SEARCH
    # ==========================================

    def search(
        self,
        query_embedding,
        top_k=3,
        user_id=None
    ):

        return [
            item["text"]
            for item in self.search_with_metadata(
                query_embedding,
                top_k,
                user_id
            )
        ]

    # ==========================================
    # SEARCH WITH METADATA
    # ==========================================

    def search_with_metadata(
        self,
        query_embedding,
        top_k=3,
        user_id=None
    ):

        if user_id is None:
            raise ValueError("Authentication required.")

        if top_k <= 0:
            return []

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.ndim == 2:
            if query_embedding.shape[0] != 1:
                raise ValueError("Provide one query embedding.")
            query_embedding = query_embedding[0]

        if query_embedding.shape != (self.dimension,):
            raise ValueError("Query embedding dimension mismatch.")

        if self.use_postgres:

            embedding_string = "[" + ",".join(
                map(str, query_embedding.tolist())
            ) + "]"

            with engine.connect() as connection:

                rows = connection.execute(
                    text(f"""
                        SELECT
                            content,
                            document_name,
                            user_id,
                            page_number,
                            embedding <-> CAST(
                                :embedding AS vector({self.dimension})
                            ) AS distance
                        FROM akip_document_chunks
                        WHERE user_id = :user_id
                        ORDER BY distance
                        LIMIT :top_k
                    """),
                    {
                        "embedding": embedding_string,
                        "user_id": int(user_id),
                        "top_k": int(top_k)
                    }
                ).mappings().all()

            return [
                {
                    "text": row["content"],
                    "document_name": row["document_name"],
                    "user_id": int(row["user_id"]),
                    "page_number": row["page_number"],
                    "distance": float(row["distance"])
                }
                for row in rows
            ]

        if self.index.ntotal == 0:
            return []

        distances, indices = self.index.search(
            query_embedding.reshape(1, -1),
            self.index.ntotal
        )

        results = []

        for position, index in enumerate(indices[0]):

            if index == -1:
                continue

            owner = self.document_user_ids[index]

            if owner is None or int(owner) != int(user_id):
                continue

            results.append({
                "text": self.text_chunks[index],
                "document_name": self.document_names[index],
                "user_id": int(owner),
                "page_number": self.page_numbers[index],
                "distance": float(distances[0][position])
            })

            if len(results) >= top_k:
                break

        return results

    # ==========================================
    # LIST DOCUMENTS
    # ==========================================
    def get_chunks(self, user_id=None, document_name=None):

        if user_id is None:
            raise ValueError("Authentication required.")

        if self.use_postgres:

            query = """
                SELECT
                    content,
                    document_name,
                    user_id,
                    page_number
                FROM akip_document_chunks
                WHERE user_id = :user_id
            """

            params = {
                "user_id": int(user_id)
            }

            if document_name is not None:
                query += " AND document_name = :document_name"
                params["document_name"] = document_name

            with engine.connect() as connection:

                rows = connection.execute(
                    text(query),
                    params
                ).mappings().all()

            return [
                {
                    "text": row["content"],
                    "document_name": row["document_name"],
                    "user_id": int(row["user_id"]),
                    "page_number": row["page_number"]
                }
                for row in rows
            ]

        results = []

        for index, chunk in enumerate(self.text_chunks):

            owner = self.document_user_ids[index]

            if owner is None or int(owner) != int(user_id):
                continue

            current_document = self.document_names[index]

            if (
                document_name is not None
                and current_document != document_name
            ):
                continue

            results.append({
                "text": chunk,
                "document_name": current_document,
                "user_id": int(owner),
                "page_number": self.page_numbers[index]
            })

        return results

    def list_documents(self, user_id=None):

        if user_id is None:
            raise ValueError("Authentication required.")

        if self.use_postgres:

            with engine.connect() as connection:

                rows = connection.execute(
                    text("""
                        SELECT document_name, COUNT(*) AS total_chunks
                        FROM akip_document_chunks
                        WHERE user_id = :user_id
                        GROUP BY document_name
                    """),
                    {"user_id": int(user_id)}
                ).mappings().all()

            return [
                {
                    "document_name": row["document_name"],
                    "total_chunks": int(row["total_chunks"])
                }
                for row in rows
            ]

        documents = {}

        for name, owner in zip(
            self.document_names,
            self.document_user_ids
        ):
            if owner is not None and int(owner) == int(user_id):
                documents[name] = documents.get(name, 0) + 1

        return [
            {
                "document_name": name,
                "total_chunks": count
            }
            for name, count in documents.items()
        ]

    # ==========================================
    # DELETE DOCUMENT
    # ==========================================

    def delete_document(self, document_name, user_id=None):

        if user_id is None:
            return {
                "success": False,
                "message": "Authentication required."
            }

        if self.use_postgres:

            with engine.begin() as connection:

                result = connection.execute(
                    text("""
                        DELETE FROM akip_document_chunks
                        WHERE document_name = :document_name
                        AND user_id = :user_id
                    """),
                    {
                        "document_name": document_name,
                        "user_id": int(user_id)
                    }
                )

            if result.rowcount == 0:
                return {
                    "success": False,
                    "message": "Document not found."
                }

            return {
                "success": True,
                "message": f"{document_name} deleted successfully."
            }

        remaining = []
        deleted = 0

        for i in range(self.index.ntotal):

            if (
                self.document_names[i] == document_name
                and self.document_user_ids[i] is not None
                and int(self.document_user_ids[i]) == int(user_id)
            ):
                deleted += 1
                continue

            remaining.append(i)

        if deleted == 0:
            return {
                "success": False,
                "message": "Document not found."
            }

        new_index = faiss.IndexFlatL2(self.dimension)

        if remaining:
            vectors = np.asarray(
                [self.index.reconstruct(i) for i in remaining],
                dtype=np.float32
            )
            new_index.add(vectors)

        self.index = new_index

        self.text_chunks = [self.text_chunks[i] for i in remaining]
        self.document_names = [self.document_names[i] for i in remaining]
        self.document_user_ids = [self.document_user_ids[i] for i in remaining]
        self.page_numbers = [self.page_numbers[i] for i in remaining]

        self.save()

        return {
            "success": True,
            "message": f"{document_name} deleted successfully."
        }

    # ==========================================
    # MIGRATE EXISTING FAISS DATA TO NEON
    # ==========================================

    def migrate_faiss_to_postgres(self):

        if not self.use_postgres:
            raise RuntimeError("Migration requires PostgreSQL.")

        if not (
            os.path.exists(self.index_path)
            and os.path.exists(self.chunks_path)
        ):
            raise FileNotFoundError("Existing FAISS files not found.")

        old_index = faiss.read_index(self.index_path)

        with open(self.chunks_path, "r", encoding="utf-8") as file:
            records = json.load(file)

        if old_index.ntotal != len(records):
            raise ValueError("FAISS and metadata counts do not match.")

        grouped = {}

        for i, record in enumerate(records):

            if not isinstance(record, dict):
                continue

            owner = record.get("user_id")

            if owner is None:
                continue

            key = (int(owner), record.get(
                "document_name", "Previously uploaded PDF"
            ))

            grouped.setdefault(key, []).append({
                "user_id": int(owner),
                "document_name": key[1],
                "page_number": record.get("page_number"),
                "content": record.get("text", ""),
                "embedding": "[" + ",".join(
                    map(str, old_index.reconstruct(i).tolist())
                ) + "]"
            })

        migrated = 0

        with engine.begin() as connection:

            for (owner, name), items in grouped.items():

                connection.execute(
                    text("""
                        DELETE FROM akip_document_chunks
                        WHERE user_id = :user_id
                        AND document_name = :document_name
                    """),
                    {
                        "user_id": owner,
                        "document_name": name
                    }
                )

                connection.execute(
                    text(f"""
                        INSERT INTO akip_document_chunks
                        (
                            user_id,
                            document_name,
                            page_number,
                            content,
                            embedding
                        )
                        VALUES
                        (
                            :user_id,
                            :document_name,
                            :page_number,
                            :content,
                            CAST(:embedding AS vector({self.dimension}))
                        )
                    """),
                    items
                )

                migrated += len(items)

        return {
            "status": "success",
            "migrated_chunks": migrated,
            "documents": len(grouped)
        }

    # ==========================================
    # SAVE FAISS
    # ==========================================

    def save(self):

        if self.use_postgres:
            return

        if not (
            len(self.text_chunks)
            == len(self.document_names)
            == len(self.document_user_ids)
            == len(self.page_numbers)
            == self.index.ntotal
        ):
            raise ValueError("Vector metadata is inconsistent.")

        records = [
            {
                "text": chunk,
                "document_name": name,
                "user_id": owner,
                "page_number": page
            }
            for chunk, name, owner, page in zip(
                self.text_chunks,
                self.document_names,
                self.document_user_ids,
                self.page_numbers
            )
        ]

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

            faiss.write_index(self.index, temp_index.name)

            with temp_chunks:
                json.dump(records, temp_chunks, ensure_ascii=False)

            os.replace(temp_index.name, self.index_path)
            os.replace(temp_chunks.name, self.chunks_path)

        finally:
            for path in (temp_index.name, temp_chunks.name):
                if os.path.exists(path):
                    os.remove(path)

    # ==========================================
    # LOAD FAISS
    # ==========================================

    def load(self):

        if not (
            os.path.exists(self.index_path)
            and os.path.exists(self.chunks_path)
        ):
            print("No previous FAISS database found.")
            return

        loaded_index = faiss.read_index(self.index_path)

        if loaded_index.d != self.dimension:
            raise ValueError("Saved FAISS dimension mismatch.")

        with open(self.chunks_path, "r", encoding="utf-8") as file:
            records = json.load(file)

        if loaded_index.ntotal != len(records):
            raise ValueError("FAISS metadata mismatch.")

        self.index = loaded_index

        for record in records:

            if isinstance(record, str):
                self.text_chunks.append(record)
                self.document_names.append("Previously uploaded PDF")
                self.document_user_ids.append(None)
                self.page_numbers.append(None)

            else:
                self.text_chunks.append(record.get("text", ""))
                self.document_names.append(
                    record.get("document_name", "Previously uploaded PDF")
                )

                owner = record.get("user_id")
                self.document_user_ids.append(
                    int(owner) if owner is not None else None
                )

                page = record.get("page_number")
                self.page_numbers.append(
                    int(page) if page is not None else None
                )

        print(
            f"FAISS loaded: {self.index.ntotal} records."
        )
