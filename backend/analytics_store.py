import json
import os
import tempfile

from datetime import datetime, timezone
from collections import Counter
from threading import Lock


class AnalyticsStore:

    def __init__(self):

        project_dir = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )

        if os.getenv("VERCEL") == "1":

            self.storage_dir = os.path.join(
                "/tmp",
                "ai_knowledge_platform",
                "analytics"
            )

        else:

            self.storage_dir = os.path.join(
                project_dir,
                "data",
                "analytics"
            )

        os.makedirs(
            self.storage_dir,
            exist_ok=True
        )

        self.file_path = os.path.join(
            self.storage_dir,
            "analytics.json"
        )

        self.lock = Lock()

        self.data = {
            "questions": [],
            "uploads": [],
            "deletions": []
        }

        self.load()

    # ==========================================
    # 1. DEFAULT DATA
    # ==========================================

    def get_default_data(self):

        return {
            "questions": [],
            "uploads": [],
            "deletions": []
        }

    # ==========================================
    # 2. LOAD ANALYTICS
    # ==========================================

    def load(self):

        if not os.path.exists(self.file_path):
            return

        try:

            with open(
                self.file_path,
                "r",
                encoding="utf-8"
            ) as file:

                loaded_data = json.load(file)

            if not isinstance(loaded_data, dict):
                raise ValueError("Invalid analytics data.")

            default_data = self.get_default_data()

            for key in default_data:

                if isinstance(loaded_data.get(key), list):
                    default_data[key] = loaded_data[key]

            self.data = default_data

        except (json.JSONDecodeError, OSError, ValueError):

            self.data = self.get_default_data()

    # ==========================================
    # 3. SAVE ANALYTICS
    # ==========================================

    def save(self):

        temporary_path = None

        try:

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.storage_dir,
                delete=False
            ) as file:

                temporary_path = file.name

                json.dump(
                    self.data,
                    file,
                    indent=4
                )

            os.replace(
                temporary_path,
                self.file_path
            )

        except Exception:

            if temporary_path and os.path.exists(temporary_path):
                os.remove(temporary_path)

            raise

    # ==========================================
    # 4. RECORD QUESTION
    # ==========================================

    def record_question(
        self,
        mode,
        source_documents,
        user_id
    ):

        with self.lock:

            self.data["questions"].append({

                "user_id": user_id,

                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),

                "mode": mode,

                "source_documents": source_documents or []

            })

            self.save()

    # ==========================================
    # 5. RECORD DOCUMENT UPLOAD
    # ==========================================

    def record_upload(
        self,
        filename,
        chunks,
        user_id
    ):

        with self.lock:

            self.data["uploads"].append({

                "user_id": user_id,

                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),

                "filename": filename,

                "chunks": chunks

            })

            self.save()

    # ==========================================
    # 6. RECORD DOCUMENT DELETION
    # ==========================================

    def record_deletion(
        self,
        filename,
        user_id
    ):

        with self.lock:

            self.data["deletions"].append({

                "user_id": user_id,

                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),

                "filename": filename

            })

            self.save()

    # ==========================================
    # 7. GET USER ANALYTICS
    # ==========================================

    def get_analytics(self, user_id):

        with self.lock:

            questions = [
                q for q in self.data["questions"]
                if q.get("user_id") == user_id
            ]

            uploads = [
                u for u in self.data["uploads"]
                if u.get("user_id") == user_id
            ]

            deletions = [
                d for d in self.data["deletions"]
                if d.get("user_id") == user_id
            ]

            # Question statistics

            ai_questions = sum(
                1 for q in questions
                if q.get("mode") == "ai"
            )

            document_questions = sum(
                1 for q in questions
                if q.get("mode") == "document"
            )

            # Daily activity

            daily_activity = Counter()

            for question in questions:

                timestamp = question.get("timestamp", "")

                if timestamp:
                    daily_activity[timestamp[:10]] += 1

            # Popular documents

            document_usage = Counter()

            for question in questions:

                for document in question.get(
                    "source_documents",
                    []
                ):

                    document_usage[document] += 1

            # Upload statistics

            total_chunks = sum(
                upload.get("chunks", 0)
                for upload in uploads
            )

            # Final analytics response

            return {

                "user_id": user_id,

                "total_questions": len(questions),

                "ai_questions": ai_questions,

                "document_questions": document_questions,

                "total_uploads": len(uploads),

                "total_deletions": len(deletions),

                "total_chunks": total_chunks,

                "daily_activity": dict(
                    sorted(daily_activity.items())
                ),

                "popular_documents": dict(
                    document_usage.most_common(10)
                )

            }


# ==========================================
# 8. CREATE ANALYTICS INSTANCE
# ==========================================

analytics_store = AnalyticsStore()