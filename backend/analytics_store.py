import json
import os
from datetime import datetime
from collections import Counter
from threading import Lock


class AnalyticsStore:

    def __init__(self):

        project_dir = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )

        # Use writable temporary storage on Vercel.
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

        os.makedirs(self.storage_dir, exist_ok=True)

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

    # Load saved analytics
    def load(self):

        if os.path.exists(self.file_path):

            try:

                with open(
                    self.file_path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    self.data = json.load(file)

            except (json.JSONDecodeError, OSError):

                self.data = {
                    "questions": [],
                    "uploads": [],
                    "deletions": []
                }

    # Save analytics
    def save(self):

        with open(
            self.file_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.data,
                file,
                indent=4
            )

    # Record a question
    def record_question(self, mode, source_documents):

        with self.lock:

            self.data["questions"].append({
                "timestamp": datetime.now().isoformat(),
                "mode": mode,
                "source_documents": source_documents
            })

            self.save()

    # Record document upload
    def record_upload(self, filename, chunks):

        with self.lock:

            self.data["uploads"].append({
                "timestamp": datetime.now().isoformat(),
                "filename": filename,
                "chunks": chunks
            })

            self.save()

    # Record document deletion
    def record_deletion(self, filename):

        with self.lock:

            self.data["deletions"].append({
                "timestamp": datetime.now().isoformat(),
                "filename": filename
            })

            self.save()

    # Generate analytics
    def get_analytics(self):

        with self.lock:

            questions = self.data["questions"]

            ai_questions = sum(
                1 for q in questions
                if q["mode"] == "ai"
            )

            document_questions = sum(
                1 for q in questions
                if q["mode"] == "document"
            )

            daily_activity = Counter()

            for question in questions:

                day = question["timestamp"][:10]

                daily_activity[day] += 1

            document_usage = Counter()

            for question in questions:

                for document in question.get(
                    "source_documents", []
                ):

                    document_usage[document] += 1

            return {
                "total_questions": len(questions),
                "ai_questions": ai_questions,
                "document_questions": document_questions,
                "total_uploads": len(self.data["uploads"]),
                "total_deletions": len(self.data["deletions"]),
                "daily_activity": dict(
                    sorted(daily_activity.items())
                ),
                "popular_documents": dict(
                    document_usage.most_common(10)
                )
            }


# Create analytics instance
analytics_store = AnalyticsStore()