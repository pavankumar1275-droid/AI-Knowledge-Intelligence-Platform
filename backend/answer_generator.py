import os
import time
import random

from dotenv import load_dotenv
from google import genai


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# ==========================================
# 2. INITIALIZE GEMINI CLIENT
# ==========================================

client = genai.Client(api_key=api_key)

GEMINI_MODEL = "gemini-3.5-flash-lite"

MAX_RETRIES = 4


# ==========================================
# 3. CHECK TEMPORARY ERRORS
# ==========================================

def is_temporary_error(error):

    error_message = str(error).lower()

    temporary_errors = [
        "503",
        "unavailable",
        "high demand",
        "429",
        "resource_exhausted",
        "rate limit",
        "500",
        "internal",
        "504",
        "deadline exceeded",
        "timeout"
    ]

    return any(
        message in error_message
        for message in temporary_errors
    )


# ==========================================
# 4. GENERATE AI ANSWER
# ==========================================

def generate_answer(
    question,
    context,
    mode="document",
    conversation_history=None
):

    if conversation_history is None:
        conversation_history = []

    # ======================================
    # DOCUMENT MODE
    # ======================================

    if mode == "document":

        instructions = """
        Answer the user's question using ONLY the provided
        document context.

        Rules:
        1. Do not use outside knowledge.
        2. Use conversation history only to understand references.
        3. If the answer is missing, say it is not available
           in the uploaded document.
        4. Do not invent information.
        5. Give clear and structured answers.
        """

    # ======================================
    # AI KNOWLEDGE MODE
    # ======================================

    elif mode == "ai":

        instructions = """
        Answer the user's question using the uploaded document
        and your general knowledge.

        Rules:
        1. Use the uploaded document first.
        2. If the document does not contain the answer,
           supplement it with your general knowledge.
        3. Clearly separate document information from
           additional AI knowledge.
        4. Never claim general knowledge came from the document.
        5. Provide accurate, clear and structured explanations.
        6. Use conversation history to understand follow-up questions.
        7. Never give a standalone warning that the answer is
           unavailable when general knowledge can answer the question.
        8. If document information is missing, briefly mention
           that under "From the Uploaded Document", then provide
           the answer under "From General Knowledge".
        """

    else:
        raise ValueError("Invalid answer mode.")

    # ======================================
    # 5. FORMAT CONVERSATION HISTORY
    # ======================================

    history_text = ""

    for message in conversation_history:

        role = message.get("role", "user").upper()
        content = message.get("content", "")

        history_text += f"\n{role}: {content}\n"

    # ======================================
    # 6. PREPARE AI PROMPT
    # ======================================

    prompt = f"""
    You are an intelligent AI Knowledge Assistant.

    {instructions}

    PREVIOUS CONVERSATION:
    {history_text if history_text else "No previous conversation."}

    DOCUMENT CONTEXT:
    {context}

    CURRENT USER QUESTION:
    {question}

    ANSWER:
    """

    # ======================================
    # 7. GEMINI REQUEST WITH RETRIES
    # ======================================

    for attempt in range(MAX_RETRIES):

        try:

            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )

            answer = response.text

            if not answer:
                return (
                    "The AI model returned an empty response. "
                    "Please try again."
                )

            return answer

        except Exception as error:

            print(
                f"Gemini API error on attempt "
                f"{attempt + 1}/{MAX_RETRIES}: {error}"
            )

            # Do not retry permanent errors.
            if not is_temporary_error(error):

                raise RuntimeError(
                    "Gemini API request failed. "
                    "Please check the API configuration."
                ) from error

            # Final attempt completed.
            if attempt == MAX_RETRIES - 1:

                return (
                    "The AI service is temporarily unavailable. "
                    "Your document is still available. "
                    "Please try again later."
                )

            # Exponential backoff.
            wait_time = (2 ** attempt) + random.uniform(0, 1)

            print(
                f"Retrying Gemini request in "
                f"{wait_time:.1f} seconds..."
            )

            time.sleep(wait_time)