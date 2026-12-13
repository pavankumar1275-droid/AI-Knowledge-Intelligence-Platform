
import re
import numpy as np

from backend.embeddings import generate_embeddings


# ============================================================
# 1. CONFIGURATION
# ============================================================

LEXICAL_WEIGHT = 0.40
SEMANTIC_WEIGHT = 0.60

SUPPORTED_THRESHOLD = 0.65
PARTIAL_THRESHOLD = 0.45

MAX_EVIDENCE_RESULTS = 3

VERIFICATION_METHOD = (
    "RAG 2.5: Intelligent Claim Extraction + "
    "40% lexical + 60% semantic verification"
)

ASSESSMENT_NOTE = (
    "RAG 2.5 uses intelligent claim extraction and evaluates "
    "factual claims using 40% lexical overlap and 60% "
    "embedding-based semantic similarity. Headings, "
    "introductory text, incomplete statements, duplicates, "
    "and supporting-evidence sections are filtered during "
    "claim extraction. Similarity does not prove factual "
    "correctness or logical entailment. Review the source passages."
)

STOP_WORDS = {
    "the", "is", "are", "was", "were", "a", "an",
    "and", "or", "but", "to", "of", "in", "on",
    "for", "with", "by", "from", "as", "at",
    "it", "this", "that", "these", "those",
    "be", "been", "being", "has", "have", "had",
    "do", "does", "did", "will", "would", "could",
    "should", "can", "may", "might", "must",
    "their", "they", "them", "its", "we", "our",
    "based", "provided", "following", "below",
    "above", "document", "documents"
}

INTRODUCTORY_PATTERNS = [
    r"^based on the provided documents",
    r"^according to the provided documents",
    r"^based on the uploaded documents",
    r"^here is the structured summary",
    r"^here are the main objectives",
    r"^the answer is",
    r"^according to the document",
    r"^based on the document"
]

SECTION_HEADINGS = {
    "important points",
    "important points and key learnings",
    "key points",
    "key learnings",
    "key advantages",
    "advantages",
    "applications",
    "conclusion",
    "summary",
    "introduction",
    "references",
    "sources",
    "source documents",
    "citation verification",
    "individual claim analysis",
    "main objectives and concepts",
    "important findings and explanations",
    "key advantages and applications",
    "methodology and implementation details",
    "important conclusions",
    "relevant page numbers and supporting evidence",
    "supporting evidence",
    "source document name",
    "exact page number"
}

METADATA_PREFIXES = [
    "source document name:",
    "exact page number:",
    "supporting evidence:",
    "source documents:",
    "verification method:",
    "grounding score:",
    "total claims evaluated:",
    "evidence overlap indicator:"
]

EVIDENCE_SECTION_HEADINGS = {
    "relevant page numbers and supporting evidence",
    "supporting evidence",
    "evidence and page references",
    "source evidence",
    "evidence"
}

INCOMPLETE_STARTERS = (
    "focusing on",
    "based on",
    "including",
    "such as",
    "for example",
    "with respect to",
    "in relation to",
    "regarding",
    "concerning",
    "undertaken in",
    "consisting of",
    "depending on",
    "resulting in",
    "leading to"
)

FACTUAL_INDICATORS = {
    "is", "are", "was", "were",
    "has", "have", "had",
    "provides", "includes", "contains",
    "helps", "improves", "develops",
    "conducted", "undertaken",
    "completed", "identified",
    "requires", "enables",
    "supports", "contributes",
    "involves", "shows",
    "demonstrates", "offers",
    "establishes", "creates",
    "consists", "represents",
    "indicates", "describes",
    "achieved", "implemented",
    "performed", "designed",
    "increased", "reduced",
    "measures", "promotes",
    "ensures", "allows",
    "plays", "contains"
}

DANGLING_ENDINGS = {
    "and", "or", "but", "because",
    "with", "for", "to", "of",
    "in", "on", "at", "by",
    "from", "including", "such",
    "which", "that", "who",
    "whose", "through", "during"
}


# ============================================================
# 2. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if not text:
        return ""

    text = str(text)

    text = re.sub(
        r"^\s*#{1,6}\s*",
        "",
        text,
        flags=re.MULTILINE
    )

    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)

    text = re.sub(
        r"\[([^\]]+)\]\([^)]+\)",
        r"\1",
        text
    )

    text = re.sub(
        r"\(Source:\s*.*?\)",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\[Source:\s*.*?\]",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize(text):

    text = normalize_text(text)

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    return {
        word
        for word in words
        if word not in STOP_WORDS and len(word) > 1
    }


# ============================================================
# 3. HEADING AND METADATA DETECTION
# ============================================================

def is_section_heading(sentence):

    normalized = normalize_text(sentence).lower()

    normalized = re.sub(
        r"[:\-\s]+$",
        "",
        normalized
    )

    if normalized in SECTION_HEADINGS:
        return True

    if re.match(
        r"^\d+[\.)]\s*[a-zA-Z][^.!?]{0,90}:?$",
        normalized
    ):
        return True

    if (
        len(normalized.split()) <= 8
        and not re.search(
            r"\b(is|are|was|were|has|have|had|includes|provides|helps|developed|conducted|aims)\b",
            normalized
        )
        and normalized.endswith(":")
    ):
        return True

    return False


def is_metadata(sentence):

    normalized = normalize_text(sentence).lower()

    return any(
        normalized.startswith(prefix)
        for prefix in METADATA_PREFIXES
    )


def is_introductory_sentence(sentence):

    normalized = normalize_text(sentence).lower()

    return any(
        re.search(pattern, normalized)
        for pattern in INTRODUCTORY_PATTERNS
    )


def is_citation_only(sentence):

    text = normalize_text(sentence)

    if not text:
        return True

    patterns = [
        r"[\(\[]?\s*source\s*:.*?[\)\]]?",
        r"page numbers? not available",
        r"page\s+\d+\s*"
    ]

    return any(
        re.fullmatch(
            pattern,
            text,
            flags=re.IGNORECASE
        )
        for pattern in patterns
    )


# ============================================================
# 4. EVIDENCE QUOTE DETECTION
# ============================================================

def is_evidence_quote(sentence):

    text = normalize_text(sentence)

    if not text:
        return True

    if re.match(
        r"^page\s+\d+\s*:",
        text,
        flags=re.IGNORECASE
    ):
        return True

    if (
        text.startswith(('"', "'", "“", "‘"))
        or text.endswith(('"', "'", "”", "’"))
    ):
        return True

    return False


# ============================================================
# 5. CLAIM CLEANING
# ============================================================

def clean_claim(sentence):

    sentence = normalize_text(sentence)

    sentence = re.sub(
        r"^\s*(?:[-*•]|\d+[.)])\s*",
        "",
        sentence
    ).strip()

    known_labels = [
        "main objectives and concepts:",
        "important findings and explanations:",
        "key advantages and applications:",
        "important conclusions:",
        "methodology and implementation details:"
    ]

    lower_sentence = sentence.lower()

    for label in known_labels:

        if lower_sentence.startswith(label):

            sentence = sentence[len(label):].strip()

            break

    return sentence


# ============================================================
# 6. RAG 2.5 - SENTENCE COMPLETENESS
# ============================================================
def is_complete_claim(sentence):

    if not sentence:
        return False

    sentence = sentence.strip()

    words = sentence.split()

    # Require at least four words.
    if len(tokenize(sentence)) < 4:
        return False

    lower_sentence = sentence.lower().strip()

    # Reject incomplete sentence openings.
    if lower_sentence.startswith(INCOMPLETE_STARTERS):
        return False

    # Reject dangling conjunctions and prepositions.
    final_word = re.sub(
        r"[.!?]+$",
        "",
        words[-1]
    ).lower().strip(".,;:")

    if final_word in DANGLING_ENDINGS:
        return False

    # Accept structured factual statements.
    # Example: Education: B.Tech in Computer Science.
    if ":" in sentence:

        label, value = sentence.split(":", 1)

        if (
            label.strip()
            and len(tokenize(value)) >= 2
        ):
            return True

    # Accept sentences with factual indicators.
    if any(
        word.lower().strip(".,;:!?")
        in FACTUAL_INDICATORS
        for word in words
    ):
        return True

    # Accept common factual verbs.
    factual_verbs = {
        "is", "are", "was", "were",
        "has", "have", "had",
        "completed", "studied",
        "earned", "received",
        "participated", "worked",
        "developed", "created",
        "holds", "uses", "knows",
        "includes", "contains",
        "graduated", "certified"
    }

    if any(
        word.lower().strip(".,;:!?")
        in factual_verbs
        for word in words
    ):
        return True

    return False

# ============================================================
# 7. RAG 2.5 - INTELLIGENT CLAIM EXTRACTION
# ============================================================

def extract_claims(answer):

    if not answer:
        return []

    claims = []
    seen = set()

    in_evidence_section = False

    ignored_headings = (
        SECTION_HEADINGS
        | EVIDENCE_SECTION_HEADINGS
    )

    for raw_line in str(answer).splitlines():

        line = normalize_text(raw_line)

        if not line:
            continue

        # Remove Markdown formatting.
        line = re.sub(
            r"^#+\s*",
            "",
            line
        )

        line = re.sub(
            r"^\*\*(.*?)\*\*$",
            r"\1",
            line
        )

        # Remove bullet and numbering prefixes.
        line = re.sub(
            r"^\s*(?:[-*•]\s*|\d+[\.)]\s*)",
            "",
            line
        ).strip()

        if not line:
            continue

        heading_check = line.lower().strip(" :.-")

        # Detect evidence sections.
        if heading_check in ignored_headings:

            if heading_check in EVIDENCE_SECTION_HEADINGS:
                in_evidence_section = True

            continue

        # Ignore content inside dedicated evidence sections.
        if in_evidence_section:
            continue

        if is_metadata(line):
            continue

        if is_section_heading(line):
            continue

        if is_introductory_sentence(line):
            continue

        if is_citation_only(line):
            continue

        if is_evidence_quote(line):
            continue

        # Remove page references.
        line = re.sub(
            r"\(?\bPages?\s+\d+(?:\s*[,–-]\s*\d+)*\)?",
            "",
            line,
            flags=re.IGNORECASE
        ).strip()

        if not line:
            continue

        # Split multiple sentences.
        sentences = re.split(
            r"(?<=[.!?])\s+",
            line
        )

        for sentence in sentences:

            sentence = clean_claim(sentence)

            if not sentence:
                continue

            if is_section_heading(sentence):
                continue

            if is_introductory_sentence(sentence):
                continue

            if is_citation_only(sentence):
                continue

            if is_evidence_quote(sentence):
                continue

            words = sentence.split()

            # Minimum meaningful token count.
            if len(tokenize(sentence)) < 4:
                continue

            # Sentence completeness validation.
            if not is_complete_claim(sentence):
                continue

            # Duplicate detection.
            tokens = tokenize(sentence)

            fingerprint = " ".join(
                sorted(tokens)
            )

            if fingerprint in seen:
                continue

            seen.add(fingerprint)

            claims.append(sentence)

    return claims


# ============================================================
# 8. COSINE SIMILARITY
# ============================================================

def cosine_similarity(vector_a, vector_b):

    vector_a = np.asarray(
        vector_a,
        dtype=np.float32
    )

    vector_b = np.asarray(
        vector_b,
        dtype=np.float32
    )

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    score = np.dot(
        vector_a,
        vector_b
    ) / (norm_a * norm_b)

    return float(
        np.clip(score, 0.0, 1.0)
    )


# ============================================================
# 9. LEXICAL SIMILARITY
# ============================================================

def calculate_lexical_similarity(
    claim_tokens,
    source_tokens
):

    if not claim_tokens or not source_tokens:
        return 0.0

    matched_tokens = claim_tokens.intersection(
        source_tokens
    )

    precision = (
        len(matched_tokens) /
        len(claim_tokens)
    )

    recall = (
        len(matched_tokens) /
        len(source_tokens)
    )

    if precision + recall == 0:
        f1_score = 0.0

    else:
        f1_score = (
            2 * precision * recall /
            (precision + recall)
        )

    coverage = precision

    return float(
        0.7 * coverage +
        0.3 * f1_score
    )


# ============================================================
# 10. VERIFY ONE CLAIM
# ============================================================

def verify_claim(
    claim,
    source_chunks,
    claim_embedding=None,
    source_embeddings=None
):

    claim_tokens = tokenize(claim)

    if not claim_tokens:

        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "support_score": 0.0,
            "evidence": []
        }

    valid_chunks = [

        chunk
        for chunk in source_chunks

        if chunk.get("text")
        and tokenize(chunk.get("text", ""))

    ]

    if not valid_chunks:

        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "support_score": 0.0,
            "evidence": []
        }

    source_texts = [
        chunk.get("text", "")
        for chunk in valid_chunks
    ]

    if claim_embedding is None:

        embeddings = generate_embeddings(
            [claim] + source_texts
        )

        claim_embedding = embeddings[0]

        source_embeddings = embeddings[1:]

    elif source_embeddings is None:

        source_embeddings = generate_embeddings(
            source_texts
        )

    best_score = 0.0

    evidence = []

    for index, chunk in enumerate(valid_chunks):

        source_tokens = tokenize(
            chunk.get("text", "")
        )

        matched_tokens = claim_tokens.intersection(
            source_tokens
        )

        lexical_score = calculate_lexical_similarity(
            claim_tokens,
            source_tokens
        )

        semantic_score = cosine_similarity(
            claim_embedding,
            source_embeddings[index]
        )

        combined_score = (
            LEXICAL_WEIGHT * lexical_score
            + SEMANTIC_WEIGHT * semantic_score
        )

        best_score = max(
            best_score,
            combined_score
        )

        if combined_score >= PARTIAL_THRESHOLD:

            evidence_item = {

                "document_name": chunk.get(
                    "document_name",
                    "Unknown document"
                ),

                "page_number": chunk.get(
                    "page_number"
                ),

                "chunk_id": chunk.get(
                    "chunk_id",
                    chunk.get("id")
                ),

                "matched_terms": sorted(
                    matched_tokens
                ),

                "lexical_score": round(
                    lexical_score,
                    3
                ),

                "semantic_similarity": round(
                    semantic_score,
                    3
                ),

                "support_score": round(
                    combined_score,
                    3
                )
            }

            evidence.append(evidence_item)

    evidence.sort(
        key=lambda item: item["support_score"],
        reverse=True
    )

    if best_score >= SUPPORTED_THRESHOLD:

        status = "supported"

    elif best_score >= PARTIAL_THRESHOLD:

        status = "partially_supported"

    else:

        status = "insufficient_evidence"

    return {

        "claim": claim,

        "status": status,

        "support_score": round(
            best_score,
            3
        ),

        "evidence": evidence[:MAX_EVIDENCE_RESULTS]
    }


# ============================================================
# 11. VERIFY COMPLETE ANSWER
# ============================================================

def verify_answer(
    answer,
    source_chunks,
    mode="document"
):
    general_knowledge_claims = []

    # -------------------------------------------------
    # Separate document claims from AI-generated claims
    # -------------------------------------------------
    document_answer = answer

    if mode == "ai":
        document_lines = []
        general_lines = []
        current_section = None
        found_sections = False

        for line in answer.splitlines():
            heading = re.sub(
                r"[*#_`:\s.-]",
                "",
                line.lower()
            )

            if (
                "fromtheuploadeddocument" in heading
                or "fromuploadeddocument" in heading
                or heading == "documentevidence"
            ):
                current_section = "document"
                found_sections = True
                continue

            if (
                "fromgeneralknowledge" in heading
                or "additionalai knowledge".replace(" ", "") in heading
                or heading == "generalknowledge"
            ):
                current_section = "general"
                found_sections = True
                continue

            if current_section == "document":
                document_lines.append(line)

            elif current_section == "general":
                general_lines.append(line)

        if found_sections:
            document_answer = "\n".join(document_lines)
            general_answer = "\n".join(general_lines)

            general_claims = extract_claims(general_answer)

            general_knowledge_claims = [
                {
                    "claim": claim,
                    "status": "ai_generated",
                    "support_score": None,
                    "evidence": []
                }
                for claim in general_claims
            ]

    # -------------------------------------------------
    # Extract claims for document verification
    # -------------------------------------------------
    claims = extract_claims(document_answer)

    if not claims:
        return {
            "verification_status": "not_evaluated",
            "grounding_score": 0.0,
            "total_claims": 0,
            "supported_claims": 0,
            "partially_supported_claims": 0,
            "unsupported_claims": 0,
            "claims": [],
            "general_knowledge_claims": general_knowledge_claims,
            "total_ai_generated_claims": len(general_knowledge_claims),
            "verification_method": VERIFICATION_METHOD,
            "assessment_note": (
                ASSESSMENT_NOTE
                + " General-knowledge claims are not evaluated "
                "against uploaded documents and are excluded "
                "from the grounding score."
            ),
            "mode": mode
        }

    # -------------------------------------------------
    # Validate source chunks
    # -------------------------------------------------
    valid_chunks = [
        chunk
        for chunk in source_chunks
        if chunk.get("text")
        and tokenize(chunk.get("text", ""))
    ]

    if not valid_chunks:
        results = [
            {
                "claim": claim,
                "status": "insufficient_evidence",
                "support_score": 0.0,
                "evidence": []
            }
            for claim in claims
        ]

        return {
            "verification_status": "needs_review",
            "grounding_score": 0.0,
            "total_claims": len(results),
            "supported_claims": 0,
            "partially_supported_claims": 0,
            "unsupported_claims": len(results),
            "claims": results,
            "general_knowledge_claims": general_knowledge_claims,
            "total_ai_generated_claims": len(general_knowledge_claims),
            "verification_method": VERIFICATION_METHOD,
            "assessment_note": ASSESSMENT_NOTE,
            "mode": mode
        }

    # -------------------------------------------------
    # Generate embeddings together
    # -------------------------------------------------
    source_texts = [
        chunk.get("text", "")
        for chunk in valid_chunks
    ]

    all_embeddings = generate_embeddings(
        claims + source_texts
    )

    claim_embeddings = all_embeddings[:len(claims)]
    source_embeddings = all_embeddings[len(claims):]

    # -------------------------------------------------
    # Verify document claims using existing RAG 2.5
    # -------------------------------------------------
    results = []

    for index, claim in enumerate(claims):
        result = verify_claim(
            claim=claim,
            source_chunks=valid_chunks,
            claim_embedding=claim_embeddings[index],
            source_embeddings=source_embeddings
        )

        results.append(result)

    supported = sum(
        item["status"] == "supported"
        for item in results
    )

    partially_supported = sum(
        item["status"] == "partially_supported"
        for item in results
    )

    unsupported = sum(
        item["status"] == "insufficient_evidence"
        for item in results
    )

    grounding_score = sum(
        item["support_score"]
        for item in results
    ) / len(results)

    if unsupported > 0:
        overall_status = "needs_review"

    elif partially_supported > 0:
        overall_status = "partially_verified"

    else:
        overall_status = "supported_by_retrieved_text"

    # -------------------------------------------------
    # Final verification response
    # -------------------------------------------------
    return {
        "verification_status": overall_status,
        "grounding_score": round(
            grounding_score * 100,
            2
        ),
        "total_claims": len(results),
        "supported_claims": supported,
        "partially_supported_claims": partially_supported,
        "unsupported_claims": unsupported,
        "claims": results,
        "general_knowledge_claims": general_knowledge_claims,
        "total_ai_generated_claims": len(general_knowledge_claims),
        "verification_method": VERIFICATION_METHOD,
        "assessment_note": (
            ASSESSMENT_NOTE
            + " General-knowledge claims are not evaluated "
            "against uploaded documents and are excluded "
            "from the grounding score."
        ),
        "mode": mode
    }