"""
Grounded Interview Manager
==========================

Generates tender clarification questions strictly derived from retrieved clauses
in the GCC and Procurement Manual documents (never random/ungrounded questions).
"""

from dataclasses import dataclass, field
import re
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from app.llm.gemini_client import GeminiLLMClient
from app.retrieval.retriever import Retriever
from app.utils.logger import get_logger
from app.vectordb.chroma_db import RetrievedChunk

logger = get_logger(__name__)

ALLOWED_INTERVIEW_DOC_TYPES = ["GCC", "PROCUREMENT_MANUAL"]


class InterviewQuestion(BaseModel):
    """
    A single tender clarification question backed by a GCC or Procurement Manual clause.
    """

    id: str = Field(..., description="Short unique question id such as q1, q2.")
    question: str = Field(..., description="Clear question to ask the user.")
    why_needed: str = Field(
        ...,
        description="Why this answer is required to draft the tender per the cited rule.",
    )
    source_document: Literal["GCC", "PROCUREMENT_MANUAL"] = Field(
        ..., description="Must be either GCC or PROCUREMENT_MANUAL."
    )
    source_file: str = Field(
        ..., description="Exact PDF filename from the retrieved chunk metadata."
    )
    page: int = Field(..., description="Page number from the retrieved chunk metadata.")
    clause_or_section: str = Field(
        ..., description="Clause number or section title from the retrieved excerpt."
    )
    evidence_quote: str = Field(
        ...,
        description="Short verbatim excerpt copied from the retrieved chunk proving this question comes from the document.",
    )
    suggested_placeholder: str = Field(
        default="",
        description="Example answer format to guide the user.",
    )
    required: bool = Field(
        default=True,
        description="Whether this detail is mandatory before finalizing the tender.",
    )


class InterviewQuestionBatch(BaseModel):
    questions: List[InterviewQuestion] = Field(default_factory=list)


@dataclass
class InterviewSession:
    """
    Holds the state of an interactive tender interview.
    """

    tender_request: str
    questions: List[InterviewQuestion] = field(default_factory=list)
    answers: Dict[str, str] = field(default_factory=dict)
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    follow_up_checked: bool = False

    def set_answer(self, question_id: str, answer: str) -> None:
        self.answers[question_id] = answer.strip()

    def get_unanswered_ids(self) -> List[str]:
        """
        Return IDs of questions that do not yet have a non-empty answer.
        """
        return [
            q.id
            for q in self.questions
            if not self.answers.get(q.id, "").strip()
        ]

    def is_complete(self) -> bool:
        """
        Return True when every question has a non-empty answer
        (including 'NA' or 'Put in later').
        """
        return len(self.get_unanswered_ids()) == 0

    @staticmethod
    def classify_answer(raw_answer: str) -> str:
        """
        Classify an answer as 'na', 'placeholder', or 'provided'.
        """
        normalized = re.sub(r"\s+", " ", raw_answer.strip().lower())
        if normalized in ("na", "n/a", "not applicable"):
            return "na"
        if normalized in ("put in later", "fill later", "later", "tbd"):
            return "placeholder"
        return "provided"

    def get_qa_pairs(self) -> List[Dict[str, str]]:
        pairs: List[Dict[str, str]] = []
        for q in self.questions:
            raw_answer = self.answers.get(q.id, "").strip()
            answer_mode = self.classify_answer(raw_answer) if raw_answer else "placeholder"
            pairs.append(
                {
                    "id": q.id,
                    "question": q.question,
                    "answer": raw_answer,
                    "answer_mode": answer_mode,
                    "source_ref": f"{q.source_document} ({q.source_file}, p.{q.page}, {q.clause_or_section})",
                }
            )
        return pairs


class InterviewManager:
    """
    Retrieves relevant GCC & Procurement Manual clauses for a tender request
    and produces strictly grounded interview questions with citations.
    """

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        llm_client: Optional[GeminiLLMClient] = None,
    ):
        self.retriever = retriever or Retriever()
        self.llm = llm_client or GeminiLLMClient()

    @staticmethod
    def _build_interview_queries(tender_request: str) -> List[str]:
        topic = tender_request.strip()
        return [
            f"{topic} estimated cost tender value mode of tendering open limited single",
            f"{topic} scope of work site location specifications quantity",
            f"{topic} earnest money deposit EMD bid security tender cost",
            f"{topic} eligibility criteria technical experience financial turnover qualification",
            f"{topic} completion period delivery schedule defect liability period warranty",
            f"{topic} performance security payment terms liquidated damages safety metro",
        ]

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", text.lower()).strip()

    @classmethod
    def _verify_grounding(
        cls,
        questions: List[InterviewQuestion],
        chunks: List[RetrievedChunk],
    ) -> List[InterviewQuestion]:
        """
        Keep only questions whose evidence_quote meaningfully appears in the
        retrieved GCC / Procurement Manual chunks.
        """
        corpus = cls._normalize_text(" ".join(c.page_content for c in chunks))
        valid_sources = {
            str(c.metadata.get("source", "")) for c in chunks if c.metadata
        }

        verified: List[InterviewQuestion] = []
        seen_questions = set()

        for q in questions:
            q_norm = cls._normalize_text(q.question)
            if not q_norm or q_norm in seen_questions:
                continue
            if not q.clause_or_section.strip() or not q.evidence_quote.strip():
                continue

            quote_norm = cls._normalize_text(q.evidence_quote)
            quote_words = [w for w in re.findall(r"[a-z0-9]+", quote_norm) if len(w) > 2]
            if not quote_words:
                continue

            # Check either exact substring match or high token overlap in retrieved chunks
            exact_hit = len(quote_norm) >= 12 and quote_norm[:40] in corpus
            token_hits = sum(1 for w in quote_words if w in corpus)
            overlap_ratio = token_hits / len(quote_words)

            if not exact_hit and overlap_ratio < 0.65:
                logger.warning(
                    f"Filtered ungrounded interview question '{q.id}': {q.question}"
                )
                continue

            if valid_sources and q.source_file not in valid_sources:
                # Match to best chunk containing the quote if filename was slightly abbreviated
                matched_chunk = next(
                    (
                        c
                        for c in chunks
                        if quote_norm[:30] in cls._normalize_text(c.page_content)
                    ),
                    None,
                )
                if matched_chunk:
                    q.source_file = str(matched_chunk.metadata.get("source", q.source_file))
                    q.page = int(matched_chunk.metadata.get("page", q.page) or q.page)

            seen_questions.add(q_norm)
            verified.append(q)

        return verified

    def start_interview(
        self,
        tender_request: str,
        max_questions: int = 8,
    ) -> InterviewSession:
        """
        Create an InterviewSession with questions grounded strictly in GCC
        and Procurement Manual chunks retrieved for `tender_request`.
        """
        if not tender_request or not tender_request.strip():
            raise ValueError("tender_request must not be empty.")

        queries = self._build_interview_queries(tender_request)
        chunks = self.retriever.retrieve_by_document_types(
            queries=queries,
            document_types=ALLOWED_INTERVIEW_DOC_TYPES,
            k_per_query=2,
        )
        if not chunks:
            raise RuntimeError(
                "No GCC or Procurement Manual chunks could be retrieved from ChromaDB. "
                "Please ensure the knowledge base is indexed first."
            )

        context_text = self.retriever.format_chunks(chunks)

        system_instruction = (
            "You are a public procurement compliance interviewer.\n"
            "Your task is to generate clarification questions needed to draft a tender, "
            "based EXCLUSIVELY on the retrieved GCC and Procurement Manual excerpts.\n\n"
            "STRICT GROUNDING RULES:\n"
            "1. Every question MUST be directly justified by a rule, threshold, requirement, "
            "or clause present in the Retrieved GCC & Procurement Manual Excerpts.\n"
            "2. DO NOT invent random or generic questions that lack an explicit basis in the excerpts.\n"
            "3. Copy a short verbatim `evidence_quote` from the supporting excerpt, along with its "
            "exact `source_document` (GCC or PROCUREMENT_MANUAL), `source_file`, `page`, and `clause_or_section`.\n"
            "4. Tailor the phrasing of each question specifically to the user's tender request "
            "(e.g., if they asked for CCTV installation at Rithala Metro, ask specifically about "
            "the CCTV locations/areas at Rithala Metro, estimated cost, completion timeline, etc., "
            "wherever those rules appear in the excerpts).\n"
            f"5. Return between 5 and {max_questions} high-value, non-overlapping questions."
        )

        prompt = (
            f"### User Tender Request\n{tender_request.strip()}\n\n"
            f"### Retrieved GCC & Procurement Manual Excerpts\n{context_text}\n\n"
            "Generate the grounded interview questions now."
        )

        batch = self.llm.generate_structured(
            prompt=prompt,
            response_schema=InterviewQuestionBatch,
            system_instruction=system_instruction,
            temperature=0.1,
        )

        verified = self._verify_grounding(batch.questions, chunks)[:max_questions]
        for idx, q in enumerate(verified, start=1):
            q.id = f"q{idx}"
            q.required = True

        logger.info(
            f"Generated {len(verified)} grounded interview questions "
            f"(from {len(batch.questions)} candidates)."
        )
        return InterviewSession(
            tender_request=tender_request.strip(),
            questions=verified,
            retrieved_chunks=chunks,
        )

    def check_follow_ups(
        self,
        session: InterviewSession,
        max_follow_ups: int = 3,
    ) -> List[InterviewQuestion]:
        """
        Inspect user answers against GCC & Procurement Manual rules to see if any
        additional grounded follow-up questions are triggered (e.g., cost-based
        tendering mode, two-packet vs single-packet, specific site/safety clearances).
        """
        answered = [
            f"- {q.question} -> {session.answers.get(q.id, '').strip()}"
            for q in session.questions
            if session.answers.get(q.id, "").strip()
        ]
        if not answered:
            session.follow_up_checked = True
            return []

        followup_query = (
            f"{session.tender_request} " + " ".join(answered)
        )[:500]
        extra_chunks = self.retriever.retrieve_by_document_types(
            queries=[
                followup_query,
                "tender value threshold approval authority bid system EMD performance security",
            ],
            document_types=ALLOWED_INTERVIEW_DOC_TYPES,
            k_per_query=3,
        )

        all_chunks = list(session.retrieved_chunks)
        seen_cids = {c.metadata.get("chunk_id") for c in all_chunks}
        for c in extra_chunks:
            cid = c.metadata.get("chunk_id")
            if cid not in seen_cids:
                all_chunks.append(c)
                seen_cids.add(cid)

        existing_questions = "\n".join(f"- {q.question}" for q in session.questions)
        context_text = self.retriever.format_chunks(all_chunks)

        system_instruction = (
            "You are a public procurement compliance interviewer reviewing initial user answers.\n"
            "Return ONLY truly necessary follow-up questions (0 to "
            f"{max_follow_ups}) that are newly triggered by the user's answers AND explicitly "
            "required by the Retrieved GCC & Procurement Manual Excerpts.\n"
            "Do NOT repeat already asked questions. If everything needed is already covered, return an empty list."
        )

        prompt = (
            f"### User Tender Request\n{session.tender_request}\n\n"
            f"### Already Asked Questions\n{existing_questions}\n\n"
            f"### User Answers So Far\n" + "\n".join(answered) + "\n\n"
            f"### Retrieved GCC & Procurement Manual Excerpts\n{context_text}"
        )

        batch = self.llm.generate_structured(
            prompt=prompt,
            response_schema=InterviewQuestionBatch,
            system_instruction=system_instruction,
            temperature=0.1,
        )

        existing_norm = {self._normalize_text(q.question) for q in session.questions}
        verified = [
            q
            for q in self._verify_grounding(batch.questions, all_chunks)
            if self._normalize_text(q.question) not in existing_norm
        ][:max_follow_ups]

        start_idx = len(session.questions) + 1
        for offset, q in enumerate(verified):
            q.id = f"q{start_idx + offset}"
            q.required = True
            session.questions.append(q)

        session.retrieved_chunks = all_chunks
        session.follow_up_checked = True
        logger.info(f"Added {len(verified)} grounded follow-up questions.")
        return verified
