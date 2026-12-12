"""
Tender Drafting Engine
======================

Generates a structured, procurement-compliant Tender Template grounded in:
- GCC (General Conditions of Contract)
- DMRC Procurement Manual
- Reference Tender Template (MCA)
and enriched with answers collected from the Interview Manager.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.llm.gemini_client import GeminiLLMClient
from app.retrieval.retriever import Retriever
from app.utils.logger import get_logger
from app.vectordb.chroma_db import RetrievedChunk

logger = get_logger(__name__)


@dataclass
class TenderDraftResult:
    """
    Output of the TenderDrafter containing the drafted template and citations.
    """

    title: str
    markdown_content: str
    sources_used: List[Dict[str, Any]] = field(default_factory=list)


class TenderDrafter:
    """
    Drafts comprehensive tender templates using Gemini and multi-document RAG.
    """

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        llm_client: Optional[GeminiLLMClient] = None,
    ):
        self.retriever = retriever or Retriever()
        self.llm = llm_client or GeminiLLMClient()

    @staticmethod
    def _build_drafting_queries(
        tender_request: str,
        qa_pairs: List[Dict[str, str]],
    ) -> Dict[str, List[str]]:
        answer_keywords = " ".join(
            f"{item.get('answer', '')}" for item in qa_pairs if item.get("answer")
        ).strip()
        combined_topic = f"{tender_request} {answer_keywords}".strip()

        return {
            "PROCUREMENT_MANUAL": [
                f"{combined_topic} mode of tendering open limited single tender estimated cost",
                f"{tender_request} bid evaluation technical commercial qualification eligibility criteria",
                "EMD earnest money deposit tender cost bid validity timeline",
            ],
            "GCC": [
                f"{tender_request} scope of work execution site conditions safety obligations",
                "performance security bank guarantee retention money payment terms",
                "completion period extension of time liquidated damages defect liability warranty",
                "arbitration dispute resolution termination force majeure insurance",
            ],
            "TENDER_TEMPLATE": [
                f"{tender_request} notice inviting tender instructions to bidders",
                "special conditions of contract technical specifications scope of work",
                "bill of quantities BOQ price schedule annexures undertakings forms",
            ],
        }

    @staticmethod
    def _format_qa_section(qa_pairs: List[Dict[str, str]]) -> str:
        if not qa_pairs:
            return "No interview responses provided. Use clearly marked `[TO BE FILLED: ...]` placeholders where project specifics are missing."

        lines = []
        for idx, qa in enumerate(qa_pairs, start=1):
            question = qa.get("question", "").strip()
            raw_answer = qa.get("answer", "").strip()
            mode = qa.get("answer_mode", "")
            norm = raw_answer.lower()

            if mode == "na" or norm in ("na", "n/a", "not applicable"):
                answer_text = (
                    "NA — Explicitly marked Not Applicable by the user "
                    "(mark this item/clause as Not Applicable / N/A; do NOT insert a [TO BE FILLED] placeholder)."
                )
            elif mode == "placeholder" or not raw_answer or norm in ("put in later", "fill later", "later", "tbd"):
                answer_text = (
                    "Put in later — Placeholder requested by the user "
                    "(insert an explicit `[TO BE FILLED: <specific detail>]` placeholder)."
                )
            else:
                answer_text = raw_answer

            source_ref = qa.get("source_ref", "").strip()
            ref_suffix = f" *(Derived from: {source_ref})*" if source_ref else ""
            lines.append(f"{idx}. **Q:** {question}{ref_suffix}\n   **A:** {answer_text}")
        return "\n".join(lines)

    @staticmethod
    def _extract_source_metadata(chunks: List[RetrievedChunk]) -> List[Dict[str, Any]]:
        sources = []
        for chunk in chunks:
            meta = chunk.metadata or {}
            sources.append(
                {
                    "document_type": meta.get("document_type", "UNKNOWN"),
                    "source": meta.get("source", "Unknown"),
                    "page": meta.get("page"),
                    "section": meta.get("section"),
                    "clause": meta.get("clause"),
                    "excerpt": chunk.page_content[:300].strip(),
                }
            )
        return sources

    def draft_template(
        self,
        tender_request: str,
        qa_pairs: Optional[List[Dict[str, str]]] = None,
    ) -> TenderDraftResult:
        """
        Retrieve relevant clauses from GCC, Procurement Manual, and Template docs
        and generate a complete tender template in Markdown.
        """
        if not tender_request or not tender_request.strip():
            raise ValueError("tender_request must not be empty.")

        qa_list = qa_pairs or []
        query_plan = self._build_drafting_queries(tender_request.strip(), qa_list)

        retrieved_chunks: List[RetrievedChunk] = []
        context_sections: List[str] = []

        for doc_type, queries in query_plan.items():
            hits = self.retriever.retrieve_by_document_types(
                queries=queries,
                document_types=[doc_type],
                k_per_query=3,
            )
            retrieved_chunks.extend(hits)
            formatted = self.retriever.format_chunks(hits)
            context_sections.append(
                f"## {doc_type} EXCERPTS\n{formatted or 'No excerpts retrieved.'}"
            )

        system_instruction = (
            "You are a senior public procurement legal & technical tender drafter. "
            "Draft a complete, production-ready Tender Document Template in clean Markdown.\n\n"
            "Rules:\n"
            "1. Ground all procedural rules, financial/EMD requirements, eligibility rules, "
            "and contract clauses strictly in the provided Procurement Manual and GCC excerpts.\n"
            "2. Follow the structural conventions of the provided Reference Tender Template excerpts.\n"
            "3. Incorporate every detail provided in the User Interview Answers.\n"
            "4. If an answer is marked **NA (Not Applicable)**, explicitly state `Not Applicable (N/A)` "
            "(or note that the clause is not applicable) and do NOT put a `[TO BE FILLED]` placeholder for it.\n"
            "5. If an answer is marked **Put in later**, insert an explicit placeholder like "
            "`[TO BE FILLED: <specific detail>]` instead of inventing numbers or dates.\n"
            "6. Cite the relevant source document/clause/page inline where rules are applied "
            "(e.g., `[Ref: GCC Clause ..., Page ...]` or `[Ref: Procurement Manual, Page ...]`).\n"
            "7. Include these sections tailored to the requested work:\n"
            "   - Section 1: Notice Inviting Tender (NIT) & Key Tender Summary Table\n"
            "   - Section 2: Instructions to Bidders (ITB) & Tendering Procedure\n"
            "   - Section 3: Eligibility & Qualification Criteria (Technical & Financial)\n"
            "   - Section 4: Scope of Work & Technical Specifications\n"
            "   - Section 5: General Conditions of Contract (GCC) Applicable Clauses Summary\n"
            "   - Section 6: Special Conditions of Contract (SCC) (timelines, SLA/warranty, penalties, payment)\n"
            "   - Section 7: Schedule of Quantities / Price Schedule (BOQ Template Table)\n"
            "   - Section 8: Standard Bid Forms & Annexures Checklist"
        )

        prompt = (
            f"### Requested Tender\n{tender_request.strip()}\n\n"
            f"### User Interview Answers\n{self._format_qa_section(qa_list)}\n\n"
            "### Retrieved Knowledge Base Context\n"
            + "\n\n".join(context_sections)
            + "\n\nGenerate the complete Tender Template now."
        )

        logger.info("Drafting tender template with Gemini...")
        markdown_output = self.llm.generate(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=0.2,
        )

        return TenderDraftResult(
            title=f"Tender Template - {tender_request.strip()[:80]}",
            markdown_content=markdown_output,
            sources_used=self._extract_source_metadata(retrieved_chunks),
        )
