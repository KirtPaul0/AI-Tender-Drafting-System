"""
End-to-end verification test for:
1. ChromaDB retrieval across GCC, Procurement Manual, and Template docs
2. Grounded InterviewManager (questions strictly cited from GCC / Procurement Manual)
3. TenderDrafter + DOCX / PDF export
"""

from app.drafting.tender_drafter import TenderDrafter
from app.export.document_exporter import (
    export_markdown_to_docx_bytes,
    export_markdown_to_pdf_bytes,
)
from app.interview.interview_manager import InterviewManager
from app.retrieval.retriever import Retriever
from app.vectordb.indexer import ensure_knowledge_indexed


def main():
    print("=" * 70)
    print("1. VERIFYING KNOWLEDGE BASE INDEX")
    print("=" * 70)
    stats = ensure_knowledge_indexed()
    print("Stats:", stats)
    assert stats["total_chunks"] > 0, "ChromaDB index is empty!"
    assert "GCC" in stats["by_document_type"], "GCC chunks missing!"
    assert "PROCUREMENT_MANUAL" in stats["by_document_type"], "Procurement chunks missing!"
    assert "TENDER_TEMPLATE" in stats["by_document_type"], "Template chunks missing!"

    retriever = Retriever()
    gcc_hits = retriever.retrieve(
        "performance security defect liability period",
        k=2,
        document_types=["GCC"],
    )
    assert gcc_hits and all(h.metadata.get("document_type") == "GCC" for h in gcc_hits)
    print(f"GCC filtered retrieval OK ({len(gcc_hits)} hits)")

    print("\n" + "=" * 70)
    print("2. TESTING GROUNDED INTERVIEW MANAGER")
    print("=" * 70)
    tender_request = "Create a tender template for installation of CCTVs in Rithala Metro Station"
    manager = InterviewManager(retriever=retriever)
    session = manager.start_interview(tender_request, max_questions=6)

    print(f"Generated {len(session.questions)} grounded questions:")
    assert len(session.questions) > 0, "No interview questions generated!"

    for q in session.questions:
        assert q.source_document in ("GCC", "PROCUREMENT_MANUAL"), f"Invalid source: {q.source_document}"
        assert q.clause_or_section.strip(), f"Missing clause/section for {q.id}"
        assert q.evidence_quote.strip(), f"Missing evidence_quote for {q.id}"
        print(f"  [{q.id}] {q.question}")
        print(f"       -> {q.source_document} | {q.source_file} (p.{q.page}) | {q.clause_or_section}")
        print(f"       -> Quote: {q.evidence_quote[:110]}...")

    # Verify all questions are required and support NA / Put in later
    assert not session.is_complete(), "Expected incomplete session before answering!"
    sample_answers = [
        "Rs. 48 Lakhs excluding GST",
        "Rithala Metro Station: Platform 1 & 2, Concourse Area, AFC Gates, and Entry/Exit Gates (32 IP cameras total)",
        "120 days from Letter of Acceptance (LOA), plus 24 months defect liability / warranty",
        "NA",
        "Put in later",
    ]
    for idx, q in enumerate(session.questions):
        assert q.required is True, f"Expected {q.id} to be required!"
        if idx < len(sample_answers):
            session.set_answer(q.id, sample_answers[idx])
        else:
            session.set_answer(q.id, "Put in later")

    assert session.is_complete(), f"Expected complete session, missing: {session.get_unanswered_ids()}"
    qa_pairs = session.get_qa_pairs()
    modes = [p["answer_mode"] for p in qa_pairs]
    assert "na" in modes and "placeholder" in modes and "provided" in modes, f"Unexpected modes: {modes}"
    print("Answer modes verified:", modes)

    print("\n" + "=" * 70)
    print("3. TESTING TENDER DRAFTING & DOCX/PDF EXPORT")
    print("=" * 70)
    drafter = TenderDrafter(retriever=retriever)
    result = drafter.draft_template(
        tender_request=session.tender_request,
        qa_pairs=qa_pairs,
    )
    assert len(result.markdown_content) > 500, "Drafted tender template is unexpectedly short!"
    print(f"Drafted template length: {len(result.markdown_content)} chars")
    print(f"Reference chunks cited : {len(result.sources_used)}")
    print("Preview:\n" + result.markdown_content[:600] + "\n...")

    docx_bytes = export_markdown_to_docx_bytes(result.markdown_content)
    pdf_bytes = export_markdown_to_pdf_bytes(result.markdown_content)
    assert len(docx_bytes) > 1000, "DOCX output too small!"
    assert pdf_bytes.startswith(b"%PDF"), "Invalid PDF output!"
    print(f"DOCX export OK ({len(docx_bytes):,} bytes)")
    print(f"PDF  export OK ({len(pdf_bytes):,} bytes)")
    print("\nALL END-TO-END CHECKS PASSED!")


if __name__ == "__main__":
    main()
