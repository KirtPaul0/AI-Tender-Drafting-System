"""
AI Tender Drafting System - Main Entrypoint
===========================================

Usage:
    python main.py           # Launch Streamlit web UI
    python main.py --index   # Index GCC, Procurement Manual, and MCA Template into ChromaDB
    python main.py --cli     # Run interactive terminal interview + tender drafting
"""

import argparse
from pathlib import Path
import subprocess
import sys

from app.config.settings import settings
from app.drafting.tender_drafter import TenderDrafter
from app.export.document_exporter import export_markdown_to_docx_bytes
from app.interview.interview_manager import InterviewManager
from app.retrieval.retriever import Retriever
from app.vectordb.chroma_db import ChromaVectorDB
from app.vectordb.indexer import ensure_knowledge_indexed


def run_cli():
    print("=" * 70)
    print(f"{settings.APP_NAME} (v{settings.APP_VERSION})")
    print("=" * 70)

    db = ChromaVectorDB()
    ensure_knowledge_indexed(vector_db=db)
    retriever = Retriever(vector_db=db)

    tender_request = input("\nDescribe the tender template you want to create:\n> ").strip()
    if not tender_request:
        print("No tender description entered. Exiting.")
        return

    print("\nAnalyzing GCC & Procurement Manual to prepare grounded questions...")
    manager = InterviewManager(retriever=retriever)
    session = manager.start_interview(tender_request)

    print(f"\nGenerated {len(session.questions)} grounded questions.")
    print(
        "Every question requires an answer. Type 'NA' if not applicable, "
        "or 'Put in later' to insert a [TO BE FILLED] placeholder.\n"
    )
    for q in session.questions:
        print(f"[{q.id}] {q.question}")
        print(f"     Source : {q.source_document} ({q.source_file}, p.{q.page}, {q.clause_or_section})")
        print(f"     Basis  : \"{q.evidence_quote}\"")
        if q.suggested_placeholder:
            print(f"     Hint   : {q.suggested_placeholder}")
        while True:
            ans = input("     Answer (required; or 'NA' / 'Put in later') : ").strip()
            if ans:
                break
            print("     -> Answer cannot be empty. Enter details, 'NA', or 'Put in later'.")
        session.set_answer(q.id, ans)
        print()

    print("Drafting tender template using Gemini + RAG...")
    drafter = TenderDrafter(retriever=retriever)
    result = drafter.draft_template(
        tender_request=session.tender_request,
        qa_pairs=session.get_qa_pairs(),
    )

    out_dir = Path(settings.GENERATED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "tender_template.md"
    docx_path = out_dir / "tender_template.docx"

    md_path.write_text(result.markdown_content, encoding="utf-8")
    docx_path.write_bytes(export_markdown_to_docx_bytes(result.markdown_content))

    print("\nTender template generated successfully!")
    print(f"- Markdown: {md_path}")
    print(f"- DOCX    : {docx_path}")


def launch_streamlit():
    ui_path = Path(__file__).resolve().parent / "app" / "ui" / "streamlit_app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(ui_path)]
    raise SystemExit(subprocess.call(cmd))


def main():
    parser = argparse.ArgumentParser(description="AI Tender Drafting System")
    parser.add_argument(
        "--index",
        action="store_true",
        help="Index (or re-index) knowledge PDFs into ChromaDB and exit.",
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Force clear and rebuild ChromaDB index (use with --index).",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run interactive terminal interview & drafting mode.",
    )
    args = parser.parse_args()

    if args.index:
        stats = ensure_knowledge_indexed(force_reindex=args.force_reindex)
        print("Knowledge base stats:", stats)
        return

    if args.cli:
        run_cli()
        return

    launch_streamlit()


if __name__ == "__main__":
    main()
