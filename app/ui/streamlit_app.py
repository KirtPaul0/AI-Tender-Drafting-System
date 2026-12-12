"""
Streamlit Frontend for AI Tender Drafting System
================================================

Run via:
    streamlit run app/ui/streamlit_app.py
or:
    python main.py
"""

from pathlib import Path
import sys

# Ensure project root is on sys.path when invoked directly by `streamlit run`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.config.settings import settings
from app.drafting.tender_drafter import TenderDraftResult, TenderDrafter
from app.export.document_exporter import (
    export_markdown_to_docx_bytes,
    export_markdown_to_pdf_bytes,
)
from app.interview.interview_manager import InterviewManager, InterviewSession
from app.retrieval.retriever import Retriever
from app.vectordb.chroma_db import ChromaVectorDB
from app.vectordb.indexer import ensure_knowledge_indexed


st.set_page_config(
    page_title="AI Tender Drafting System",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_core_services():
    db = ChromaVectorDB()
    retriever = Retriever(vector_db=db)
    return db, retriever


def init_session_state():
    defaults = {
        "step": 1,
        "tender_request": "",
        "interview_session": None,
        "draft_result": None,
        "edited_markdown": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def reset_workflow():
    st.session_state["step"] = 1
    st.session_state["tender_request"] = ""
    st.session_state["interview_session"] = None
    st.session_state["draft_result"] = None
    st.session_state["edited_markdown"] = ""


def render_sidebar(db: ChromaVectorDB):
    with st.sidebar:
        st.title("AI Tender Drafting")
        st.caption(f"v{settings.APP_VERSION} • Gemini-Powered RAG")

        st.divider()
        st.subheader("Configuration")
        if settings.GEMINI_API_KEY.strip():
            st.success(f"Gemini API Key: Set (`{settings.GEMINI_MODEL}`)")
        else:
            st.error("GEMINI_API_KEY not set in `.env`.")

        st.caption(f"Embeddings: `{settings.EMBEDDING_MODEL}`")

        st.divider()
        st.subheader("Knowledge Base")
        stats = db.get_collection_stats()
        st.metric("Indexed Chunks", stats["total_chunks"])
        if stats["by_document_type"]:
            for dtype, count in sorted(stats["by_document_type"].items()):
                st.caption(f"• **{dtype}**: {count} chunks")

        if st.button("Re-index Knowledge Base", use_container_width=True):
            with st.spinner("Indexing GCC, Procurement Manual & Template PDFs..."):
                ensure_knowledge_indexed(vector_db=db, force_reindex=True)
            st.success("Knowledge base re-indexed!")
            st.rerun()

        st.divider()
        st.subheader("Workflow")
        step = st.session_state["step"]
        labels = [
            "1. Describe Tender",
            "2. GCC & Procurement Interview",
            "3. Tender Template & Export",
        ]
        for idx, label in enumerate(labels, start=1):
            if idx < step:
                st.markdown(f"✅ {label}")
            elif idx == step:
                st.markdown(f"👉 **{label}**")
            else:
                st.markdown(f"⬜ {label}")

        st.divider()
        if st.button("Start New Tender", use_container_width=True):
            reset_workflow()
            st.rerun()


def render_step_1(db: ChromaVectorDB, retriever: Retriever):
    st.header("Step 1: Describe the Tender You Want to Draft")
    st.write(
        "Enter your tender requirement. The system will first inspect the **GCC** and "
        "**DMRC Procurement Manual** to ask strictly grounded clarification questions "
        "before drafting the template."
    )

    examples = [
        "Installation of CCTVs in Rithala Metro Station",
        "Annual Maintenance Contract (AMC) for Escalators at Metro Stations",
        "Supply, Installation, Testing and Commissioning of LED Signages for Metro Corridor",
    ]
    st.caption("Quick examples:")
    cols = st.columns(len(examples))
    for col, example in zip(cols, examples):
        if col.button(example, use_container_width=True):
            st.session_state["tender_request"] = example
            st.rerun()

    tender_input = st.text_area(
        "Tender Description",
        value=st.session_state["tender_request"],
        height=120,
        placeholder="e.g., Create a tender template for installation of CCTVs in Rithala Metro Station...",
    )
    st.session_state["tender_request"] = tender_input

    col1, col2 = st.columns([1, 3])
    with col1:
        start_btn = st.button(
            "Start Grounded Interview →",
            type="primary",
            use_container_width=True,
        )

    if start_btn:
        if not tender_input.strip():
            st.warning("Please enter a tender description first.")
            return
        if not settings.GEMINI_API_KEY.strip():
            st.error("Please add your `GEMINI_API_KEY` to `.env` first.")
            return

        try:
            with st.spinner("Ensuring GCC & Procurement Manual are indexed..."):
                ensure_knowledge_indexed(vector_db=db)

            with st.spinner("Reading GCC & Procurement Manual to prepare grounded questions..."):
                manager = InterviewManager(retriever=retriever)
                session = manager.start_interview(tender_input.strip())

            st.session_state["interview_session"] = session
            st.session_state["step"] = 2
            st.rerun()
        except Exception as exc:
            st.error(f"Could not start interview: {exc}")


def _set_quick_answer(question_id: str, value: str, session: InterviewSession):
    st.session_state[f"input_{question_id}"] = value
    session.set_answer(question_id, value)


def render_step_2(retriever: Retriever):
    session: InterviewSession = st.session_state["interview_session"]
    if session is None:
        st.session_state["step"] = 1
        st.rerun()
        return

    st.header("Step 2: GCC & Procurement Manual Interview")
    st.info(
        f"**Tender Request:** {session.tender_request}\n\n"
        "Every question below is derived directly from retrieved clauses in the "
        "**GCC** and **Procurement Manual**.\n\n"
        "**All questions require an answer before generating the template:**\n"
        "- Enter your project details if known.\n"
        "- Type **`NA`** if the item does not apply (it will be marked **Not Applicable / N/A** in the tender).\n"
        "- Type **`Put in later`** if you want to fill it in later (it will insert a **`[TO BE FILLED: ...]`** placeholder)."
    )

    for q in session.questions:
        existing = session.answers.get(q.id, "")
        status_label = "Answered" if existing.strip() else "Required"
        with st.container(border=True):
            st.markdown(f"**{q.id.upper()}. {q.question}**  `{status_label}`")
            st.caption(f"Why needed: {q.why_needed}")

            placeholder = (
                f"{q.suggested_placeholder} (or type 'NA' / 'Put in later')"
                if q.suggested_placeholder
                else "Enter details, 'NA', or 'Put in later'"
            )
            input_col, na_col, later_col = st.columns([6, 1, 1.3])
            with input_col:
                ans = st.text_input(
                    label=f"Answer for {q.id}",
                    value=existing,
                    placeholder=placeholder,
                    key=f"input_{q.id}",
                    label_visibility="collapsed",
                )
            with na_col:
                st.button(
                    "NA",
                    key=f"btn_na_{q.id}",
                    use_container_width=True,
                    help="Mark as Not Applicable (NA)",
                    on_click=_set_quick_answer,
                    args=(q.id, "NA", session),
                )
            with later_col:
                st.button(
                    "Put in later",
                    key=f"btn_later_{q.id}",
                    use_container_width=True,
                    help="Insert a [TO BE FILLED] placeholder in the tender",
                    on_click=_set_quick_answer,
                    args=(q.id, "Put in later", session),
                )
            session.set_answer(q.id, ans)

            with st.expander(
                f"Grounded in {q.source_document} • {q.source_file} (Page {q.page}) • {q.clause_or_section}"
            ):
                st.markdown(f"> {q.evidence_quote}")

    unanswered = session.get_unanswered_ids()
    if unanswered:
        st.caption(
            f"Remaining unanswered: {', '.join(q_id.upper() for q_id in unanswered)}"
        )

    col_back, col_follow, col_draft = st.columns([1, 1.5, 1.5])

    with col_back:
        if st.button("← Back", use_container_width=True):
            st.session_state["step"] = 1
            st.rerun()

    with col_follow:
        if st.button("Check for Follow-up Questions", use_container_width=True):
            if unanswered:
                st.error(
                    "Please answer all questions first (use 'NA' or 'Put in later' if unsure). "
                    f"Missing: {', '.join(q_id.upper() for q_id in unanswered)}"
                )
                return
            try:
                with st.spinner("Checking GCC & Procurement rules against your answers..."):
                    manager = InterviewManager(retriever=retriever)
                    added = manager.check_follow_ups(session)
                if added:
                    st.success(f"Added {len(added)} grounded follow-up question(s).")
                    st.rerun()
                else:
                    st.info("No additional follow-up questions triggered by your answers.")
            except Exception as exc:
                st.error(f"Follow-up check failed: {exc}")

    with col_draft:
        if st.button("Generate Tender Template →", type="primary", use_container_width=True):
            if unanswered:
                st.error(
                    "Every question requires an answer before generating the tender template. "
                    "Type 'NA' if not applicable or 'Put in later' to use a placeholder. "
                    f"Missing: {', '.join(q_id.upper() for q_id in unanswered)}"
                )
                return
            try:
                with st.spinner("Drafting Tender Template from GCC, Procurement Manual & MCA Template..."):
                    drafter = TenderDrafter(retriever=retriever)
                    result = drafter.draft_template(
                        tender_request=session.tender_request,
                        qa_pairs=session.get_qa_pairs(),
                    )
                st.session_state["draft_result"] = result
                st.session_state["edited_markdown"] = result.markdown_content
                st.session_state["step"] = 3
                st.rerun()
            except Exception as exc:
                st.error(f"Template generation failed: {exc}")


def render_step_3():
    result: TenderDraftResult = st.session_state["draft_result"]
    if result is None:
        st.session_state["step"] = 1
        st.rerun()
        return

    st.header("Step 3: Generated Tender Template")
    markdown_text = st.session_state.get("edited_markdown") or result.markdown_content

    dl_col1, dl_col2, dl_col3, back_col = st.columns([1, 1, 1, 1])
    with dl_col1:
        st.download_button(
            label="Download DOCX",
            data=export_markdown_to_docx_bytes(markdown_text),
            file_name="tender_template.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="Download PDF",
            data=export_markdown_to_pdf_bytes(markdown_text),
            file_name="tender_template.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with dl_col3:
        st.download_button(
            label="Download Markdown",
            data=markdown_text.encode("utf-8"),
            file_name="tender_template.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with back_col:
        if st.button("← Edit Interview Answers", use_container_width=True):
            st.session_state["step"] = 2
            st.rerun()

    tab_preview, tab_edit, tab_sources = st.tabs(
        ["Preview Template", "Edit Markdown", "Knowledge Sources Used"]
    )

    with tab_preview:
        st.markdown(markdown_text)

    with tab_edit:
        updated = st.text_area(
            "Customize Drafted Tender Markdown",
            value=markdown_text,
            height=600,
        )
        st.session_state["edited_markdown"] = updated

    with tab_sources:
        st.caption(
            f"Retrieved {len(result.sources_used)} reference chunks across GCC, "
            "Procurement Manual, and MCA Tender Template:"
        )
        for idx, src in enumerate(result.sources_used, start=1):
            label = (
                f"[{idx}] {src.get('document_type')} • {src.get('source')} "
                f"(Page {src.get('page')})"
            )
            if src.get("clause"):
                label += f" • Clause {src['clause']}"
            with st.expander(label):
                if src.get("section"):
                    st.caption(f"Section: {src['section']}")
                st.write(src.get("excerpt", ""))


def main():
    init_session_state()
    db, retriever = get_core_services()
    render_sidebar(db)

    step = st.session_state["step"]
    if step == 1:
        render_step_1(db, retriever)
    elif step == 2:
        render_step_2(retriever)
    else:
        render_step_3()


if __name__ == "__main__":
    main()
