"""
Document Exporter
=================

Converts generated Markdown tender templates into downloadable DOCX and PDF files.
"""

from io import BytesIO
import re
from xml.sax.saxutils import escape

from docx import Document as DocxDocument
from docx.shared import Pt
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _strip_markdown_inline(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"`(.+?)`", r"\1", text)
    return text


def export_markdown_to_docx_bytes(markdown_text: str) -> bytes:
    """
    Convert Markdown tender text into an in-memory `.docx` document.
    """
    doc = DocxDocument()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    lines = markdown_text.splitlines()
    table_buffer = []

    def flush_table():
        nonlocal table_buffer
        if not table_buffer:
            return
        rows = []
        for raw_row in table_buffer:
            cells = [c.strip() for c in raw_row.strip().strip("|").split("|")]
            if all(re.match(r"^:?-{2,}:?$", c) for c in cells if c):
                continue
            rows.append(cells)

        if rows:
            num_cols = max(len(r) for r in rows)
            table = doc.add_table(rows=len(rows), cols=num_cols)
            table.style = "Table Grid"
            for r_idx, row in enumerate(rows):
                for c_idx in range(num_cols):
                    val = _strip_markdown_inline(row[c_idx]) if c_idx < len(row) else ""
                    cell = table.cell(r_idx, c_idx)
                    cell.text = val
                    if r_idx == 0 and cell.paragraphs and cell.paragraphs[0].runs:
                        cell.paragraphs[0].runs[0].bold = True
            doc.add_paragraph()
        table_buffer = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and "|" in stripped[1:]:
            table_buffer.append(stripped)
            continue
        flush_table()

        if not stripped:
            continue
        if stripped.startswith("# "):
            doc.add_heading(_strip_markdown_inline(stripped[2:].strip()), level=1)
        elif stripped.startswith("## "):
            doc.add_heading(_strip_markdown_inline(stripped[3:].strip()), level=2)
        elif stripped.startswith("### "):
            doc.add_heading(_strip_markdown_inline(stripped[4:].strip()), level=3)
        elif stripped.startswith("#### "):
            doc.add_heading(_strip_markdown_inline(stripped[5:].strip()), level=4)
        elif stripped.startswith(("- ", "* ")):
            doc.add_paragraph(
                _strip_markdown_inline(stripped[2:].strip()),
                style="List Bullet",
            )
        elif re.match(r"^\d+\.\s+", stripped):
            item_text = re.sub(r"^\d+\.\s+", "", stripped)
            doc.add_paragraph(
                _strip_markdown_inline(item_text),
                style="List Number",
            )
        elif stripped in ("---", "***"):
            doc.add_paragraph("_" * 50)
        else:
            doc.add_paragraph(_strip_markdown_inline(stripped))

    flush_table()

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def export_markdown_to_pdf_bytes(markdown_text: str) -> bytes:
    """
    Convert Markdown tender text into an in-memory `.pdf` document.
    """
    buffer = BytesIO()
    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=48,
        rightMargin=48,
        topMargin=48,
        bottomMargin=48,
    )

    styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        "TenderBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        spaceAfter=6,
    )
    h1_style = ParagraphStyle("TenderH1", parent=styles["Heading1"], fontSize=15, spaceAfter=8)
    h2_style = ParagraphStyle("TenderH2", parent=styles["Heading2"], fontSize=13, spaceAfter=6)
    h3_style = ParagraphStyle("TenderH3", parent=styles["Heading3"], fontSize=11, spaceAfter=4)

    story = []
    for raw_line in markdown_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            story.append(Spacer(1, 4))
            continue

        clean = escape(_strip_markdown_inline(stripped))
        if stripped.startswith("# "):
            story.append(Paragraph(escape(_strip_markdown_inline(stripped[2:].strip())), h1_style))
        elif stripped.startswith("## "):
            story.append(Paragraph(escape(_strip_markdown_inline(stripped[3:].strip())), h2_style))
        elif stripped.startswith("### "):
            story.append(Paragraph(escape(_strip_markdown_inline(stripped[4:].strip())), h3_style))
        elif stripped.startswith("#### "):
            story.append(Paragraph(f"<b>{escape(_strip_markdown_inline(stripped[5:].strip()))}</b>", body_style))
        elif stripped.startswith(("- ", "* ")):
            story.append(Paragraph(f"&bull; {escape(_strip_markdown_inline(stripped[2:].strip()))}", body_style))
        else:
            story.append(Paragraph(clean, body_style))

    pdf.build(story)
    return buffer.getvalue()
