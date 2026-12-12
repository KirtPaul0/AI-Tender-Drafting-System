# AI Tender Drafting System

A multi-document RAG (Retrieval-Augmented Generation) Tender Drafting Assistant powered by the **Google Gemini API**, **ChromaDB**, **SentenceTransformers** (`BAAI/bge-base-en-v1.5`), and **Streamlit**.

Given a tender requirement (for example, *"Installation of CCTVs in Rithala Metro Station"*), the system reads your General Conditions of Contract (**GCC**) and **Procurement Manual** documents, conducts a **clause-grounded interview**, and drafts a complete Tender Document Template modeled on your reference tender structure—ready to preview, edit, and export to **DOCX**, **PDF**, or **Markdown**.

---

## Key Features

- **Document Ingestion & OCR Caching (`app/ingestion/`, `app/utils/cache_manager.py`)**
  - Extracts text from digital PDFs using **PyMuPDF** with automatic **Tesseract OCR** fallback (`OCRLoader`) for scanned pages.
  - Caches extracted pages as JSON under `data/generated/ocr_cache/` so documents do not need re-OCR on subsequent runs.
- **Metadata-Enriched Chunking & Local Vector Search (`app/preprocessing/`, `app/metadata/`, `app/embeddings/`, `app/vectordb/`)**
  - Splits documents into overlapping chunks and tags each chunk with `document_type` (`GCC`, `PROCUREMENT_MANUAL`, `TENDER_TEMPLATE`), `knowledge_role`, `section`, and `clause`.
  - Generates normalized local embeddings with `BAAI/bge-base-en-v1.5` and stores them in persistent **ChromaDB** (`data/vector_db/`).
- **GCC & Procurement-Grounded Interview Manager (`app/interview/interview_manager.py`)**
  - Retrieves excerpts strictly from `GCC` and `PROCUREMENT_MANUAL` documents for the requested tender.
  - Generates structured clarification questions where every question includes its `source_document`, `source_file`, `page`, `clause_or_section`, and a verbatim `evidence_quote` verified against the retrieved text.
  - Requires an answer to every question before drafting:
    - Provide project details when known,
    - Reply **`NA`** if not applicable (kept as *Not Applicable / N/A* without placeholders), or
    - Reply **`Put in later`** to insert an explicit `[TO BE FILLED: ...]` placeholder.
  - Supports a second-pass follow-up check (`check_follow_ups`) when initial answers trigger additional GCC/Procurement conditions.
- **Gemini-Powered Tender Template Drafting (`app/drafting/tender_drafter.py`, `app/llm/gemini_client.py`)**
  - Uses `google-genai` (default `gemini-4-hydrogen`) over retrieved `PROCUREMENT_MANUAL`, `GCC`, and `TENDER_TEMPLATE` excerpts plus interview answers to draft an 8-section Tender Template with inline source references.
- **Streamlit Web UI & Multi-Format Export (`app/ui/streamlit_app.py`, `app/export/document_exporter.py`)**
  - 3-step guided workflow: **Describe Tender → GCC & Procurement Interview → Preview / Edit / Download**.
  - One-click export to **DOCX** (`.docx`), **PDF** (`.pdf`), and **Markdown** (`.md`), plus a source-clause inspection tab.

---

## Project Structure

```text
AI-Tender-Drafting-System-main/
├── main.py                        # Launcher (Streamlit UI, CLI mode, and indexer)
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── test_config.py                 # Configuration smoke test
├── test_pipeline.py               # End-to-end interview, drafting & export test
├── app/
│   ├── config/settings.py         # Pydantic settings (.env loader)
│   ├── ingestion/                 # PDF, OCR, DOCX, TXT loaders
│   ├── preprocessing/             # Recursive text chunker
│   ├── metadata/                  # Document type, section & clause metadata extractor
│   ├── embeddings/                # SentenceTransformer (BAAI/bge-base-en-v1.5) embedder
│   ├── vectordb/                  # ChromaDB wrapper & knowledge base indexer
│   ├── retrieval/                 # Metadata-filtered RAG retriever & formatter
│   ├── llm/                       # Google Gemini API client (google-genai)
│   ├── interview/                 # Grounded InterviewManager & InterviewSession
│   ├── drafting/                  # TenderDrafter template generator
│   ├── export/                    # Markdown -> DOCX / PDF exporters
│   ├── ui/                        # Streamlit web application
│   └── utils/                     # OCR cache manager & centralized logger
└── data/                          # Local only (ignored in .gitignore)
    ├── knowledge/
    │   ├── gcc/                   # GCC PDF(s)
    │   ├── procurement/           # Procurement Manual PDF(s)
    │   └── templates/             # Reference Tender Template PDF(s)
    ├── generated/                 # OCR cache & CLI outputs
    └── vector_db/                 # Persistent ChromaDB index
```

---

## Setup

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

*(Note: If you need OCR on uncached scanned PDFs, ensure Tesseract OCR and `pytesseract` are installed.)*

### 2. Configure Environment Variables
Copy `.env.example` to `.env` in the project root and set your free **Google AI Studio** API key from [Google AI Studio](https://aistudio.google.com/apikey):

```powershell
Copy-Item .env.example .env
```

Update `GEMINI_API_KEY` in `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-4-hydrogen
```

### 3. Add Knowledge Documents
Place your reference PDFs inside `data/knowledge/`:
- `data/knowledge/gcc/` — General Conditions of Contract (GCC) PDFs
- `data/knowledge/procurement/` — Procurement Manual PDFs
- `data/knowledge/templates/` — Reference Tender Template PDFs

### 4. Index the Knowledge Base (Optional — also auto-runs on first use)
```powershell
python main.py --index
```
Use `--force-reindex` to rebuild the ChromaDB collection from scratch:
```powershell
python main.py --index --force-reindex
```

---

## Usage

### Web UI (Recommended)
```powershell
python main.py
```
Then open the **Local URL** shown in the terminal (usually `http://localhost:8501`).

### Interactive Terminal Mode (CLI)
```powershell
python main.py --cli
```
Drafted `.md` and `.docx` outputs are saved under `data/generated/`.

---

## Verification

- Check configuration and `.env` loading:
  ```powershell
  python test_config.py
  ```
- Run the end-to-end RAG, grounded interview, tender drafting, and DOCX/PDF export test:
  ```powershell
  python test_pipeline.py
  ```
