from typing import Dict, Any, List
import fitz  # PyMuPDF
import pdfplumber
import os
import json

from src.datatypes import PageMeta


# ---------------------------------------------------------------------------
#   SINGLE PAGE TYPE DETECTION
# ---------------------------------------------------------------------------
def detect_page_type(pdfplumber_page) -> str:
    """
    Detect PDF page type:
        digital  → has text layer, no significant images
        scanned  → no text layer, only images
        mixed    → has both text and images
    """
    text = pdfplumber_page.extract_text() or ""
    images = pdfplumber_page.images or []

    has_text = len(text.strip()) > 0
    has_images = len(images) > 0

    if has_text and has_images:
        return "mixed"
    elif has_text:
        return "digital"
    elif has_images:
        return "scanned"
    else:
        return "digital"  # fallback for blank pages


# ---------------------------------------------------------------------------
#   STAGE 1 — PROCESS ONE PDF
# ---------------------------------------------------------------------------
def stage1_input_handling(pdf_path: str) -> Dict[str, Any]:
    """
    Stage 1:
        - Load PDF
        - Detect type for each page
        - Extract width/height
        - Build central JSON structure for downstream stages
    """
    # If a folder path was provided, process the whole folder and return
    # a mapping of file names -> doc_state to support batch usage.
    if os.path.isdir(pdf_path):
        return stage1_process_folder(pdf_path)

    result: Dict[str, Any] = {
        "file_name": pdf_path.split("/")[-1],
        "file_path": pdf_path,
        "num_pages": 0,
        "pages": [],
    }

    with fitz.open(pdf_path) as doc, pdfplumber.open(pdf_path) as pl_doc:
        num_pages = len(doc)
        result["num_pages"] = num_pages

        for i in range(num_pages):
            page = doc.load_page(i)
            pl_page = pl_doc.pages[i]

            page_type = detect_page_type(pl_page)
            width, height = page.rect.width, page.rect.height

            # Metadata object
            meta = PageMeta(
                page_number=i,
                width=width,
                height=height,
                page_type=page_type,
            )

            # Page entry initialization
            page_entry = {
                "meta": meta.to_dict(),
                "images": [],
                "preprocessed_image_path": None,
                "ocr": {
                    "engines": {},
                    "fused_blocks": [],
                    "validation": {}
                },
                "layout": {
                    "blocks": []
                }
            }

            result["pages"].append(page_entry)

    return result


# ---------------------------------------------------------------------------
#   SAVE JSON
# ---------------------------------------------------------------------------
def save_stage1_json(doc_state: Dict[str, Any], output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(doc_state, f, indent=2, ensure_ascii=False)
    print(f"[SAVED] {output_path}")


# ---------------------------------------------------------------------------
#   BATCH PROCESS MULTIPLE PDF FILES
# ---------------------------------------------------------------------------
def stage1_batch(pdf_paths: List[str]) -> Dict[str, Any]:
    """
    Run Stage 1 on multiple PDF files.
    Returns {file_name: doc_state}
    """
    results = {}

    for pdf_path in pdf_paths:
        print(f"\n[STAGE 1] Processing: {pdf_path}")
        try:
            doc_state = stage1_input_handling(pdf_path)
            results[os.path.basename(pdf_path)] = doc_state
        except Exception as e:
            print(f"[ERROR] Could not process {pdf_path}: {e}")

    return results


# ---------------------------------------------------------------------------
#   PROCESS ENTIRE FOLDER OF PDFs
# ---------------------------------------------------------------------------
def stage1_process_folder(folder_path: str) -> Dict[str, Any]:
    """
    Run Stage 1 for every PDF inside the folder.
    """
    pdf_files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith(".pdf")
    ]

    print(f"Detected {len(pdf_files)} PDFs in folder: {folder_path}")
    return stage1_batch(pdf_files)


# ---------------------------------------------------------------------------
#   SUMMARY FOR ALL PDFs
# ---------------------------------------------------------------------------
def stage1_summary(results: Dict[str, Any]) -> Dict[str, Any]:
    summary = {}

    for filename, doc in results.items():
        page_types = [p["meta"]["page_type"] for p in doc["pages"]]
        unique_types = set(page_types)

        # Determine overall document type
        if unique_types == {"digital"}:
            doc_type = "digital"
        elif unique_types == {"scanned"}:
            doc_type = "scanned"
        else:
            doc_type = "mixed"

        summary[filename] = {
            "num_pages": doc["num_pages"],
            "page_types": page_types,
            "document_type": doc_type
        }

    return summary
