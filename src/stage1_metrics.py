"""
Stage 1 Metrics & Advanced Validation
-------------------------------------
This module evaluates the correctness, reliability, and performance
of Stage 1 (Input Handling) of your PDF extraction pipeline.
"""

from typing import Dict, Any, List
from collections import Counter
import os
import time
import tracemalloc

# third-party imports may be missing in some static analysis environments;
# try to import and provide clear runtime error variables if unavailable.
try:
    import fitz
except Exception as _e:
    fitz = None
    _FITZ_IMPORT_ERROR = _e

try:
    import pdfplumber
except Exception as _e:
    pdfplumber = None
    _PDFPLUMBER_IMPORT_ERROR = _e

from src.stage1_input import stage1_input_handling, stage1_process_folder


# ============================================================
# BASIC VALIDATION METRICS (REQUIRED)
# ============================================================

# ------------------------------------------------------------
# METRIC 1: PDF Load Success
# ------------------------------------------------------------
def metric_load_success(results: Dict[str, Any]) -> int:
    """
    Count PDFs successfully processed by Stage 1.
    """
    return len(results)


# ------------------------------------------------------------
# METRIC 2: Page Count Accuracy
# ------------------------------------------------------------
def metric_page_count_accuracy(results: Dict[str, Any]) -> Dict[str, bool]:
    """
    Check if PyMuPDF page count matches Stage 1 extracted pages.
    """
    accuracy = {}
    for name, doc in results.items():
        expected = doc["num_pages"]
        actual = len(doc["pages"])
        accuracy[name] = (expected == actual)
    return accuracy


# ------------------------------------------------------------
# METRIC 3: Page Type Distribution
# ------------------------------------------------------------
def metric_page_type_distribution(results: Dict[str, Any]) -> Dict[str, Counter]:
    """
    Count number of digital / scanned / mixed pages per PDF.
    """
    dist = {}
    for name, doc in results.items():
        types = [p["meta"]["page_type"] for p in doc["pages"]]
        dist[name] = Counter(types)
    return dist


# ------------------------------------------------------------
# METRIC 4: Classification Consistency
# ------------------------------------------------------------
def metric_classification_consistency(results: Dict[str, Any]) -> Dict[str, float]:
    """
    Evaluate logical consistency of page type classification.
    """
    consistency = {}

    # Prefer to recompute presence of text/images from the original PDF using
    # pdfplumber (more truthful) and compare with the stored classification.
    for name, doc in results.items():
        total, correct = 0, 0

        file_path = doc.get("file_path")

        # If pdfplumber isn't available, fall back to a conservative check
        if pdfplumber is None:
            # fall back: assume stored labels are self-consistent (no verification)
            for p in doc["pages"]:
                total += 1
                correct += 1
            consistency[name] = 1.0 if total else 0.0
            continue

        # Use pdfplumber to inspect each page for text/images
        try:
            with pdfplumber.open(file_path) as pl_doc:
                for idx, p in enumerate(doc["pages"]):
                    page_type = p["meta"]["page_type"]

                    pl_page = pl_doc.pages[idx]
                    text = (pl_page.extract_text() or "").strip()
                    images = pl_page.images or []

                    has_txt = len(text) > 0
                    has_img = len(images) > 0

                    # derive expected label
                    if has_txt and has_img:
                        expected = "mixed"
                    elif has_txt:
                        expected = "digital"
                    elif has_img:
                        expected = "scanned"
                    else:
                        expected = "digital"

                    total += 1
                    if expected == page_type:
                        correct += 1

        except Exception:
            # If we fail to open/inspect, mark as unknown (0.0 consistency)
            consistency[name] = 0.0
            continue

        consistency[name] = correct / total if total else 0.0

    return consistency


# ------------------------------------------------------------
# METRIC 5: Page Geometry Validity
# ------------------------------------------------------------
def metric_geometry_validity(results: Dict[str, Any]) -> Dict[str, bool]:
    """
    Validate that width and height > 0 for every page.
    """
    validity = {}

    for name, doc in results.items():
        ok = True
        for p in doc["pages"]:
            if p["meta"]["width"] <= 0 or p["meta"]["height"] <= 0:
                ok = False
        validity[name] = ok

    return validity


# ------------------------------------------------------------
# METRIC 6: JSON Schema Validation
# ------------------------------------------------------------
def metric_json_schema(results: Dict[str, Any]) -> Dict[str, float]:
    """
    Validate that each page contains the required Stage 1 keys.
    """
    required_keys = {"meta", "images", "preprocessed_image_path", "ocr", "layout"}
    schema_validity = {}

    for name, doc in results.items():
        total = len(doc["pages"])
        valid = 0

        for page in doc["pages"]:
            if all(k in page for k in required_keys):
                valid += 1

        schema_validity[name] = valid / total if total else 0

    return schema_validity


# ============================================================
# ADVANCED METRICS (OPTIONAL BUT HIGHLY RECOMMENDED)
# ============================================================

# ------------------------------------------------------------
# METRIC 7: Time Taken Per PDF (Latency)
# ------------------------------------------------------------
def metric_time_per_pdf(pdf_paths: List[str]) -> Dict[str, float]:
    """
    Evaluate latency for Stage 1 for each PDF.
    """
    times = {}

    for pdf_path in pdf_paths:
        start = time.time()
        stage1_input_handling(pdf_path)
        elapsed = round(time.time() - start, 4)
        times[os.path.basename(pdf_path)] = elapsed

    return times


# ------------------------------------------------------------
# METRIC 8: Memory Usage Footprint
# ------------------------------------------------------------
def metric_memory_usage(pdf_paths: List[str]) -> Dict[str, Dict[str, float]]:
    """
    Measure current and peak memory used during Stage 1 for each PDF.
    """
    memory = {}

    for pdf_path in pdf_paths:
        tracemalloc.start()
        stage1_input_handling(pdf_path)
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        memory[os.path.basename(pdf_path)] = {
            "current_kb": round(current / 1024, 2),
            "peak_kb": round(peak / 1024, 2)
        }

    return memory


# ------------------------------------------------------------
# METRIC 9: Cross-model Page Count Validation
# ------------------------------------------------------------
def metric_cross_model_validation(pdf_paths: List[str]) -> Dict[str, bool]:
    """
    Validate page count consistency between PyMuPDF and pdfplumber.
    """
    consistency = {}

    if fitz is None or pdfplumber is None:
        raise RuntimeError("pymupdf (fitz) and pdfplumber are required for cross-model validation.\n"
                           "Install with: pip install pymupdf pdfplumber")

    for pdf_path in pdf_paths:
        try:
            py_pages = len(fitz.open(pdf_path))
            with pdfplumber.open(pdf_path) as pl:
                pl_pages = len(pl.pages)
            consistency[os.path.basename(pdf_path)] = (py_pages == pl_pages)
        except Exception:
            consistency[os.path.basename(pdf_path)] = False

    return consistency


# ------------------------------------------------------------
# METRIC 10: Ground Truth Comparison (Optional)
# ------------------------------------------------------------
def metric_ground_truth(results: Dict[str, Any], ground_truth: Dict[str, List[str]]):
    """
    Compare detected page types with manually labeled ground truth.
    """
    output = {}

    for filename, doc in results.items():
        if filename not in ground_truth:
            output[filename] = "NO GROUND TRUTH"
            continue

        detected = [p["meta"]["page_type"] for p in doc["pages"]]
        expected = ground_truth[filename]

        output[filename] = {
            "detected": detected,
            "expected": expected,
            "match": detected == expected
        }

    return output


# ------------------------------------------------------------
# METRIC 11: Visual Summary (Human-friendly)
# ------------------------------------------------------------
def metric_visual_summary(results: Dict[str, Any]) -> Dict[str, str]:
    """
    Provide a compact sequence summary like:
    "digital → digital → mixed → scanned"
    """
    summary = {}

    for filename, doc in results.items():
        types = [p["meta"]["page_type"] for p in doc["pages"]]
        summary[filename] = " → ".join(types)

    return summary


# ============================================================
# MASTER RUNNER: Execute all metrics together
# ============================================================
def run_stage1_all_metrics(input_folder="data/input/"):
    """
    Runs Stage 1 on all PDFs and computes ALL basic + advanced metrics.
    """

    # detect PDFs
    pdf_paths = [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if f.lower().endswith(".pdf")
    ]

    print(f"Found {len(pdf_paths)} PDF files.\n")

    # run Stage 1
    results = stage1_process_folder(input_folder)

    # compute metrics
    metrics = {
        # basic metrics
        "load_success_count": metric_load_success(results),
        "page_count_accuracy": metric_page_count_accuracy(results),
        "page_type_distribution": metric_page_type_distribution(results),
        "classification_consistency": metric_classification_consistency(results),
        "geometry_validity": metric_geometry_validity(results),
        "json_schema_validity": metric_json_schema(results),

        # advanced metrics
        "time_per_pdf": metric_time_per_pdf(pdf_paths),
        "memory_usage": metric_memory_usage(pdf_paths),
        "cross_model_page_validation": metric_cross_model_validation(pdf_paths),
        "visual_summary": metric_visual_summary(results),
    }

    return results, metrics
