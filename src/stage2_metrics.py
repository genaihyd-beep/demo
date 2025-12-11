import cv2
import numpy as np
from math import log10
from skimage.metrics import structural_similarity as ssim
import os
from typing import Dict, Any

# Optional BRISQUE (will fallback if not installed)
try:
    from pybrisque import BRISQUE
    _brisque_available = True
except Exception:
    _brisque_available = False


# ------------------------------------------------------------
# METRIC FUNCTIONS
# ------------------------------------------------------------

def compute_psnr(img1, img2):
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * log10(255.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    return float(ssim(g1, g2, data_range=255))


def compute_brisque(img):
    if not _brisque_available:
        return None
    try:
        b = BRISQUE()
        return float(b.score(img))
    except:
        return None


def sharpness(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def edge_density(img):
    edges = cv2.Canny(img, 100, 200)
    return float(np.mean(edges > 0))


def text_contrast(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(g.std())


def noise_estimation(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(g, (3, 3), 0)
    return float((g - blur).std())


# ------------------------------------------------------------
# COMPARE RAW VS PREPROCESSED PAGE
# ------------------------------------------------------------

def compare_page(raw_path, proc_path):
    raw = cv2.imread(raw_path)
    proc = cv2.imread(proc_path)

    if raw is None:
        return {"error": f"Missing RAW image: {raw_path}"}
    if proc is None:
        return {"error": f"Missing PRE image: {proc_path}"}

    # Resize raw → preprocessed size
    h, w = proc.shape[:2]
    raw_resized = cv2.resize(raw, (w, h))

    metrics = {
        "PSNR": round(compute_psnr(raw_resized, proc), 3),
        "SSIM": round(compute_ssim(raw_resized, proc), 3),

        "BRISQUE_raw": compute_brisque(raw_resized),
        "BRISQUE_proc": compute_brisque(proc),

        "Sharpness_raw": round(sharpness(raw_resized), 3),
        "Sharpness_proc": round(sharpness(proc), 3),

        "Edge_raw": round(edge_density(raw_resized), 3),
        "Edge_proc": round(edge_density(proc), 3),

        "Contrast_raw": round(text_contrast(raw_resized), 3),
        "Contrast_proc": round(text_contrast(proc), 3),

        "Noise_raw": round(noise_estimation(raw_resized), 3),
        "Noise_proc": round(noise_estimation(proc), 3),
    }

    return metrics


# ------------------------------------------------------------
# MAIN FUNCTION — RUN METRICS FOR ALL STAGE2 RESULTS
# ------------------------------------------------------------

def run_stage2_all_metrics(stage2_results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Input: stage2_results (same structure returned by your Stage 2 preprocessing)
    Output: metrics per file and per page
    """

    all_metrics = {}

    for fname, doc in stage2_results.items():
        file_metrics = {}
        pages = doc.get("pages", [])

        for page in pages:
            meta = page.get("meta", {})
            pnum = meta.get("page_number")
            page_type = meta.get("page_type")

            # Skip digital pages (no raw image)
            if page_type == "digital":
                continue

            raw_path = page.get("raw_image_path")
            proc_path = page.get("preprocessed_image_path")

            if not raw_path or not proc_path:
                continue

            metrics = compare_page(raw_path, proc_path)
            file_metrics[f"page_{pnum}"] = metrics

        all_metrics[fname] = file_metrics

    return all_metrics


# ------------------------------------------------------------
# SUMMARY METRICS ACROSS ALL PAGES (OPTIONAL)
# ------------------------------------------------------------

def summarize_metrics(all_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Aggregate metrics across pages → mean / min / max summary
    """

    summary = {}

    for fname, page_dict in all_metrics.items():
        psnr_vals, ssim_vals = [], []
        sharp_gain, contrast_gain = [], []
        noise_reduction = []

        for page, m in page_dict.items():
            if "error" in m:
                continue

            psnr_vals.append(m["PSNR"])
            ssim_vals.append(m["SSIM"])

            sharp_gain.append(m["Sharpness_proc"] - m["Sharpness_raw"])
            contrast_gain.append(m["Contrast_proc"] - m["Contrast_raw"])
            noise_reduction.append(m["Noise_raw"] - m["Noise_proc"])

        summary[fname] = {
            "Avg_PSNR": round(np.mean(psnr_vals), 3) if psnr_vals else None,
            "Avg_SSIM": round(np.mean(ssim_vals), 3) if ssim_vals else None,
            "Avg_Sharpness_Improvement": round(np.mean(sharp_gain), 3) if sharp_gain else None,
            "Avg_Contrast_Improvement": round(np.mean(contrast_gain), 3) if contrast_gain else None,
            "Avg_Noise_Reduction": round(np.mean(noise_reduction), 3) if noise_reduction else None,
            "Pages_Evaluated": len(page_dict),
        }

    return summary



'''import os
import cv2
import numpy as np
from math import log10
from skimage.metrics import structural_similarity as ssim

# BRISQUE (no-reference IQA) is optional. Wrap import so module still
# loads when pybrisque is not installed.
try:
    from pybrisque import BRISQUE
    _HAS_BRISQUE = True
except Exception:
    BRISQUE = None
    _HAS_BRISQUE = False


# ------------------------------------------------------------
# Metric Functions (NO OCR)
# ------------------------------------------------------------

def compute_psnr(img1, img2):
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * log10(255.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    return float(ssim(g1, g2, data_range=g2.max() - g2.min()))


def compute_brisque(img):
    """Compute BRISQUE score (lower is better)."""
    if not _HAS_BRISQUE:
        # pybrisque not installed in this environment
        return None
    try:
        b = BRISQUE()
        return float(b.score(img))
    except Exception:
        return None


def sharpness(img):
    """Variance of Laplacian (higher = sharper)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def edge_density(img):
    """Percentage of edge pixels detected."""
    edges = cv2.Canny(img, 100, 200)
    return float(np.mean(edges > 0))


def text_contrast(img):
    """Std deviation of grayscale image (higher = better contrast)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(gray.std())


def noise_estimation(img):
    """Estimate noise by subtracting Gaussian blur."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    return float((gray - blur).std())


# ------------------------------------------------------------
# Compare Raw vs Preprocessed (Page-level)
# ------------------------------------------------------------

def compare_page(raw_path, proc_path):
    raw = cv2.imread(raw_path)
    proc = cv2.imread(proc_path)

    if raw is None or proc is None:
        return {"error": f"Missing raw={raw_path} or proc={proc_path}"}

    # Resize raw to match processed resolution
    H, W = proc.shape[:2]
    raw_resized = cv2.resize(raw, (W, H))

    metrics = {
        "PSNR": round(compute_psnr(raw_resized, proc), 3),
        "SSIM": round(compute_ssim(raw_resized, proc), 3),

        "BRISQUE_raw": compute_brisque(raw_resized),
        "BRISQUE_proc": compute_brisque(proc),

        "Sharpness_raw": round(sharpness(raw_resized), 3),
        "Sharpness_proc": round(sharpness(proc), 3),

        "Edge_raw": round(edge_density(raw_resized), 3),
        "Edge_proc": round(edge_density(proc), 3),

        "Contrast_raw": round(text_contrast(raw_resized), 3),
        "Contrast_proc": round(text_contrast(proc), 3),

        "Noise_raw": round(noise_estimation(raw_resized), 3),
        "Noise_proc": round(noise_estimation(proc), 3),
    }

    return metrics


# ------------------------------------------------------------
# Run Metrics for All Files
# ------------------------------------------------------------

def run_stage2_all_metrics(stage2_results,
                           raw_dir="outputs/raw_pages/",
                           pre_dir="outputs/preprocessed/"):
    """
    stage2_results → comes from stage2_preprocessing() for all PDFs
    This computes metrics for every non-digital page.
    """

    all_metrics = {}

    for fname, doc in stage2_results.items():
        file_metrics = {}

        for page in doc["pages"]:
            pnum = page["meta"]["page_number"]

            if page["meta"]["page_type"] == "digital":
                # Digital pages skip because preprocessing is only for scanned
                continue

            raw_path = page.get("raw_image_path")
            proc_path = page.get("preprocessed_image_path")

            if not raw_path or not proc_path:
                continue  # Stage 2 did not produce images

            page_key = f"page_{pnum}"
            file_metrics[page_key] = compare_page(raw_path, proc_path)

        all_metrics[fname] = file_metrics

    return all_metrics
'''


'''import cv2
import numpy as np
import os
from math import log10
from skimage.metrics import structural_similarity as ssim
from pybrisque import BRISQUE


# ------------------------------------------------------------
# Metric Functions (No OCR)
# ------------------------------------------------------------
def compute_psnr(img1, img2):
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * log10(255.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    return float(ssim(g1, g2, data_range=g2.max() - g2.min()))


def compute_brisque(img):
    try:
        b = BRISQUE()
        return float(b.score(img))
    except:
        return None


def sharpness(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def edge_density(img):
    edges = cv2.Canny(img, 100, 200)
    return float(np.mean(edges > 0))


def text_contrast(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(gray.std())


def noise_estimation(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    return float((gray - blur).std())


# ------------------------------------------------------------
# Compare Raw vs Preprocessed
# ------------------------------------------------------------
def compare_page(raw_path, proc_path):
    raw = cv2.imread(raw_path)
    proc = cv2.imread(proc_path)

    if raw is None or proc is None:
        return {"error": f"Missing: {raw_path} OR {proc_path}"}

    h, w = proc.shape[:2]
    raw_resized = cv2.resize(raw, (w, h))

    metrics = {
        "PSNR": round(compute_psnr(raw_resized, proc), 3),
        "SSIM": round(compute_ssim(raw_resized, proc), 3),
        "BRISQUE_raw": compute_brisque(raw_resized),
        "BRISQUE_proc": compute_brisque(proc),
        "Sharpness_raw": round(sharpness(raw_resized), 3),
        "Sharpness_proc": round(sharpness(proc), 3),
        "Edge_raw": round(edge_density(raw_resized), 3),
        "Edge_proc": round(edge_density(proc), 3),
        "Contrast_raw": round(text_contrast(raw_resized), 3),
        "Contrast_proc": round(text_contrast(proc), 3),
        "Noise_raw": round(noise_estimation(raw_resized), 3),
        "Noise_proc": round(noise_estimation(proc), 3),
    }

    return metrics


# ------------------------------------------------------------
# Run Metrics for All Files
# ------------------------------------------------------------
def run_stage2_all_metrics(stage2_results, raw_dir="outputs/raw_pages/", pre_dir="outputs/preprocessed/"):
    all_metrics = {}

    for fname, doc in stage2_results.items():
        file_metrics = {}

        for page in doc["pages"]:
            pnum = page["meta"]["page_number"]
            if page["meta"]["page_type"] == "digital":
                continue

            raw_path = page.get("raw_image_path")
            proc_path = page.get("preprocessed_image_path")

            if not raw_path or not proc_path:
                continue

            file_metrics[f"page_{pnum}"] = compare_page(raw_path, proc_path)

        all_metrics[fname] = file_metrics

    return all_metrics




'''