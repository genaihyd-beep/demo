import os
import json
import cv2
import numpy as np
import pytesseract
import logging
import re
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Tuple, Optional

# ---------------------------
# Optional deps
# ---------------------------
_PADDLE_AVAILABLE = False
_CHANDRA_AVAILABLE = False
_DEEPSEEK_SDK_AVAILABLE = False
_RAY_AVAILABLE = False

try:
    from paddleocr import PaddleOCR
    _PADDLE_AVAILABLE = True
except Exception:
    pass

try:
    # Chandra OCR: full-page semantic OCR
    from chandra.model import InferenceManager
    from chandra.model.schema import BatchInputItem
    from PIL import Image
    _CHANDRA_AVAILABLE = True
except Exception:
    pass

try:
    import deepseek_ocr
    _DEEPSEEK_SDK_AVAILABLE = True
except Exception:
    pass

try:
    import ray
    _RAY_AVAILABLE = True
except Exception:
    pass


# ---------------------------
# Logging
# ---------------------------
logger = logging.getLogger("stage3_ocr")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[STAGE3] %(levelname)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


# ---------------------------
# Tunable thresholds / weights
# ---------------------------
ENGINE_WEIGHTS = {
    "paddle": 1.0,
    "tesseract": 0.8,
}

LOW_CONFIDENCE_THRESHOLD = 0.65   # avg fused confidence below this → flag low_confidence
IOU_THRESH = 0.5                  # box clustering threshold


# ---------------------------
# Data structures
# ---------------------------
@dataclass
class OCRBox:
    text: str
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2)
    confidence: float
    engine: str


# ---------------------------
# Geometry helpers
# ---------------------------
def bbox_from_paddle(poly: List[List[float]]) -> Tuple[int, int, int, int]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0

    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union


# ---------------------------
# LANGUAGE / SCRIPT HEURISTIC (very lightweight)
# ---------------------------
def detect_script_heuristic(img: np.ndarray) -> str:
    """
    Very simple heuristic:
      - If the mean saturation is low, assume mostly printed English (Latin).
      - This is just a placeholder for plugging in a language/script detector.
    Returns: "latin" or "unknown".
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat_mean = hsv[:, :, 1].mean()
    if sat_mean < 40:
        return "latin"
    return "unknown"


# ---------------------------
# OCR ENGINE: PaddleOCR (geometry)
# ---------------------------
_paddle_engine: Optional["PaddleOCR"] = None


def get_paddle_engine() -> Optional["PaddleOCR"]:
    global _paddle_engine
    if not _PADDLE_AVAILABLE:
        return None
    if _paddle_engine is None:
        logger.info("Initializing PaddleOCR engine (en, det+rec)...")
        _paddle_engine = PaddleOCR(lang="en", use_angle_cls=True)
    return _paddle_engine


def run_paddle_ocr(image_path: str) -> List[OCRBox]:
    engine = get_paddle_engine()
    if engine is None:
        logger.warning("PaddleOCR not available, skipping.")
        return []

    result = engine.ocr(image_path)
    boxes: List[OCRBox] = []

    if not result:
        return boxes

    # Paddle returns: [ [ [poly, (text, score)], ... ] ]
    for line in result[0]:
        poly = line[0]
        (text, score) = line[1]
        bbox = bbox_from_paddle(poly)
        boxes.append(
            OCRBox(
                text=text.strip(),
                bbox=bbox,
                confidence=float(score),
                engine="paddle",
            )
        )
    return boxes


# ---------------------------
# OCR ENGINE: Tesseract (geometry)
# ---------------------------
def run_tesseract_ocr(image_path: str, psm: int = 6) -> List[OCRBox]:
    img = cv2.imread(image_path)
    if img is None:
        logger.warning(f"Tesseract: could not read image {image_path}")
        return []

    config = f"--psm {psm}"
    data = pytesseract.image_to_data(
        img,
        output_type=pytesseract.Output.DICT,
        config=config,
    )

    boxes: List[OCRBox] = []
    n = len(data["text"])
    for i in range(n):
        text = data["text"][i].strip()
        if not text:
            continue
        try:
            conf_raw = float(data["conf"][i])
        except Exception:
            conf_raw = -1.0
        if conf_raw <= 0:
            continue
        x, y, w, h = (
            data["left"][i],
            data["top"][i],
            data["width"][i],
            data["height"][i],
        )
        bbox = (int(x), int(y), int(x + w), int(y + h))
        boxes.append(
            OCRBox(
                text=text,
                bbox=bbox,
                confidence=min(max(conf_raw / 100.0, 0.0), 1.0),
                engine="tesseract",
            )
        )
    return boxes


# ---------------------------
# SEMANTIC ENGINE: Chandra (optional, full-page)
# ---------------------------
_chandra_manager: Optional["InferenceManager"] = None


def get_chandra_manager() -> Optional["InferenceManager"]:
    global _chandra_manager
    if not _CHANDRA_AVAILABLE:
        return None
    if _chandra_manager is None:
        method = os.getenv("CHANDRA_METHOD", "vllm")  # or "hf"
        logger.info(f"Initializing Chandra InferenceManager (method={method})...")
        _chandra_manager = InferenceManager(method=method)
    return _chandra_manager


def run_chandra_fullpage(image_path: str) -> Optional[str]:
    manager = get_chandra_manager()
    if manager is None:
        return None

    try:
        img = Image.open(image_path).convert("RGB")
        batch = [BatchInputItem(image=img, prompt_type="ocr_layout")]
        result = manager.generate(batch)[0]
        return result.markdown
    except Exception as e:
        logger.warning(f"Chandra full-page OCR failed on {image_path}: {e}")
        return None


# ---------------------------
# SEMANTIC ENGINE: DeepSeek OCR SDK (optional stub)
# ---------------------------
def run_deepseek_fullpage(image_path: str) -> Optional[str]:
    """
    Plug your DeepSeek OCR client here.

    Example (PSEUDO-CODE ONLY, you must adapt):

        client = deepseek_ocr.Client(
            base_url=os.getenv("DEEPSEEK_OCR_URL"),
            api_key=os.getenv("DEEPSEEK_OCR_API_KEY")
        )
        with open(image_path, "rb") as f:
            content = f.read()
        text = client.ocr_image(content)
        return text

    For now, this returns None to avoid breaking your pipeline if not configured.
    """
    if not _DEEPSEEK_SDK_AVAILABLE:
        return None

    try:
        # TODO: Implement your real call here.
        return None
    except Exception as e:
        logger.warning(f"DeepSeek OCR failed on {image_path}: {e}")
        return None


# ---------------------------
# LLM: GPT-OSS-20B semantic correction hook
# ---------------------------
def llm_semantic_correction(raw_text: str) -> str:
    """
    Hook for your GPT-OSS-20B deployment.

    Currently returns the input text unchanged, but you can:
      - Call your internal LLM HTTP endpoint here.
      - Use it to fix broken words, spacing, domain-specific field issues.

    Example PSEUDO-CODE:

        import requests
        resp = requests.post(LLM_URL, json={"prompt": raw_text, ...})
        return resp.json()["corrected_text"]
    """
    # Minimal clean-up just so it's not completely trivial.
    cleaned = re.sub(r"\s+", " ", raw_text).strip()
    return cleaned


# ---------------------------
# Fusion logic (geometry engines)
# ---------------------------
def fuse_blocks(all_blocks: List[OCRBox], iou_thresh: float = IOU_THRESH) -> List[OCRBox]:
    """
    IoU-based clustering + weighted confidence fusion.
    We only use engines that provide bounding boxes (Paddle + Tesseract).
    """
    clusters: List[List[OCRBox]] = []

    for box in all_blocks:
        placed = False
        for cluster in clusters:
            ref_box = cluster[0]
            if iou(ref_box.bbox, box.bbox) >= iou_thresh:
                cluster.append(box)
                placed = True
                break
        if not placed:
            clusters.append([box])

    fused: List[OCRBox] = []
    for cluster in clusters:
        if not cluster:
            continue

        total_w = 0.0
        agg_x1 = agg_y1 = agg_x2 = agg_y2 = 0.0
        candidate_texts: Dict[str, float] = {}

        for b in cluster:
            ew = ENGINE_WEIGHTS.get(b.engine, 0.5)
            w = ew * b.confidence
            total_w += w

            x1, y1, x2, y2 = b.bbox
            agg_x1 += w * x1
            agg_y1 += w * y1
            agg_x2 += w * x2
            agg_y2 += w * y2

            candidate_texts[b.text] = candidate_texts.get(b.text, 0.0) + w

        if total_w <= 1e-6:
            continue

        best_text = max(candidate_texts.items(), key=lambda kv: kv[1])[0]
        fused_bbox = (
            int(agg_x1 / total_w),
            int(agg_y1 / total_w),
            int(agg_x2 / total_w),
            int(agg_y2 / total_w),
        )
        fused_conf = min(total_w / len(cluster), 1.0)

        fused.append(
            OCRBox(
                text=best_text,
                bbox=fused_bbox,
                confidence=fused_conf,
                engine="fused",
            )
        )

    return fused


def compute_page_confidence(fused_blocks: List[OCRBox]) -> float:
    if not fused_blocks:
        return 0.0
    return float(np.mean([b.confidence for b in fused_blocks]))


# ---------------------------
# Rule-based validation (Drools-style in Python)
# ---------------------------
DATE_REGEX = re.compile(r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b")
INVOICE_REGEX = re.compile(r"\b(INV|Invoice|Bill)\s*[:#]?\s*[A-Za-z0-9\-]+\b", re.IGNORECASE)
AMOUNT_REGEX = re.compile(r"\b\d{1,3}(,\d{3})*(\.\d{2})?\b")


def run_rule_validation(text: str) -> Dict[str, Any]:
    """
    Simplified rule engine:
      - counts dates
      - counts invoice-like tokens
      - counts amount-like patterns

    In a full deployment, these rules would live in Drools; here they are Python-side.
    """
    dates = DATE_REGEX.findall(text)
    invoices = INVOICE_REGEX.findall(text)
    amounts = AMOUNT_REGEX.findall(text)

    amount_strings = []
    for match in amounts:
        if isinstance(match, tuple):
            amount_strings.append(match[0] + (match[1] or ""))
        else:
            amount_strings.append(match)

    return {
        "num_dates_detected": len(dates),
        "num_invoices_detected": len(invoices),
        "num_amounts_detected": len(amount_strings),
    }


# ---------------------------
# Fallback & retry hook
# ---------------------------
def fallback_retry_strategy(img_path: str, attempt: int) -> Dict[str, Any]:
    """
    Placeholder for fallback & retry strategy.

    Here you can:
      - Re-run Stage-2 preprocessing with stronger denoising / contrast.
      - Change Tesseract psm.
      - Switch CLAHE parameters.
      - Or just flag for human review.

    For now: we only return metadata saying a retry is recommended.
    """
    return {
        "attempt": attempt,
        "action": "retry_suggested",
        "note": "Low OCR confidence. Consider re-running Stage-2 with stronger preprocessing or adjusting Tesseract PSM.",
    }


# ---------------------------
# Page-level OCR pipeline
# ---------------------------
def run_ocr_for_page(doc_state: Dict[str, Any], page_idx: int, attempt: int = 1) -> None:
    page = doc_state["pages"][page_idx]
    meta = page["meta"]
    page_type = meta["page_type"]

    # Digital pages: keep as-is for now (handled by text-layer logic)
    if page_type == "digital":
        logger.info(f"Page {page_idx} is digital; skipping OCR engines.")
        page["ocr"] = {
            "geometry_engines": {},
            "semantic_engines": {},
            "fused_blocks": [],
            "full_page_text": {},
            "validation": {},
            "page_confidence": 1.0,
            "low_confidence": False,
            "retry_info": None,
            "llm_correction": None,
        }
        return

    img_path = page.get("preprocessed_image_path") or page.get("raw_image_path")
    if not img_path or not os.path.exists(img_path):
        logger.warning(f"No image path for page {page_idx}, skipping.")
        return

    img = cv2.imread(img_path)
    if img is None:
        logger.warning(f"Failed to load image for page {page_idx}: {img_path}")
        return

    script = detect_script_heuristic(img)

    # Dynamic engine selection (simple heuristic):
    use_paddle = _PADDLE_AVAILABLE and script == "latin"
    use_tess = True  # always keep Tesseract as fallback

    geometry_engines: Dict[str, Any] = {}

    paddle_boxes: List[OCRBox] = []
    tess_boxes: List[OCRBox] = []

    # 1) Run geometry engines
    if use_paddle:
        paddle_boxes = run_paddle_ocr(img_path)
    tess_boxes = run_tesseract_ocr(img_path, psm=6)

    geometry_engines["paddle"] = {
        "enabled": use_paddle,
        "num_boxes": len(paddle_boxes),
    }
    geometry_engines["tesseract"] = {
        "enabled": use_tess,
        "num_boxes": len(tess_boxes),
    }

    all_geom_boxes = paddle_boxes + tess_boxes
    fused_boxes = fuse_blocks(all_geom_boxes)
    page_conf = compute_page_confidence(fused_boxes)

    # 2) Semantic engines (Chandra / DeepSeek)
    semantic_engines: Dict[str, Any] = {}
    chandra_text = None
    deepseek_text = None

    if _CHANDRA_AVAILABLE:
        chandra_text = run_chandra_fullpage(img_path)
        semantic_engines["chandra"] = {
            "enabled": True,
            "text_present": bool(chandra_text),
        }

    if _DEEPSEEK_SDK_AVAILABLE:
        deepseek_text = run_deepseek_fullpage(img_path)
        semantic_engines["deepseek"] = {
            "enabled": True,
            "text_present": bool(deepseek_text),
        }

    # 3) Combine fused text into a single string for LLM + rules
    fused_text = " ".join([b.text for b in fused_boxes])
    llm_corrected_text = llm_semantic_correction(fused_text)
    validation = run_rule_validation(llm_corrected_text)

    # 4) Low-confidence logic + retry suggestion
    low_conf_flag = page_conf < LOW_CONFIDENCE_THRESHOLD
    retry_info = None
    if low_conf_flag:
        retry_info = fallback_retry_strategy(img_path, attempt)

    page["ocr"] = {
        "geometry_engines": geometry_engines,
        "semantic_engines": semantic_engines,
        "fused_blocks": [asdict(b) for b in fused_boxes],
        "full_page_text": {
            "chandra": chandra_text,
            "deepseek": deepseek_text,
        },
        "llm_correction": {
            "input_text_len": len(fused_text),
            "output_text_len": len(llm_corrected_text),
            "corrected_text": llm_corrected_text,
        },
        "validation": validation,
        "page_confidence": page_conf,
        "low_confidence": low_conf_flag,
        "retry_info": retry_info,
    }


# ---------------------------
# Optional Ray parallelization
# ---------------------------
def _run_ocr_for_page_wrapper(args):
    """
    Helper so we can call from both Ray and sequential path.
    args: (doc_state, file_name, page_index)
    """
    doc_state, fname, idx = args
    try:
        run_ocr_for_page(doc_state, idx, attempt=1)
    except Exception as e:
        logger.error(f"OCR failed for {fname} page {idx}: {e}")
    return fname, idx


def run_stage3_ocr_all(stage2_results: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Stage-3 orchestrator.

    Input:
        stage2_results: {file_name: doc_state_after_stage2}
    Output:
        Same mapping, with page["ocr"] filled.
    """
    logger.info("=== STAGE 3: Multi-engine OCR + Fusion + Validation ===")

    # Collect tasks
    tasks = []
    for fname, doc in stage2_results.items():
        pages = doc.get("pages", [])
        for idx, page in enumerate(pages):
            # we will still skip digital inside run_ocr_for_page
            tasks.append((doc, fname, idx))

    if _RAY_AVAILABLE and tasks:
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)
        logger.info(f"Running Stage 3 in parallel with Ray over {len(tasks)} pages...")

        @ray.remote
        def ray_worker(args):
            return _run_ocr_for_page_wrapper(args)

        futures = [ray_worker.remote(t) for t in tasks]
        _ = ray.get(futures)
    else:
        logger.info(f"Running Stage 3 sequentially over {len(tasks)} pages...")
        for t in tasks:
            _run_ocr_for_page_wrapper(t)

    return stage2_results


# ---------------------------
# Save JSON helper
# ---------------------------
def save_stage3_json(doc_state: Dict[str, Any], output_dir: str = "outputs/stage3_json/"):
    os.makedirs(output_dir, exist_ok=True)
    fname = os.path.basename(doc_state["file_name"])
    base = os.path.splitext(fname)[0]
    out_path = os.path.join(output_dir, f"{base}_stage3.json")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc_state, f, indent=2, ensure_ascii=False)

    logger.info(f"[SAVED] Stage-3 JSON → {out_path}")



'''"""
STAGE 3: Multi-Engine OCR + Fusion + Validation (for financial PDFs)

Engines used (soft imports):
 - Chandra OCR        (if installed)
 - DeepSeek OCR       (if installed)
 - PaddleOCR          (if installed)
 - Tesseract          (if installed)

Pipeline:
 1. For each page with a preprocessed_image_path:
    - Run available OCR engines
    - Normalize outputs into a standard block format:
        {text, bbox, confidence, engine}
    - Fuse blocks across engines via weighted scores + IoU
    - Concatenate fused text into a single page text
    - Optional semantic correction (LLM hook)
    - Simple rule-based financial validation

 2. Attach OCR results into doc["pages"][i]["ocr"]

You can extend:
 - LLM-based correction via GPT-OSS-20B
 - Drools for rule engine
"""

import os
import cv2
import numpy as np
from typing import Dict, Any, List
import re


# ============================================================
# 1. SOFT IMPORT OCR ENGINES
# ============================================================

# PaddleOCR
try:
    from paddleocr import PaddleOCR
    _HAS_PADDLE = True
    _paddle_ocr = PaddleOCR(lang="en")
except Exception:
    _HAS_PADDLE = False
    _paddle_ocr = None

# Tesseract
try:
    import pytesseract
    _HAS_TESSERACT = True
except Exception:
    _HAS_TESSERACT = False

# DeepSeek OCR (placeholder module name)
try:
    import deepseek_ocr  # adjust to your actual package name
    _HAS_DEEPSEEK = True
except Exception:
    _HAS_DEEPSEEK = False

# Chandra OCR (placeholder module name)
try:
    import chandra_ocr  # adjust to your actual package name
    _HAS_CHANDRA = True
except Exception:
    _HAS_CHANDRA = False


# ============================================================
# 2. COMMON HELPERS
# ============================================================

def _make_block(text: str,
                bbox: List[int],
                confidence: float,
                engine: str) -> Dict[str, Any]:
    """Standardize OCR block format."""
    return {
        "text": text,
        "bbox": [int(x) for x in bbox],  # [x1, y1, x2, y2]
        "confidence": float(confidence),
        "engine": engine,
    }


def _points_to_bbox(points: List[List[float]]) -> List[int]:
    """Convert 4-point polygon to [x1, y1, x2, y2]."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def _iou(b1: List[int], b2: List[int]) -> float:
    """Intersection-over-Union for two boxes [x1,y1,x2,y2]."""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    iw = max(0, x2 - x1)
    ih = max(0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return float(inter) / float(a1 + a2 - inter)


# ============================================================
# 3. INDIVIDUAL ENGINE RUNNERS
# ============================================================

def run_paddle_ocr(img: np.ndarray) -> List[Dict[str, Any]]:
    """Run PaddleOCR and normalize output."""
    if not _HAS_PADDLE:
        return []
    result = _paddle_ocr.ocr(img)
    blocks: List[Dict[str, Any]] = []
    if not result or not result[0]:
        return blocks

    for line in result[0]:
        points, (txt, conf) = line
        txt = txt.strip()
        if not txt:
            continue
        bbox = _points_to_bbox(points)
        blocks.append(_make_block(txt, bbox, conf, "paddle"))
    return blocks


def run_tesseract_ocr(img: np.ndarray) -> List[Dict[str, Any]]:
    """Run Tesseract and normalize output."""
    if not _HAS_TESSERACT:
        return []
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    data = pytesseract.image_to_data(rgb, output_type=pytesseract.Output.DICT)

    blocks: List[Dict[str, Any]] = []
    n = len(data["text"])
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt:
            continue
        try:
            conf = float(data["conf"][i])
            if conf < 0:  # -1 often means "no confidence"
                continue
        except ValueError:
            continue

        x, y = data["left"][i], data["top"][i]
        w, h = data["width"][i], data["height"][i]
        bbox = [x, y, x + w, y + h]
        blocks.append(_make_block(txt, bbox, conf / 100.0, "tesseract"))

    return blocks


def run_deepseek_ocr(img: np.ndarray) -> List[Dict[str, Any]]:
    """Run DeepSeek OCR (placeholder; adjust to actual API)."""
    if not _HAS_DEEPSEEK:
        return []
    # Example (pseudo-code):
    # result = deepseek_ocr.run(img)
    # blocks = []
    # for obj in result["blocks"]:
    #     blocks.append(_make_block(
    #         text=obj["text"],
    #         bbox=obj["bbox"],   # [x1,y1,x2,y2]
    #         confidence=obj["score"],
    #         engine="deepseek"
    #     ))
    # return blocks
    return []  # remove after integrating real DeepSeek OCR


def run_chandra_ocr(img: np.ndarray) -> List[Dict[str, Any]]:
    """Run Chandra OCR (placeholder; adjust to actual API)."""
    if not _HAS_CHANDRA:
        return []
    # Example (pseudo-code):
    # result = chandra_ocr.run_document(img)
    # blocks = []
    # for b in result["blocks"]:
    #     blocks.append(_make_block(
    #         text=b["text"],
    #         bbox=b["bbox"],
    #         confidence=b["confidence"],
    #         engine="chandra"
    #     ))
    # return blocks
    return []  # remove after integrating real Chandra OCR


# ============================================================
# 4. MULTI-ENGINE RUNNER + FUSION
# ============================================================

# Relative engine reliability (for weighted fusion)
ENGINE_WEIGHTS = {
    "chandra": 1.00,
    "deepseek": 0.95,
    "paddle": 0.85,
    "tesseract": 0.60,
}


def run_all_engines(img: np.ndarray) -> Dict[str, List[Dict[str, Any]]]:
    """
    Run all available OCR engines on the page image.
    Returns dict: {engine_name: [blocks]}
    """
    outputs: Dict[str, List[Dict[str, Any]]] = {}

    # Order here doesn't matter for correctness
    chandra_blocks = run_chandra_ocr(img)
    if chandra_blocks:
        outputs["chandra"] = chandra_blocks

    deepseek_blocks = run_deepseek_ocr(img)
    if deepseek_blocks:
        outputs["deepseek"] = deepseek_blocks

    paddle_blocks = run_paddle_ocr(img)
    if paddle_blocks:
        outputs["paddle"] = paddle_blocks

    tess_blocks = run_tesseract_ocr(img)
    if tess_blocks:
        outputs["tesseract"] = tess_blocks

    return outputs


def fuse_blocks(engine_outputs: Dict[str, List[Dict[str, Any]]],
                iou_threshold: float = 0.5) -> List[Dict[str, Any]]:
    """
    Fuse blocks across engines using IoU + weighted confidence.

    Returns a list of fused blocks sorted in reading order (top-to-bottom, left-to-right).
    """
    all_blocks: List[Dict[str, Any]] = []

    # Flatten and attach weighted score
    for eng, blocks in engine_outputs.items():
        for b in blocks:
            w = ENGINE_WEIGHTS.get(b["engine"], 0.5)
            b["weighted_score"] = b["confidence"] * w
            all_blocks.append(b)

    if not all_blocks:
        return []

    used = [False] * len(all_blocks)
    fused: List[Dict[str, Any]] = []

    for i in range(len(all_blocks)):
        if used[i]:
            continue
        base = all_blocks[i]
        cluster = [base]
        used[i] = True

        for j in range(i + 1, len(all_blocks)):
            if used[j]:
                continue
            if _iou(base["bbox"], all_blocks[j]["bbox"]) >= iou_threshold:
                cluster.append(all_blocks[j])
                used[j] = True

        # Select highest weighted_score in cluster
        best = max(cluster, key=lambda b: b["weighted_score"])
        fused.append(best)

    # Sort fused blocks by reading order
    fused.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
    return fused


# ============================================================
# 5. LLM CORRECTION + SIMPLE RULE VALIDATION
# ============================================================

def llm_post_correction(blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Placeholder for GPT-OSS-20B semantic correction.
    For now, just concatenates text in reading order.
    """
    raw_text = "\n".join(b["text"] for b in blocks)

    # TODO: call your LLM here
    corrected_text = raw_text  # replace with LLM output when integrated

    return {
        "raw_text": raw_text,
        "corrected_text": corrected_text,
        "model": "GPT-OSS-20B (placeholder)",
    }


def rule_based_validation(text: str) -> Dict[str, Any]:
    """
    Very simple Drools-like validation for financial docs:
     - invoice id present?
     - dates present?
     - amounts present?
    """
    invoice = re.search(r"(invoice|inv)[\s:_-]*\w+", text, re.IGNORECASE)
    dates = re.findall(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b", text)
    amounts = re.findall(r"\b\d{1,3}(?:,\d{3})*(?:\.\d{2})?\b", text)

    warnings: List[str] = []
    if not invoice:
        warnings.append("Invoice ID not detected.")
    if not dates:
        warnings.append("No date-like pattern detected.")
    if not amounts:
        warnings.append("No currency-like numeric pattern detected.")

    return {
        "has_invoice_id": invoice is not None,
        "num_dates": len(dates),
        "num_amounts": len(amounts),
        "warnings": warnings,
    }


# ============================================================
# 6. PER-PAGE PIPELINE
# ============================================================

def run_ocr_for_page(page: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run multi-engine OCR for a single page dict (from stage2_results).
    Modifies page["ocr"] and returns page.
    """
    img_path = page.get("preprocessed_image_path")

    # Digital pages may have no image; skip here and let Stage 1/4 handle text layer.
    if not img_path or not os.path.exists(img_path):
        page["ocr"] = {"status": "skipped", "reason": "no_preprocessed_image"}
        return page

    img = cv2.imread(img_path)
    if img is None:
        page["ocr"] = {"status": "error", "reason": f"cannot_read_image:{img_path}"}
        return page

    engine_outputs = run_all_engines(img)
    fused_blocks = fuse_blocks(engine_outputs)
    llm_out = llm_post_correction(fused_blocks)
    validation = rule_based_validation(llm_out["corrected_text"])

    page["ocr"] = {
        "status": "ok",
        "engines": engine_outputs,
        "fused_blocks": fused_blocks,
        "llm": llm_out,
        "validation": validation,
    }
    return page


# ============================================================
# 7. MAIN ENTRYPOINT: ALL PDFs, ALL PAGES
# ============================================================

def run_stage3_ocr_all(stage2_results: Dict[str, Any]) -> Dict[str, Any]:
    """
    stage2_results: mapping {filename: doc_state_after_stage2}
    Returns: a new dict (same structure) with "ocr" field filled in pages.
    """
    for fname, doc in stage2_results.items():
        print(f"\n[STAGE 3] OCR for: {fname}")
        pages = doc.get("pages", [])
        for idx, page in enumerate(pages):
            pnum = page["meta"]["page_number"]
            print(f"  - Page {pnum}")
            pages[idx] = run_ocr_for_page(page)
        doc["pages"] = pages
    return stage2_results


# ============================================================
# 8. OPTIONAL HELPER: PRETTY PRINT ONE PAGE
# ============================================================

def pretty_print_page_ocr(results: Dict[str, Any],
                          file_name: str,
                          page_number: int = 0,
                          max_blocks: int = 20):
    """
    Quick debug helper to inspect OCR outputs for a given page.
    """
    doc = results[file_name]
    page = None
    for p in doc["pages"]:
        if p["meta"]["page_number"] == page_number:
            page = p
            break

    if page is None:
        print(f"No page {page_number} found in {file_name}")
        return

    ocr = page.get("ocr", {})
    print(f"\n=== OCR SUMMARY: {file_name} page {page_number} ===")
    print("Status:", ocr.get("status"))
    print("Validation:", ocr.get("validation"))

    fused = ocr.get("fused_blocks", [])
    print(f"\nTop {min(len(fused), max_blocks)} fused blocks:")
    for b in fused[:max_blocks]:
        print(f"[{b['engine']}] conf={b['confidence']:.3f} bbox={b['bbox']} text={b['text']!r}")
'''