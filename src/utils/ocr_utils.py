from typing import List, Dict, Any, Tuple
import re

import cv2
import numpy as np
import pytesseract
import easyocr
from paddleocr import PaddleOCR

from src.datatypes import OCRBlock, FusedOCRBlock


# --- Individual OCR engines --- #

def ocr_tesseract(image: np.ndarray) -> List[OCRBlock]:
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    n = len(data["text"])
    blocks: List[OCRBlock] = []
    for i in range(n):
        text = data["text"][i].strip()
        if not text:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        conf_str = data["conf"][i]
        try:
            conf = float(conf_str)
        except ValueError:
            conf = 0.0
        blocks.append(
            OCRBlock(
                text=text,
                bbox=(x, y, x + w, y + h),
                confidence=conf,
                engine="tesseract",
            )
        )
    return blocks


def ocr_easyocr(image: np.ndarray, reader: easyocr.Reader) -> List[OCRBlock]:
    results = reader.readtext(image)
    blocks: List[OCRBlock] = []
    for bbox, text, conf in results:
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x0, y0, x1, y1 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        blocks.append(
            OCRBlock(
                text=text.strip(),
                bbox=(x0, y0, x1, y1),
                confidence=float(conf),
                engine="easyocr",
            )
        )
    return blocks


def ocr_paddle(image: np.ndarray, ocr: PaddleOCR) -> List[OCRBlock]:
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = ocr.ocr(img_rgb, cls=True)
    blocks: List[OCRBlock] = []
    if result:
        for line in result:
            for box, (text, conf) in line:
                xs = [int(p[0]) for p in box]
                ys = [int(p[1]) for p in box]
                x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                blocks.append(
                    OCRBlock(
                        text=text.strip(),
                        bbox=(x0, y0, x1, y1),
                        confidence=float(conf),
                        engine="paddleocr",
                    )
                )
    return blocks


# Optional DeepSeek OCR hook
try:
    from deepseek_ocr import DeepSeekOCR  # adjust to real lib if used
    HAS_DEEPSEEK = True
except Exception:
    HAS_DEEPSEEK = False


def ocr_deepseek(image: np.ndarray) -> List[OCRBlock]:
    if not HAS_DEEPSEEK:
        return []
    ds = DeepSeekOCR()
    result = ds.recognize(image)  # adjust to actual API
    blocks: List[OCRBlock] = []
    for item in result:
        text = item["text"]
        x0, y0, x1, y1 = item["bbox"]
        conf = float(item.get("confidence", 0.9))
        blocks.append(
            OCRBlock(
                text=text.strip(),
                bbox=(x0, y0, x1, y1),
                confidence=conf,
                engine="deepseek",
            )
        )
    return blocks


# --- Fusion & Validation --- #

def _bbox_close(b1: OCRBlock, b2: OCRBlock, thresh: int = 15) -> bool:
    return abs(b1.bbox[1] - b2.bbox[1]) < thresh and abs(b1.bbox[0] - b2.bbox[0]) < thresh


def fuse_ocr_blocks(engine_blocks: List[List[OCRBlock]]) -> List[FusedOCRBlock]:
    all_blocks = [b for lst in engine_blocks for b in lst]
    if not all_blocks:
        return []

    all_blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))  # y, x

    fused: List[FusedOCRBlock] = []
    group: List[OCRBlock] = [all_blocks[0]]

    for b in all_blocks[1:]:
        if _bbox_close(group[-1], b):
            group.append(b)
        else:
            best = max(group, key=lambda bb: bb.confidence)
            fused.append(
                FusedOCRBlock(
                    text=best.text,
                    bbox=best.bbox,
                    confidence=best.confidence,
                )
            )
            group = [b]

    if group:
        best = max(group, key=lambda bb: bb.confidence)
        fused.append(
            FusedOCRBlock(
                text=best.text,
                bbox=best.bbox,
                confidence=best.confidence,
            )
        )

    return fused


def is_probably_numeric(text: str) -> bool:
    return bool(re.fullmatch(r"[0-9.,\-]+", text))


def validate_fused_blocks(blocks: List[FusedOCRBlock]) -> Dict[str, Any]:
    total_blocks = len(blocks)
    numeric_blocks = 0
    suspicious = []

    for b in blocks:
        if is_probably_numeric(b.text):
            numeric_blocks += 1
            if "O" in b.text:
                suspicious.append({"text": b.text, "bbox": b.bbox})

    return {
        "total_blocks": total_blocks,
        "numeric_blocks": numeric_blocks,
        "suspicious_numeric_tokens": suspicious,
    }
