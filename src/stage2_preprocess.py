import os
import cv2
import fitz
import numpy as np
import torch
from time import time
from typing import Dict, Any


# ============================================================
# 0. DEVICE SELECTION
# ============================================================
def _get_device() -> str:
    """
    Pick the best available device: MPS (Apple), CUDA (GPU), else CPU.
    This is only used if super-resolution is enabled & Real-ESRGAN loads.
    """
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ============================================================
# 1. PDF → IMAGE
# ============================================================
def pdf_page_to_image(doc, page_number: int, dpi: int = 200) -> np.ndarray:
    """
    Render a PDF page to an RGB image using PyMuPDF.
    dpi ~ 200 is usually enough for OCR; 300 if you want more detail.
    """
    page = doc.load_page(page_number)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )
    if pix.n == 4:  # BGRA → BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


# ============================================================
# 2. DENOISING (BM3D or OpenCV NLM)
# ============================================================
def denoise_image(img: np.ndarray) -> np.ndarray:
    """
    Denoising strategy:
      1) Try BM3D (if `bm3d` package is installed).
      2) Fallback to OpenCV fastNlMeansDenoisingColored with conservative params.
    """
    try:
        from bm3d import bm3d, BM3DProfile  # type: ignore

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        denoised = bm3d(gray, sigma_psd=0.08, profile=BM3DProfile())
        denoised_uint8 = (denoised * 255.0).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(denoised_uint8, cv2.COLOR_GRAY2BGR)
    except Exception:
        # Fallback: slightly milder than your earlier config to avoid over-smoothing.
        return cv2.fastNlMeansDenoisingColored(
            img, None,
            5, 5,   # h (luminance), hColor
            7, 21   # templateWindowSize, searchWindowSize
        )


# ============================================================
# 3. DESKEW (Hough-based)
# ============================================================
def estimate_skew_angle(img: np.ndarray) -> float:
    """
    Estimate skew angle in degrees using Hough transform on edges.
    Positive angle → rotate counter-clockwise.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180.0, 200)

    if lines is None:
        return 0.0

    angles = []
    for rho, theta in lines[:, 0]:
        angle_deg = theta * 180.0 / np.pi
        # focus on near-vertical lines only
        if 45 < angle_deg < 135:
            angles.append(angle_deg - 90.0)

    if not angles:
        return 0.0

    return float(np.median(angles))


def deskew_image(img: np.ndarray) -> np.ndarray:
    angle = estimate_skew_angle(img)
    # Tiny angles aren’t worth re-warping
    if abs(angle) < 0.3:
        return img

    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


# ============================================================
# 4. CONTRAST NORMALIZATION (Adaptive CLAHE)
# ============================================================
def _global_contrast(gray: np.ndarray) -> float:
    return float(gray.std())


def adaptive_clahe(img: np.ndarray,
                   low_contrast_threshold: float = 30.0) -> np.ndarray:
    """
    Apply CLAHE only when the global contrast is low.
    This avoids over-boosting already good pages.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    c = _global_contrast(gray)

    if c >= low_contrast_threshold:
        # Already high contrast → leave it as-is.
        return img

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


# ============================================================
# 5. SHARPENING (Unsharp Mask - mild)
# ============================================================
def unsharp_mask(img: np.ndarray,
                 strength: float = 0.4,
                 radius: int = 2) -> np.ndarray:
    """
    Mild sharpening to counteract denoising softness.
    Too high strength will reintroduce noise, keep conservative.
    """
    blur = cv2.GaussianBlur(img, (radius * 2 + 1, radius * 2 + 1), 0)
    sharpened = cv2.addWeighted(img, 1 + strength, blur, -strength, 0)
    return sharpened


# ============================================================
# 6. SUPER-RESOLUTION (Real-ESRGAN if possible, else bicubic)
# ============================================================
def load_realesrgan(model_path: str, device: str):
    """
    Try to load Real-ESRGAN RRDBNet weights.
    If anything fails (no basicsr, bad weights, etc.) → return None.
    """
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet  # type: ignore
    except Exception as e:
        print("[INFO] basicsr not available, skipping Real-ESRGAN:", e)
        return None

    if not os.path.exists(model_path):
        print(f"[INFO] Real-ESRGAN weights not found at {model_path}.")
        return None

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=4,
    )

    try:
        ckpt = torch.load(model_path, map_location=device)
    except Exception as e:
        print(f"[WARN] Could not load Real-ESRGAN weights: {e}")
        return None

    if isinstance(ckpt, dict):
        state_dict = (
            ckpt.get("params_ema")
            or ckpt.get("params")
            or ckpt.get("state_dict")
            or ckpt
        )
    else:
        state_dict = ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print("[WARN] Real-ESRGAN missing keys:", len(missing))
    if unexpected:
        print("[WARN] Real-ESRGAN unexpected keys:", len(unexpected))

    model.eval()
    model.to(device)
    print(f"[INFO] Real-ESRGAN loaded on {device}.")
    return model


def super_resolve(img: np.ndarray,
                  model,
                  device: str,
                  scale: float = 2.0) -> np.ndarray:
    """
    Super-resolve using Real-ESRGAN if model is not None.
    If model is None or forward fails, fall back to bicubic upscale.
    """
    h, w = img.shape[:2]

    if model is None:
        # Pure bicubic upscale fallback
        return cv2.resize(
            img,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    try:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb.astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).to(device)

        with torch.no_grad():
            sr = model(tensor).clamp(0.0, 1.0)[0].cpu().numpy()

        sr = (sr.transpose(1, 2, 0) * 255.0).round().clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(sr, cv2.COLOR_RGB2BGR)
    except Exception as e:
        print("[WARN] Real-ESRGAN forward failed, using bicubic instead:", e)
        return cv2.resize(
            img,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC,
        )


# ============================================================
# 7. UTILS
# ============================================================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# ============================================================
# 8. MAIN STAGE 2 PIPELINE
# ============================================================
def stage2_preprocessing(
    doc_state: Dict[str, Any],
    esrgan_model_path: str = "models/RealESRGAN_x4.pth",
    use_superres: bool = True,
    dpi: int = 200,
    raw_dir: str = "outputs/raw_pages/",
    pre_dir: str = "outputs/preprocessed/",
) -> Dict[str, Any]:
    """
    Stage 2: Preprocessing

    Input:
      - doc_state from Stage 1:
          {
            "file_name": ...,
            "file_path": ...,
            "num_pages": ...,
            "pages": [
                {
                  "meta": { "page_number": int, "page_type": "digital|scanned|mixed", ... },
                  "images": [],
                  "preprocessed_image_path": None,
                  ...
                },
                ...
            ]
          }

    Pipeline per scanned/mixed page:
      1. Render page image (PyMuPDF).
      2. Denoise (BM3D or OpenCV NLM).
      3. Deskew (Hough-based angle).
      4. Contrast normalization (CLAHE if low contrast).
      5. Super-resolution (Real-ESRGAN or bicubic).
      6. Mild unsharp mask (edge restoration).
      7. Save both raw & preprocessed images and update doc_state.

    Returns:
      - Updated doc_state with:
          page["raw_image_path"]
          page["preprocessed_image_path"]
          page["preprocessing"] = {time_sec, steps, device, used_superres}
    """
    pdf_path = doc_state.get("file_path")
    if not pdf_path or not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF path missing or not found in doc_state: {pdf_path}")

    ensure_dir(raw_dir)
    ensure_dir(pre_dir)

    device = _get_device()
    sr_model = None

    if use_superres:
        sr_model = load_realesrgan(esrgan_model_path, device)
        if sr_model is None:
            print("[INFO] Falling back to bicubic super-resolution.")

    doc = fitz.open(pdf_path)
    file_name = doc_state.get("file_name", os.path.basename(pdf_path))

    for page_data in doc_state["pages"]:
        meta = page_data["meta"]
        pnum = meta["page_number"]
        page_type = meta["page_type"]

        # Only preprocess scanned / mixed pages
        if page_type == "digital":
            continue

        t0 = time()

        # 1) Render original page
        raw_img = pdf_page_to_image(doc, pnum, dpi=dpi)
        raw_path = os.path.join(raw_dir, f"{file_name}_page{pnum}.png")
        cv2.imwrite(raw_path, raw_img)

        # 2) Denoise
        img = denoise_image(raw_img)

        # 3) Deskew
        img = deskew_image(img)

        # 4) Contrast normalization if low contrast
        img = adaptive_clahe(img)

        # 5) Super-resolution (Real-ESRGAN or bicubic)
        if use_superres:
            img = super_resolve(img, sr_model, device, scale=2.0)

        # 6) Mild sharpening
        img = unsharp_mask(img, strength=0.4, radius=2)

        # 7) Save preprocessed image
        pre_path = os.path.join(pre_dir, f"{file_name}_page{pnum}.png")
        cv2.imwrite(pre_path, img)

        elapsed = round(time() - t0, 3)

        # Update doc_state for Stage 3 & metrics
        page_data["raw_image_path"] = raw_path
        page_data["preprocessed_image_path"] = pre_path
        page_data["preprocessing"] = {
            "time_sec": elapsed,
            "steps": [
                "denoise_bm3d_or_nlmeans",
                "deskew_hough",
                "adaptive_clahe_if_low_contrast",
                "superres_realesrgan_or_bicubic" if use_superres else "no_superres",
                "unsharp_mask_mild",
            ],
            "device": device,
            "used_superres": bool(use_superres),
        }

    doc.close()
    return doc_state




'''import os
import cv2
import fitz
import numpy as np
import torch
from typing import Dict, Any
from time import time

import torch

# Determine device
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("[INFO] Using Apple MPS GPU for Stage 2")
else:
    DEVICE = torch.device("mps")  # fallback to CPU on Mac
    print("[INFO] MPS not available. Using CPU")


# ============================================================
# 1. PDF → Image extractor
# ============================================================

def pdf_to_image(doc, page_number, dpi=200):
    """Convert PDF page to RGB image."""
    page = doc.load_page(page_number)
    pix = page.get_pixmap(dpi=dpi)

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )

    if pix.n == 4:  # remove alpha if present
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    return img


# ============================================================
# 2. PREPROCESSING STEPS
# ============================================================

def apply_denoise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)


def apply_deskew(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
    if lines is None:
        return img

    angles = [line[0][1] for line in lines]
    angle_deg = (np.median(angles) - np.pi/2) * 180 / np.pi

    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


# ============================================================
# 3. OPTIONAL SUPER-RESOLUTION (Real-ESRGAN)
# ============================================================

def load_realesrgan(model_path):
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
    except:
        print("[INFO] Real-ESRGAN not available. Falling back to OpenCV upscale.")
        return None

    model = RRDBNet(
        num_in_ch=3, num_out_ch=3,
        num_feat=64, num_block=23,
        num_grow_ch=32, scale=4
    )

    ckpt = torch.load(model_path, map_location="mps")

    if isinstance(ckpt, dict):
        state = ckpt.get("params_ema") or ckpt.get("params") or ckpt.get("state_dict")
    else:
        state = ckpt

    model.load_state_dict(state, strict=False)
    model.eval()
    model.to(DEVICE)

    print("[INFO] Real-ESRGAN loaded successfully.")
    return model


import os
import io
import time
from typing import Dict, Any, Optional, Tuple

import numpy as np
import cv2

# Optional heavy deps are imported lazily in loaders / functions and handled with clear fallbacks.
try:
    import fitz
except Exception:
    fitz = None

try:
    import torch
except Exception:
    torch = None

# Try to detect the best device (CUDA > MPS > CPU)
def _get_device():
    if torch is not None and torch.cuda.is_available():
        return torch.device("cuda")
    if torch is not None and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu") if torch is not None else "cpu"

DEVICE = _get_device()


def pdf_to_image(doc, page_number: int, dpi: int = 300) -> np.ndarray:
    """Render a PDF page (fitz.Document) to an RGB image (HWC, BGR for OpenCV).

    Uses a higher DPI (300) by default to preserve detail for OCR and SR.
    """
    if fitz is None:
        raise RuntimeError("fitz (PyMuPDF) is required for PDF rendering. Install with `pip install pymupdf`.")

    page = doc.load_page(page_number)
    pix = page.get_pixmap(dpi=dpi)
    arr = np.frombuffer(pix.samples, dtype=np.uint8)
    if pix.n == 1:
        img = arr.reshape(pix.height, pix.width)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img = arr.reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    return img


# ---------------------- Denoising ----------------------
_HAS_BM3D = False
try:
    from bm3d import bm3d
    _HAS_BM3D = True
except Exception:
    bm3d = None


def denoise_image(img: np.ndarray, sigma_psd: float = 0.03) -> Tuple[np.ndarray, bool]:
    """Denoise image with priority: BM3D (if available) → OpenCV NLM.

    Returns tuple (denoised_img, used_bm3d).
    """
    if _HAS_BM3D:
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            den = bm3d(gray, sigma_psd)
            den = (den * 255.0).clip(0, 255).astype(np.uint8)
            den_bgr = cv2.cvtColor(den, cv2.COLOR_GRAY2BGR)
            return den_bgr, True
        except Exception:
            # fall through to NLM
            pass

    den = cv2.fastNlMeansDenoisingColored(img, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21)
    return den, False


# ---------------------- Deskew ----------------------
def _skew_angle_hough(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)
    if lines is None:
        return 0.0
    angles = []
    for rho_theta in lines:
        theta = rho_theta[0][1]
        angle = (theta * 180.0 / np.pi) - 90.0
        if -45 < angle < 45:
            angles.append(angle)
    return float(np.median(angles)) if angles else 0.0


def _skew_angle_moments(gray: np.ndarray) -> float:
    # Binarize and find the dominant text orientation via minAreaRect on text-like contours
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 5))
    dil = cv2.dilate(thr, kernel, iterations=1)
    contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles = []
    for c in contours:
        if cv2.contourArea(c) < 1000:
            continue
        rect = cv2.minAreaRect(c)
        angle = rect[-1]
        # rect angle is in [-90, 0); convert to degrees where horizontal ~ 0
        if angle < -45:
            angle = 90 + angle
        if -45 < angle < 45:
            angles.append(angle)
    return float(np.median(angles)) if angles else 0.0


def deskew_image(img: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ang1 = _skew_angle_hough(gray)
    ang2 = _skew_angle_moments(gray)
    # robust combine: prefer non-zero angles and median
    candidates = [a for a in (ang1, ang2) if abs(a) > 0.1]
    angle = float(np.median(candidates)) if candidates else 0.0
    if abs(angle) < 0.3 or abs(angle) > max_angle:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated


# ---------------------- CLAHE + sharpening ----------------------
def apply_clahe(img: np.ndarray, clip_limit: float = 3.0, tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l2 = clahe.apply(l)
    merged = cv2.merge([l2, a, b])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def unsharp_mask(img: np.ndarray, amount: float = 1.0, sigma: float = 1.0) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
    return sharpened


# ---------------------- Super-resolution backends ----------------------
_HAS_BASICSR = False
try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    _HAS_BASICSR = True
except Exception:
    RRDBNet = None


def _load_rrdb(model_path: str, device) -> Optional[object]:
    if torch is None or not _HAS_BASICSR:
        return None
    if not model_path or not os.path.exists(model_path):
        return None
    try:
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        ckpt = torch.load(model_path, map_location=device)
        if isinstance(ckpt, dict):
            # common checkpoint keys
            state = ckpt.get("params_ema") or ckpt.get("params") or ckpt.get("state_dict") or ckpt
        else:
            state = ckpt
        # If the checkpoint uses a nested 'state_dict' with module prefix, try to find the right mapping
        if isinstance(state, dict) and any(k.startswith("module.") for k in list(state.keys())[:5]):
            new_state = {k.replace("module.", ""): v for k, v in state.items()}
            state = new_state
        model.load_state_dict(state, strict=False)
        model.eval()
        model.to(device)
        return model
    except Exception:
        return None


def super_resolve_image(img: np.ndarray, model: Optional[object], scale: int = 2, device=None) -> Tuple[np.ndarray, bool]:
    """Apply SR using the provided model or fallback to high-quality interpolation.

    Returns (image, used_model_flag).
    """
    if model is not None and torch is not None and device is not None and device != "cpu":
        try:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_norm = img_rgb.astype(np.float32) / 255.0
            tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(tensor).clamp(0, 1)[0].cpu().numpy()
            sr = (out.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            sr_bgr = cv2.cvtColor(sr, cv2.COLOR_RGB2BGR)
            return sr_bgr, True
        except Exception:
            pass

    # Fallback: high-quality Lanczos interpolation with slight sharpening
    h, w = img.shape[:2]
    sr = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
    sr = unsharp_mask(sr, amount=0.6, sigma=1.0)
    return sr, False


# ---------------------- Page processing ----------------------
def process_page_image(img: np.ndarray,
                       esrgan_model: Optional[object] = None,
                       sr_scale: int = 2,
                       enable_adaptive_threshold: bool = False) -> Tuple[np.ndarray, dict]:
    """Process a single page image end-to-end and return (processed_img, meta).

    meta contains used flags and timings for traceability.
    """
    t0 = time.time()
    meta = {"steps": []}

    img, used_bm3d = denoise_image(img)
    meta["used_bm3d"] = bool(used_bm3d)
    meta["steps"].append("denoise_bm3d" if used_bm3d else "denoise_nlm")

    img = deskew_image(img)
    meta["steps"].append("deskew")

    img, used_sr = super_resolve_image(img, esrgan_model, scale=sr_scale, device=DEVICE if torch is not None else None)
    meta["used_superres"] = bool(used_sr)
    meta["steps"].append("superres_model" if used_sr else f"superres_lanczos_x{sr_scale}")

    img = apply_clahe(img, clip_limit=3.0)
    meta["steps"].append("clahe")

    img = unsharp_mask(img, amount=0.8, sigma=1.0)
    meta["steps"].append("unsharp")

    if enable_adaptive_threshold:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 10)
        img = cv2.cvtColor(thr, cv2.COLOR_GRAY2BGR)
        meta["steps"].append("adaptive_threshold")

    meta["time_sec"] = round(time.time() - t0, 3)
    return img, meta


# ---------------------- Main pipeline ----------------------
def stage2_preprocessing(stage1_doc: Dict[str, Any],
                         esrgan_model_path: Optional[str] = None,
                         save_dir: str = "outputs/preprocessed/",
                         raw_dpi: int = 300,
                         sr_scale: int = 2,
                         enable_adaptive_threshold: bool = False) -> Dict[str, Any]:
    """Apply Stage 2 preprocessing for best OCR accuracy.

    - Renders PDF pages at higher DPI for detail.
    - BM3D denoising (optional), robust deskew, selective/high-quality SR, CLAHE, unsharp mask.
    - All heavy libraries are optional; pipeline falls back to CPU-friendly methods.
    """
    os.makedirs(save_dir, exist_ok=True)
    file_name = stage1_doc.get("file_name", "doc")

    # Try to load RRDB (Real-ESRGAN style) if a path is provided
    esrgan_model = _load_rrdb(esrgan_model_path, DEVICE) if esrgan_model_path else None

    # If the stage1_doc contains a PDF path and not raw images, try to render raw pages as needed
    pdf_path = stage1_doc.get("file_path")
    doc_obj = None
    if pdf_path and fitz is not None:
        try:
            doc_obj = fitz.open(pdf_path)
        except Exception:
            doc_obj = None

    for page in stage1_doc.get("pages", []):
        meta = page.get("meta", {})
        page_type = meta.get("page_type", "digital")
        pnum = meta.get("page_number", 0)

        if page_type == "digital":
            page["preprocessed_image_path"] = None
            page.setdefault("preprocessing", {"steps": ["digital_skip"], "time_sec": 0.0})
            continue

        # Ensure raw image exists: either provided or render from PDF
        raw_path = page.get("raw_image_path")
        img = None
        if raw_path and os.path.exists(raw_path):
            img = cv2.imread(raw_path)
        elif doc_obj is not None:
            try:
                img = pdf_to_image(doc_obj, pnum, dpi=raw_dpi)
                # store a temp raw path so downstream can reuse
                raw_out_dir = os.path.join(save_dir, "raw_pages")
                os.makedirs(raw_out_dir, exist_ok=True)
                raw_out = os.path.join(raw_out_dir, f"{os.path.splitext(file_name)[0]}_page{pnum}_raw.png")
                cv2.imwrite(raw_out, img)
                page["raw_image_path"] = raw_out
            except Exception:
                img = None

        if img is None:
            page.setdefault("preprocessing", {"steps": ["missing_raw"], "time_sec": 0.0})
            page["preprocessed_image_path"] = None
            continue

        processed, meta_info = process_page_image(img, esrgan_model=esrgan_model, sr_scale=sr_scale,
                                                  enable_adaptive_threshold=enable_adaptive_threshold)

        out_name = f"{os.path.splitext(file_name)[0]}_page{pnum}_pre.png"
        out_path = os.path.join(save_dir, out_name)
        cv2.imwrite(out_path, processed)

        page["preprocessed_image_path"] = out_path
        page["preprocessing"] = meta_info

    if doc_obj is not None:
        doc_obj.close()

    return stage1_doc
'''