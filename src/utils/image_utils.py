import numpy as np
import cv2
import fitz  # PyMuPDF


def extract_page_image(doc: fitz.Document, page_number: int, zoom: float = 2.0) -> np.ndarray:
    """
    Convert a PDF page to an RGB image using PyMuPDF.
    """
    page = doc.load_page(page_number)
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 4:  # RGBA -> RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def deskew_image(image: np.ndarray) -> np.ndarray:
    """
    Use binary threshold + Hough lines to estimate skew angle and correct it.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)

    if lines is None:
        return image

    angles = []
    for rho, theta in lines[:, 0]:
        angle = (theta * 180 / np.pi) - 90
        angles.append(angle)

    if not angles:
        return image

    median_angle = float(np.median(angles))
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE on the luminance channel for contrast normalization.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    return final


def denoise_image(image: np.ndarray) -> np.ndarray:
    """
    Simple fastNlMeans denoising (can be upgraded later).
    """
    return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
