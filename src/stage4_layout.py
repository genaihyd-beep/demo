from typing import Dict, Any, List

import numpy as np
import pdfplumber

from src.datatypes import LayoutBlock


def _group_chars_into_lines(chars: List[dict], y_thresh: float = 3.0) -> List[List[dict]]:
    if not chars:
        return []
    lines: List[List[dict]] = []
    current_line = [chars[0]]

    def close_y(c1, c2):
        return abs(c1["top"] - c2["top"]) < y_thresh

    for c in chars[1:]:
        if close_y(current_line[-1], c):
            current_line.append(c)
        else:
            lines.append(current_line)
            current_line = [c]
    if current_line:
        lines.append(current_line)
    return lines


def stage4_layout(pdf_path: str, doc_state: Dict[str, Any]) -> None:
    """
    Use pdfplumber characters:
      - Group chars into lines
      - Build LayoutBlock per line (text, bbox, font_size, font_name)
      - Mark headings using font size threshold
      - Define reading order = sort by (y, x)
    """
    with pdfplumber.open(pdf_path) as pl_doc:
        for page_entry in doc_state["pages"]:
            page_idx = page_entry["meta"]["page_number"]
            pl_page = pl_doc.pages[page_idx]

            chars = pl_page.chars
            if not chars:
                continue

            lines = _group_chars_into_lines(chars)
            layout_blocks: List[LayoutBlock] = []
            order_index = 0

            for line in lines:
                text = "".join(ch["text"] for ch in line).strip()
                if not text:
                    continue
                x0 = min(ch["x0"] for ch in line)
                y0 = min(ch["top"] for ch in line)
                x1 = max(ch["x1"] for ch in line)
                y1 = max(ch["bottom"] for ch in line)

                sizes = [ch.get("size", 0) for ch in line]
                font_size = float(np.median(sizes)) if sizes else None

                font_names = [ch.get("fontname") for ch in line if ch.get("fontname")]
                font_name = font_names[0] if font_names else None

                block = LayoutBlock(
                    text=text,
                    bbox=(int(x0), int(y0), int(x1), int(y1)),
                    font_size=font_size,
                    font_name=font_name,
                    is_heading=False,
                    order_index=order_index,
                )
                layout_blocks.append(block)
                order_index += 1

            if layout_blocks:
                sizes = [b.font_size for b in layout_blocks if b.font_size is not None]
                if sizes:
                    median_size = float(np.median(sizes))
                    heading_threshold = median_size * 1.3
                else:
                    heading_threshold = None
            else:
                heading_threshold = None

            for b in layout_blocks:
                if heading_threshold and b.font_size and b.font_size >= heading_threshold:
                    b.is_heading = True

            layout_blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
            for idx, b in enumerate(layout_blocks):
                b.order_index = idx

            page_entry["layout"]["blocks"] = [b.to_dict() for b in layout_blocks]
