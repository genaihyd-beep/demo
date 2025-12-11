from dataclasses import dataclass, asdict
from typing import Tuple, Optional, Dict, Any


@dataclass
class PageMeta:
    page_number: int
    width: float
    height: float
    page_type: str  # "digital" | "scanned" | "mixed"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OCRBlock:
    text: str
    bbox: Tuple[int, int, int, int]   # x0, y0, x1, y1
    confidence: float
    engine: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FusedOCRBlock:
    text: str
    bbox: Tuple[int, int, int, int]
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LayoutBlock:
    text: str
    bbox: Tuple[int, int, int, int]
    font_size: Optional[float]
    font_name: Optional[str]
    is_heading: bool
    order_index: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
