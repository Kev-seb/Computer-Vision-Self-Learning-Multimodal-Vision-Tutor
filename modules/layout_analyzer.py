"""
SLMVT — Layout Analyzer Module
Extracts text, layout information, and OCR signals using EasyOCR.
"""

import re
import numpy as np
from dataclasses import dataclass
from typing import List

# Lazy load OCR reader
_reader = None


def _get_reader():
    """
    Initialize EasyOCR reader safely.
    Uses GPU only if CUDA is available.
    """
    global _reader

    if _reader is None:

        try:
            import easyocr
            import torch

            _reader = easyocr.Reader(
                ['en'],
                gpu=torch.cuda.is_available(),
                verbose=False
            )

        except Exception as e:
            raise RuntimeError(f"EasyOCR initialization failed: {e}")

    return _reader


# ----------------------------------------------------
# Keyword dictionaries
# ----------------------------------------------------

MATH_SYMBOLS = set(r'∑∫∂∇∆∞±×÷≤≥≠≈∈∉⊂⊃∪∩→←↔∀∃αβγδεζηθλμνξπρστφχψω')

EQUATION_PATTERN = re.compile(r'[=\+\-\*/\^_{}\\]')

CIRCUIT_KEYWORDS = {
    'vcc', 'gnd', 'vdd', 'vss', 'clk', 'rst', 'nand', 'nor', 'xor',
    'mux', 'demux', 'decoder', 'encoder', 'flip', 'flop', 'latch',
    'adder', 'alu', 'gate', 'transistor', 'resistor', 'capacitor',
    'inductor', 'diode', 'mosfet', 'bjt', 'voltage', 'current'
}

GRAPH_KEYWORDS = {
    'axis', 'x-axis', 'y-axis', 'frequency', 'amplitude',
    'phase', 'db', 'hz', 'time', 'signal', 'plot', 'graph',
    'chart', 'spectrum'
}

FLOWCHART_KEYWORDS = {
    'start', 'end', 'if', 'else', 'then', 'while',
    'process', 'decision', 'input', 'output', 'loop',
    'condition', 'yes', 'no'
}

SLIDE_KEYWORDS = {
    'introduction', 'conclusion', 'overview', 'summary',
    'lecture', 'chapter', 'section', 'course', 'theorem',
    'definition', 'example', 'solution', 'proof'
}


# ----------------------------------------------------
# Result dataclass
# ----------------------------------------------------

@dataclass
class LayoutResult:

    extracted_text: str
    raw_tokens: List[str]

    text_density: float
    keywords: List[str]

    has_equations: bool
    has_axis_labels: bool

    circuit_keyword_score: float
    graph_keyword_score: float
    flowchart_keyword_score: float
    slide_keyword_score: float

    math_symbol_count: int

    line_count: int
    ocr_confidence_avg: float

    heading_candidates: List[str]


# ----------------------------------------------------
# Main analyzer
# ----------------------------------------------------

def analyze(image: np.ndarray,
            min_confidence: float = 0.3) -> LayoutResult:
    """
    Run EasyOCR and extract layout signals.
    """

    try:
        reader = _get_reader()
        results = reader.readtext(image)

    except Exception as e:
        return _empty_result(str(e))

    # Filter low confidence
    filtered = [
        (bbox, text, conf)
        for bbox, text, conf in results
        if conf >= min_confidence
    ]

    if not filtered:
        return _empty_result("no text detected")

    tokens = [text.strip() for _, text, _ in filtered]
    full_text = " ".join(tokens)

    avg_confidence = float(
        np.mean([conf for _, _, conf in filtered])
    )

    # ------------------------------------------------
    # Text density
    # ------------------------------------------------

    h, w = image.shape[:2]
    image_area = h * w

    text_area = 0

    for bbox, _, _ in filtered:

        pts = np.array(bbox)

        x_min = pts[:, 0].min()
        x_max = pts[:, 0].max()

        y_min = pts[:, 1].min()
        y_max = pts[:, 1].max()

        text_area += (x_max - x_min) * (y_max - y_min)

    text_density = min(1.0, text_area / (image_area + 1e-6))

    # ------------------------------------------------
    # Keyword scoring
    # ------------------------------------------------

    lower_tokens = {
        t.lower().strip(".,;:()[]")
        for t in tokens
    }

    circuit_hits = len(lower_tokens & CIRCUIT_KEYWORDS)
    graph_hits = len(lower_tokens & GRAPH_KEYWORDS)
    flowchart_hits = len(lower_tokens & FLOWCHART_KEYWORDS)
    slide_hits = len(lower_tokens & SLIDE_KEYWORDS)

    token_norm = max(3, len(tokens) / 10)

    circuit_score = min(1.0, circuit_hits / token_norm)
    graph_score = min(1.0, graph_hits / token_norm)
    flowchart_score = min(1.0, flowchart_hits / token_norm)
    slide_score = min(1.0, slide_hits / token_norm)

    # ------------------------------------------------
    # Math detection
    # ------------------------------------------------

    has_equations = (
        bool(EQUATION_PATTERN.search(full_text))
        or any(c in full_text for c in MATH_SYMBOLS)
    )

    math_symbol_count = sum(
        1 for c in full_text if c in MATH_SYMBOLS
    )

    # ------------------------------------------------
    # Axis detection
    # ------------------------------------------------

    lower_full = full_text.lower()

    has_axis_labels = any(
        kw in lower_full
        for kw in [
            "x-axis",
            "y-axis",
            "xlabel",
            "ylabel",
            "frequency",
            "amplitude",
            "time ("
        ]
    )

    # ------------------------------------------------
    # Heading candidates
    # ------------------------------------------------

    sorted_by_len = sorted(
        filtered,
        key=lambda x: len(x[1]),
        reverse=True
    )

    heading_candidates = [
        text
        for _, text, conf in sorted_by_len[:3]
        if conf > 0.6
    ]

    # ------------------------------------------------
    # Keyword extraction
    # ------------------------------------------------

    keywords = [
        t for t in tokens
        if len(t) > 3
        and t.lower() not in {
            "with", "this", "that",
            "from", "have", "been"
        }
    ][:20]

    # ------------------------------------------------
    # Line count estimate
    # ------------------------------------------------

    y_centers = []

    for bbox, _, _ in filtered:

        pts = np.array(bbox)

        y_centers.append(
            float(pts[:, 1].mean())
        )

    y_centers.sort()

    line_count = 1

    for i in range(1, len(y_centers)):

        if y_centers[i] - y_centers[i - 1] > 12:
            line_count += 1

    # ------------------------------------------------
    # Return result
    # ------------------------------------------------

    return LayoutResult(
        extracted_text=full_text,
        raw_tokens=tokens,
        text_density=round(text_density, 4),
        keywords=keywords,
        has_equations=has_equations,
        has_axis_labels=has_axis_labels,
        circuit_keyword_score=round(circuit_score, 4),
        graph_keyword_score=round(graph_score, 4),
        flowchart_keyword_score=round(flowchart_score, 4),
        slide_keyword_score=round(slide_score, 4),
        math_symbol_count=math_symbol_count,
        line_count=line_count,
        ocr_confidence_avg=round(avg_confidence, 4),
        heading_candidates=heading_candidates,
    )


# ----------------------------------------------------
# Empty fallback
# ----------------------------------------------------

def _empty_result(reason: str = "") -> LayoutResult:

    return LayoutResult(
        extracted_text=f"[OCR unavailable: {reason}]",
        raw_tokens=[],
        text_density=0.0,
        keywords=[],
        has_equations=False,
        has_axis_labels=False,
        circuit_keyword_score=0.0,
        graph_keyword_score=0.0,
        flowchart_keyword_score=0.0,
        slide_keyword_score=0.0,
        math_symbol_count=0,
        line_count=0,
        ocr_confidence_avg=0.0,
        heading_candidates=[],
    )