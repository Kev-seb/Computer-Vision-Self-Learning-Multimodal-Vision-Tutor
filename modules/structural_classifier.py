"""
SLMVT — Structural Classifier Module
Deterministic computer vision structure detection using OpenCV.
No ML models used — only feature extraction.
"""

import cv2
import numpy as np
from dataclasses import dataclass, asdict
from typing import Dict, Any


# -------------------------------------------------------
# Feature dataclass
# -------------------------------------------------------

@dataclass
class StructuralFeatures:

    edge_density: float

    horizontal_line_count: int
    vertical_line_count: int
    diagonal_line_count: int

    rect_count: int
    circle_count: int

    background_brightness: float
    text_region_ratio: float

    color_variance: float
    curve_presence: float

    grid_score: float

    connected_component_count: int

    arrow_indicator: float
    symbol_density: float


# -------------------------------------------------------
# Classification output
# -------------------------------------------------------

@dataclass
class ClassificationResult:

    domain_guess: str
    confidence_score: float

    feature_values: Dict[str, Any]
    structural_scores: Dict[str, float]


# -------------------------------------------------------
# Feature Extraction
# -------------------------------------------------------

def extract_features(image: np.ndarray) -> StructuralFeatures:

    if len(image.shape) == 3:

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    else:

        gray = image.copy()
        hsv = None

    h, w = gray.shape
    total_pixels = h * w

    # -----------------------------
    # Edge detection
    # -----------------------------

    edges = cv2.Canny(gray, 40, 120)

    edge_density = float(np.count_nonzero(edges)) / total_pixels


    # -----------------------------
    # Line detection
    # -----------------------------

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=30,
        minLineLength=25,
        maxLineGap=8
    )

    h_lines = 0
    v_lines = 0
    d_lines = 0

    if lines is not None:

        for line in lines:

            x1, y1, x2, y2 = line[0]

            dx = abs(x2 - x1)
            dy = abs(y2 - y1)

            if dx == 0 and dy == 0:
                continue

            angle = np.degrees(np.arctan2(dy, dx))

            if angle < 15 or angle > 165:
                h_lines += 1

            elif 75 < angle < 105:
                v_lines += 1

            else:
                d_lines += 1


    # -----------------------------
    # Shape detection
    # -----------------------------

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    rect_count = 0
    circle_count = 0

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area < 120:
            continue

        peri = cv2.arcLength(cnt, True)

        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)

        if len(approx) == 4:

            rect_count += 1

        elif len(approx) > 6:

            if peri > 0:

                circularity = 4 * np.pi * area / (peri ** 2)

                if circularity > 0.7:
                    circle_count += 1


    # -----------------------------
    # Brightness
    # -----------------------------

    background_brightness = float(np.mean(gray)) / 255.0


    # -----------------------------
    # Text region estimate
    # -----------------------------

    _, thresh = cv2.threshold(
        gray,
        200,
        255,
        cv2.THRESH_BINARY_INV
    )

    text_region_ratio = float(np.count_nonzero(thresh)) / total_pixels


    # -----------------------------
    # Color variance
    # -----------------------------

    if hsv is not None:
        color_variance = float(np.std(hsv[:, :, 1])) / 128.0
    else:
        color_variance = 0.0


    # -----------------------------
    # Curve detection
    # -----------------------------

    if lines is not None:

        line_pixels = (h_lines + v_lines + d_lines) * 30

        curve_presence = max(
            0.0,
            float(np.count_nonzero(edges) - line_pixels) /
            (total_pixels + 1e-6)
        )

    else:

        curve_presence = edge_density


    # -----------------------------
    # Grid detection
    # -----------------------------

    row_projection = np.sum(edges, axis=1).astype(float)
    col_projection = np.sum(edges, axis=0).astype(float)

    row_fft = np.abs(np.fft.fft(row_projection))
    col_fft = np.abs(np.fft.fft(col_projection))

    dominant_row = float(
        np.max(row_fft[2:h // 2])
    ) / (np.mean(row_fft[2:h // 2]) + 1e-6)

    dominant_col = float(
        np.max(col_fft[2:w // 2])
    ) / (np.mean(col_fft[2:w // 2]) + 1e-6)

    grid_score = min(
        1.0,
        (dominant_row + dominant_col) / 200
    )


    # -----------------------------
    # Connected components
    # -----------------------------

    _, labels_map = cv2.connectedComponents(thresh)

    connected_component_count = int(labels_map.max())


    # -----------------------------
    # Arrow detection
    # -----------------------------

    arrow_indicator = min(
        1.0,
        d_lines / (max(1, rect_count) * 4 + 1e-6)
    )


    # -----------------------------
    # Symbol density
    # -----------------------------

    small_components = sum(
        1 for cnt in contours
        if 10 < cv2.contourArea(cnt) < 300
    )

    symbol_density = min(
        1.0,
        small_components / 100
    )


    return StructuralFeatures(

        edge_density=edge_density,

        horizontal_line_count=h_lines,
        vertical_line_count=v_lines,
        diagonal_line_count=d_lines,

        rect_count=rect_count,
        circle_count=circle_count,

        background_brightness=background_brightness,
        text_region_ratio=text_region_ratio,

        color_variance=color_variance,
        curve_presence=curve_presence,

        grid_score=grid_score,

        connected_component_count=connected_component_count,

        arrow_indicator=arrow_indicator,
        symbol_density=symbol_density
    )


# -------------------------------------------------------
# Domain scoring
# -------------------------------------------------------

def compute_domain_scores(f: StructuralFeatures) -> Dict[str, float]:

    scores = {}

    # Lecture slide
    rect_penalty = min(0.4, f.rect_count / 20)

    scores["lecture_slide"] = max(
        0.0,
        (
            0.20 * f.background_brightness
            + 0.35 * min(1.0, f.text_region_ratio * 12)
            + 0.25 * min(1.0, f.horizontal_line_count / 15)
            + 0.10 * (1.0 - f.color_variance)
            + 0.10 * (1.0 - min(1.0, f.edge_density * 8))
        ) - rect_penalty
    )

    # Digital circuit
    scores["digital_circuit"] = (

        0.40 * min(1.0, f.rect_count / 8)
        + 0.20 * min(1.0, (f.horizontal_line_count + f.vertical_line_count) / 30)
        + 0.15 * (1.0 - f.color_variance)
        + 0.15 * min(1.0, f.symbol_density * 3)
        + 0.10 * min(1.0, f.connected_component_count / 20)
    )

    # Graph
    rect_penalty_graph = min(0.3, f.rect_count / 10)

    scores["graph_plot"] = max(
        0.0,
        (
            0.30 * min(1.0, f.curve_presence * 20)
            + 0.30 * f.grid_score
            + 0.25 * min(1.0, (f.horizontal_line_count + f.vertical_line_count) / 8)
            + 0.15 * min(1.0, f.edge_density * 6)
        ) - rect_penalty_graph
    )

    # Flowchart
    scores["flowchart"] = (

        0.40 * min(1.0, f.rect_count / 6)
        + 0.30 * min(1.0, f.diagonal_line_count / 8)
        + 0.15 * min(1.0, f.arrow_indicator * 2)
        + 0.15 * min(1.0, f.connected_component_count / 15)
    )

    # Math
    scores["math_derivation"] = (

        0.40 * min(1.0, f.symbol_density * 4)
        + 0.20 * min(1.0, f.text_region_ratio * 6)
        + 0.20 * f.background_brightness
        + 0.20 * (1.0 - min(1.0, f.rect_count / 3))
    )

    # Photograph
    scores["photograph"] = (

        0.45 * f.color_variance
        + 0.25 * (1.0 - f.background_brightness)
        + 0.20 * (1.0 - f.grid_score)
        + 0.10 * min(1.0, f.curve_presence * 3)
    )

    # Block diagram
    scores["block_diagram"] = (

        0.35 * min(1.0, f.rect_count / 6)
        + 0.30 * min(1.0, (f.horizontal_line_count + f.vertical_line_count) / 15)
        + 0.20 * min(1.0, f.connected_component_count / 15)
        + 0.15 * (1.0 - min(1.0, f.diagonal_line_count / 5))
    )

    # Scientific diagram
    scores["scientific_diagram"] = (

        0.30 * min(1.0, f.circle_count / 4)
        + 0.30 * min(1.0, f.curve_presence * 15)
        + 0.20 * f.color_variance
        + 0.20 * min(1.0, f.edge_density * 5)
    )

    return scores


# -------------------------------------------------------
# Final classification
# -------------------------------------------------------

def classify(image: np.ndarray) -> ClassificationResult:

    features = extract_features(image)

    scores = compute_domain_scores(features)

    sorted_domains = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    best_domain, best_score = sorted_domains[0]

    second_score = sorted_domains[1][1]

    margin = best_score - second_score

    confidence = min(
        1.0,
        best_score * (0.5 + margin)
    )

    return ClassificationResult(

        domain_guess=best_domain,

        confidence_score=round(confidence, 4),

        feature_values=asdict(features),

        structural_scores={
            k: round(v, 4)
            for k, v in scores.items()
        }
    )