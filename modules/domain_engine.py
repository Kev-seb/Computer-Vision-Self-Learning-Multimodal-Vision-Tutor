"""
SLMVT — Domain Engine Module
Determines and LOCKS the final academic domain.
"""

from dataclasses import dataclass
from typing import Dict, List

from modules.structural_classifier import ClassificationResult
from modules.layout_analyzer import LayoutResult


DOMAIN_DISPLAY_NAMES = {
    "lecture_slide": "Lecture Slide / Educational Document",
    "digital_circuit": "Digital Electronics / Circuit Diagram",
    "graph_plot": "Signal Graph / Data Plot",
    "flowchart": "Flowchart / Process Diagram",
    "math_derivation": "Mathematical Derivation / Formula Sheet",
    "photograph": "Photograph / Real-World Object",
    "block_diagram": "Block Diagram / System Architecture",
    "scientific_diagram": "Scientific Diagram",
    "neural_network": "Neural Network Architecture Diagram",
}

DOMAIN_SUBJECTS = {
    "lecture_slide": "Computer Science / Engineering",
    "digital_circuit": "Digital Electronics / Computer Engineering",
    "graph_plot": "Signal Processing / Data Analysis",
    "flowchart": "Software Engineering / Algorithms",
    "math_derivation": "Mathematics / Physics",
    "photograph": "Scientific / Engineering Equipment",
    "block_diagram": "Systems Engineering / Control Systems",
    "scientific_diagram": "Biology / Chemistry / Physics",
    "neural_network": "Machine Learning / Artificial Intelligence",
}


@dataclass
class DomainLock:
    locked_domain: str
    display_name: str
    subject_area: str
    confidence: float
    evidence: List[str]
    structural_scores: Dict[str, float]
    ocr_signals: Dict[str, float]
    override_reason: str


def lock_domain(structural: ClassificationResult,
                layout: LayoutResult) -> DomainLock:

    evidence = []
    f = structural.feature_values
    struct_scores = structural.structural_scores
    struct_domain = structural.domain_guess
    struct_conf = structural.confidence_score

    final_domain = None
    override_reason = "structural_default"
    base_confidence = struct_conf

    # ------------------------------
    # Circuit detection
    # ------------------------------
    if layout.circuit_keyword_score >= 0.4:

        final_domain = "digital_circuit"
        override_reason = "ocr_circuit_keywords"
        base_confidence = min(1.0, layout.circuit_keyword_score + 0.3)

        evidence.append(f"Circuit keywords detected ({layout.circuit_keyword_score:.2f})")

    # ------------------------------
    # Graph detection
    # ------------------------------
    elif (
        layout.has_axis_labels
        or layout.graph_keyword_score >= 0.3
        or (
            f.get("grid_score", 0) > 0.25
            and f.get("curve_presence", 0) > 0.02
        )
    ):

        final_domain = "graph_plot"
        override_reason = "graph_structure_detected"

        base_confidence = min(
            1.0,
            max(layout.graph_keyword_score, 0.4) + 0.2
        )

        evidence.append(
            f"Graph signals grid={f.get('grid_score',0):.2f} "
            f"curve={f.get('curve_presence',0):.3f}"
        )

    # ------------------------------
    # Flowchart detection
    # ------------------------------
    elif (
        layout.flowchart_keyword_score >= 0.3
        or (
            f.get("rect_count", 0) >= 4
            and f.get("arrow_indicator", 0) > 0.15
            and f.get("vertical_line_count", 0)
            > f.get("horizontal_line_count", 0)
        )
    ):

        final_domain = "flowchart"
        override_reason = "arrow_based_process_structure"

        base_confidence = min(
            1.0,
            max(layout.flowchart_keyword_score, 0.4) + 0.2
        )

        evidence.append(
            f"Flowchart arrows={f.get('arrow_indicator',0):.2f}"
        )

    # ------------------------------
    # Neural network diagrams
    # ------------------------------
    elif (
        f.get("circle_count", 0) > 8
        and f.get("horizontal_line_count", 0) > 10
        and layout.text_density < 0.02
    ):

        final_domain = "neural_network"
        override_reason = "node_connection_pattern"
        base_confidence = 0.75

        evidence.append(
            f"Node network pattern circles={f.get('circle_count',0)}"
        )

    # ------------------------------
    # Mathematical derivations
    # ------------------------------
    elif (
        layout.has_equations
        and layout.math_symbol_count >= 2
    ):

        final_domain = "math_derivation"
        override_reason = "equation_detection"
        base_confidence = min(1.0, 0.5 + layout.math_symbol_count / 20)

        evidence.append("Mathematical expressions detected")

    # ------------------------------
    # Lecture slides
    # ------------------------------
    elif layout.text_density >= 0.06:

        final_domain = "lecture_slide"
        override_reason = "high_text_density"
        base_confidence = min(1.0, layout.text_density + 0.4)

        evidence.append(f"text_density={layout.text_density:.3f}")

    # ------------------------------
    # Block diagrams
    # ------------------------------
    elif (
        f.get("rect_count", 0) >= 6
        and f.get("color_variance", 1) < 0.3
    ):

        final_domain = "block_diagram"
        override_reason = "rectangular_system_structure"
        base_confidence = min(1.0, f.get("rect_count", 0) / 15 + 0.3)

        evidence.append(
            f"Rectangles={f.get('rect_count',0)}"
        )

    # ------------------------------
    # Scientific diagrams
    # ------------------------------
    elif (
        f.get("circle_count", 0) >= 6
        and f.get("curve_presence", 0) > 0.02
    ):

        final_domain = "scientific_diagram"
        override_reason = "curves_and_circles"

        base_confidence = min(1.0, f.get("circle_count", 0) / 8 + 0.3)

    # ------------------------------
    # Photographs
    # ------------------------------
    elif f.get("color_variance", 0) > 0.5:

        final_domain = "photograph"
        override_reason = "color_variance"

        base_confidence = min(1.0, f.get("color_variance", 0))

    # ------------------------------
    # Default fallback
    # ------------------------------
    if final_domain is None:

        final_domain = struct_domain
        override_reason = "structural_classifier"

        evidence.append(
            f"structural_classifier={struct_domain}"
        )

    return DomainLock(
        locked_domain=final_domain,
        display_name=DOMAIN_DISPLAY_NAMES.get(final_domain, final_domain),
        subject_area=DOMAIN_SUBJECTS.get(final_domain, "Academic Content"),
        confidence=round(base_confidence, 4),
        evidence=evidence,
        structural_scores=struct_scores,
        ocr_signals={},
        override_reason=override_reason,
    )