"""
SLMVT — Main Pipeline
Orchestrates the full image analysis pipeline:
IMAGE → Structural Analysis → OCR Layout → Domain Lock → LLM Reasoning → JSON Output
"""

import json
import time
from dataclasses import dataclass, asdict
from typing import Optional
import numpy as np
import cv2

from modules.structural_classifier import classify as structural_classify
from modules.layout_analyzer import analyze as layout_analyze
from modules.domain_engine import lock_domain
from modules.academic_reasoner import reason


@dataclass
class PipelineResult:
    # Top-level output (matches spec)
    subject_area: str
    concept_name: str
    explanation: str
    learning_points: list
    confidence: float
    domain_evidence: list
    # Extended metadata
    locked_domain: str
    display_name: str
    structural_domain_guess: str
    structural_scores: dict
    ocr_text: str
    ocr_keywords: list
    model_used: str
    processing_time_ms: int
    pipeline_version: str = "1.0.0"


def run(
    image_input,
    model_backend: str = "transformers_llava",
    verbose: bool = False,
) -> dict:
    """
    Run the full SLMVT pipeline on an image.
    
    Args:
        image_input: numpy array (BGR), file path string, or bytes
        model_backend: 'transformers_llava' | 'ollama_llava' | 'text_only'
        verbose: print stage timings
    
    Returns:
        dict conforming to the SLMVT output specification
    """
    t_start = time.monotonic()

    # --- Load image ---
    image = _load_image(image_input)
    if image is None:
        return _error_result("Failed to load image")

    if verbose:
        print(f"[SLMVT] Image loaded: {image.shape}")

    # --- Stage 1: Structural Classification ---
    t1 = time.monotonic()
    structural_result = structural_classify(image)
    if verbose:
        print(f"[SLMVT] Structural: {structural_result.domain_guess} "
              f"(conf={structural_result.confidence_score:.3f}) "
              f"in {(time.monotonic()-t1)*1000:.0f}ms")

    # --- Stage 2: Layout & OCR Analysis ---
    t2 = time.monotonic()
    layout_result = layout_analyze(image)
    if verbose:
        print(f"[SLMVT] OCR: {len(layout_result.raw_tokens)} tokens, "
              f"density={layout_result.text_density:.3f} "
              f"in {(time.monotonic()-t2)*1000:.0f}ms")

    # --- Stage 3: Domain Lock ---
    t3 = time.monotonic()
    domain_lock = lock_domain(structural_result, layout_result)
    if verbose:
        print(f"[SLMVT] Domain LOCKED: {domain_lock.locked_domain} "
              f"(conf={domain_lock.confidence:.3f}, reason={domain_lock.override_reason}) "
              f"in {(time.monotonic()-t3)*1000:.0f}ms")

    # --- Stage 4: LLM Reasoning ---
    t4 = time.monotonic()
    reasoning = reason(image, domain_lock, layout_result, model_backend=model_backend)
    if verbose:
        print(f"[SLMVT] Reasoning: '{reasoning.concept_name}' "
              f"via {reasoning.model_used} "
              f"in {(time.monotonic()-t4)*1000:.0f}ms")

    total_ms = int((time.monotonic() - t_start) * 1000)

    result = PipelineResult(
        subject_area=domain_lock.subject_area,
        concept_name=reasoning.concept_name,
        explanation=reasoning.explanation,
        learning_points=reasoning.learning_points,
        confidence=round((domain_lock.confidence + reasoning.confidence) / 2, 4),
        domain_evidence=domain_lock.evidence,
        locked_domain=domain_lock.locked_domain,
        display_name=domain_lock.display_name,
        structural_domain_guess=structural_result.domain_guess,
        structural_scores=structural_result.structural_scores,
        ocr_text=layout_result.extracted_text[:2000],
        ocr_keywords=layout_result.keywords,
        model_used=reasoning.model_used,
        processing_time_ms=total_ms,
    )

    return asdict(result)


def _load_image(image_input) -> Optional[np.ndarray]:
    """Load image from numpy array, file path, or bytes."""
    if isinstance(image_input, np.ndarray):
        return image_input
    elif isinstance(image_input, str):
        img = cv2.imread(image_input)
        return img
    elif isinstance(image_input, (bytes, bytearray)):
        arr = np.frombuffer(image_input, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return None


def _error_result(msg: str) -> dict:
    return {
        "subject_area": "unknown",
        "concept_name": "Error",
        "explanation": msg,
        "learning_points": [],
        "confidence": 0.0,
        "domain_evidence": [msg],
        "locked_domain": "unknown",
        "display_name": "Unknown",
        "error": True,
    }
