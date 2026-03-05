"""
SLMVT — Pipeline Test Suite
Tests the deterministic CV pipeline without requiring GPU or LLM.

Usage:
  python test_pipeline.py
"""

import sys
import os
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.structural_classifier import classify, extract_features
from modules.layout_analyzer import analyze, _empty_result
from modules.domain_engine import lock_domain


def make_bright_slide():
    """Simulate a bright lecture slide with text-like content."""
    img = np.ones((600, 900, 3), dtype=np.uint8) * 245
    # Add horizontal lines (text rows)
    for y in range(80, 500, 30):
        cv2.line(img, (60, y), (840, y), (30, 30, 30), 2)
    # Add a title-like dark bar
    cv2.rectangle(img, (0, 0), (900, 60), (40, 40, 120), -1)
    cv2.putText(img, "Introduction to Digital Systems", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def make_circuit():
    """Simulate a circuit diagram: white bg, rectangles, wires."""
    img = np.ones((500, 700, 3), dtype=np.uint8) * 250
    boxes = [(100, 100, 200, 180), (300, 100, 400, 180),
             (500, 100, 600, 180), (100, 280, 200, 360),
             (300, 280, 400, 360), (500, 280, 600, 360)]
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)
    # Horizontal connecting wires
    for y in [140, 200, 320]:
        cv2.line(img, (50, y), (650, y), (0, 0, 0), 1)
    # Vertical wires
    for x in [150, 350, 550]:
        cv2.line(img, (x, 180), (x, 280), (0, 0, 0), 1)
    return img


def make_graph():
    """Simulate a signal/data graph with axes and a curve."""
    img = np.ones((500, 700, 3), dtype=np.uint8) * 255
    # Axes
    cv2.line(img, (80, 420), (640, 420), (0, 0, 0), 2)   # x-axis
    cv2.line(img, (80, 30),  (80, 420), (0, 0, 0), 2)    # y-axis
    # Grid lines
    for x in range(160, 640, 80):
        cv2.line(img, (x, 30), (x, 420), (200, 200, 200), 1)
    for y in range(60, 420, 60):
        cv2.line(img, (80, y), (640, y), (200, 200, 200), 1)
    # Sine curve
    pts = []
    for px in range(80, 640):
        t = (px - 80) / 560.0 * 4 * np.pi
        py = int(225 - 150 * np.sin(t))
        pts.append((px, py))
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i+1], (0, 0, 200), 2)
    return img


def make_flowchart():
    """Simulate a flowchart with boxes, diamonds, and arrows."""
    img = np.ones((600, 500, 3), dtype=np.uint8) * 255
    # Boxes
    for (x1, y1, x2, y2) in [(175, 30, 325, 90), (175, 150, 325, 210),
                               (175, 270, 325, 330), (175, 390, 325, 450)]:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)
    # Diamonds (via polylines)
    for cy in [120, 240, 360]:
        pts = np.array([[250, cy-25], [310, cy], [250, cy+25], [190, cy]], np.int32)
        cv2.polylines(img, [pts], True, (0, 0, 0), 2)
    # Arrows (vertical connecting lines with arrowheads)
    for y in [90, 210, 330]:
        cv2.arrowedLine(img, (250, y), (250, y+60), (0, 0, 0), 2, tipLength=0.15)
    return img


def test_structural(name, image):
    result = classify(image)
    print(f"  [{name}] domain_guess={result.domain_guess} conf={result.confidence_score:.3f}")
    scores = sorted(result.structural_scores.items(), key=lambda x: x[1], reverse=True)
    print(f"    Top-3: {scores[0]}, {scores[1]}, {scores[2]}")
    return result


def test_domain_lock(name, struct_result, layout_result):
    lock = lock_domain(struct_result, layout_result)
    print(f"  [{name}] LOCKED={lock.locked_domain} conf={lock.confidence:.3f} reason={lock.override_reason}")
    return lock


def main():
    print("=" * 60)
    print("  SLMVT — Pipeline Unit Tests (no LLM required)")
    print("=" * 60)

    test_images = [
        ("lecture_slide",  make_bright_slide()),
        ("digital_circuit", make_circuit()),
        ("graph_plot",     make_graph()),
        ("flowchart",      make_flowchart()),
    ]

    print("\n[1] Structural Classifier Tests")
    struct_results = {}
    for name, img in test_images:
        struct_results[name] = test_structural(name, img)

    print("\n[2] Layout Analyzer Tests (empty fallback, no GPU)")
    layout_results = {}
    for name, _ in test_images:
        layout_results[name] = _empty_result("test_mode_no_gpu")
        print(f"  [{name}] layout fallback OK")

    print("\n[3] Domain Lock Tests")
    passed = 0
    for name, _ in test_images:
        lock = test_domain_lock(name, struct_results[name], layout_results[name])
        if lock.locked_domain == name:
            print(f"  ✓ {name}: correct")
            passed += 1
        else:
            print(f"  ✗ {name}: expected '{name}', got '{lock.locked_domain}'")

    print(f"\n[Summary] {passed}/{len(test_images)} domain locks correct")
    print("=" * 60)

    if passed < len(test_images):
        sys.exit(1)
    print("All tests passed.")


if __name__ == "__main__":
    main()
