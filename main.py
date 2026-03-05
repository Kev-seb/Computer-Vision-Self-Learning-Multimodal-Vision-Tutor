"""
SLMVT — CLI Entry Point
Usage:
  python main.py --image path/to/image.png
  python main.py --image path/to/image.png --backend ollama_llava
  python main.py --image path/to/image.png --backend text_only --verbose
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline import run


def main():
    parser = argparse.ArgumentParser(
        description="SLMVT — Self-Learning Multimodal Vision Tutor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --image lecture.png
  python main.py --image circuit.jpg --backend ollama_llava --verbose
  python main.py --image math.png --backend text_only --output result.json

Backends:
  transformers_llava  : LLaVA-1.5-7B via HuggingFace (default, needs GPU)
  ollama_llava        : LLaVA via local Ollama server
  text_only           : TinyLlama text-only (no image understanding, fast)
        """,
    )
    parser.add_argument("--image", required=True, help="Path to academic image")
    parser.add_argument(
        "--backend",
        default="transformers_llava",
        choices=["transformers_llava", "ollama_llava", "text_only"],
        help="LLM backend to use for reasoning",
    )
    parser.add_argument("--verbose", action="store_true", help="Print pipeline stage timings")
    parser.add_argument("--output", default=None, help="Save JSON result to file")
    parser.add_argument("--pretty", action="store_true", default=True,
                        help="Pretty-print JSON output")

    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"ERROR: Image file not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  SLMVT — Self-Learning Multimodal Vision Tutor")
    print(f"{'='*60}")
    print(f"  Image  : {args.image}")
    print(f"  Backend: {args.backend}")
    print(f"{'='*60}\n")

    result = run(args.image, model_backend=args.backend, verbose=args.verbose)

    # Pretty print key results
    print(f"\n{'='*60}")
    print(f"  ANALYSIS RESULT")
    print(f"{'='*60}")
    print(f"  Subject Area  : {result.get('subject_area', 'N/A')}")
    print(f"  Concept       : {result.get('concept_name', 'N/A')}")
    print(f"  Domain Locked : {result.get('display_name', 'N/A')}")
    print(f"  Confidence    : {result.get('confidence', 0):.1%}")
    print(f"  Model Used    : {result.get('model_used', 'N/A')}")
    print(f"  Time (ms)     : {result.get('processing_time_ms', 'N/A')}")
    print(f"\n  EXPLANATION:")
    print(f"  {'-'*56}")
    explanation = result.get('explanation', '')
    for line in explanation.split('\n'):
        print(f"  {line}")
    
    if result.get('learning_points'):
        print(f"\n  KEY LEARNING POINTS:")
        for i, pt in enumerate(result['learning_points'], 1):
            print(f"  {i}. {pt}")

    print(f"\n  DOMAIN EVIDENCE:")
    for ev in result.get('domain_evidence', [])[:4]:
        print(f"  • {ev}")
    print(f"{'='*60}\n")

    # JSON output
    indent = 2 if args.pretty else None
    json_str = json.dumps(result, indent=indent, ensure_ascii=False)

    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(json_str)
        print(f"Result saved to: {args.output}")
    else:
        print("\nFull JSON Output:")
        print(json_str)


if __name__ == "__main__":
    main()
