# SLMVT — Self-Learning Multimodal Vision Tutor
### Production-Grade Academic Image Reasoning System · v2.0.0

A structured CV + LLM pipeline that analyzes ANY academic image and explains the concept shown — without hallucination.

---

## Architecture

```
IMAGE
  ↓
[1] Structural Vision Analysis    modules/structural_classifier.py
    OpenCV edge detection, line counting,
    rectangle detection, color variance, FFT grid scoring
  ↓
[2] Layout & OCR Analysis         modules/layout_analyzer.py
    EasyOCR text extraction, keyword scoring,
    equation detection, axis label detection
  ↓
[3] Domain Detection Engine       modules/domain_engine.py
    Fuses CV signals + OCR keywords via priority rules
    to determine academic domain
  ↓
[4] Domain Lock  ← LLM CANNOT OVERRIDE THIS
    Deterministically locks the domain before LLM call.
    Prevents hallucination and reclassification.
  ↓
[5] LLM Reasoning                 modules/academic_reasoner.py
    Passes locked domain + extracted text to LLM.
    Supported backends: LLaVA-1.5-7B, Ollama/LLaVA-13B,
    TinyLlama (text-only), rule-based fallback
  ↓
[6] Structured JSON Output
```

---

## Supported Image Types

| Domain | Description |
|--------|-------------|
| `lecture_slide` | Lecture slides, textbook pages, educational documents |
| `digital_circuit` | Logic gates, flip-flops, NAND/NOR circuits, ALUs |
| `graph_plot` | Signal graphs, frequency plots, data visualizations |
| `flowchart` | Algorithm flowcharts, process diagrams, decision trees |
| `math_derivation` | Mathematical proofs, derivations, formula sheets |
| `block_diagram` | System architectures, control systems, block diagrams |
| `scientific_diagram` | Biology, chemistry, physics diagrams |
| `photograph` | Real-world objects, lab equipment, PCB hardware |

---

## Installation

```bash
# 1. Clone / copy the SLMVT directory
cd slmvt/

# 2. Install dependencies
pip install -r requirements.txt --break-system-packages

# For GPU acceleration (RTX 4060 / 8GB VRAM):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 --break-system-packages
```

---

## Usage

### CLI (Command Line)

```bash
# Basic analysis (uses LLaVA-1.5-7B by default)
python main.py --image path/to/circuit.jpg

# With Ollama backend (requires Ollama running locally)
python main.py --image lecture_slide.png --backend ollama_llava

# Fast mode (text-only, no GPU required)
python main.py --image diagram.png --backend text_only --verbose

# Save result to file
python main.py --image math.png --output result.json
```

### Web Server (REST API)

```bash
# Start server on port 5000
python server.py

# With different backend
SLMVT_BACKEND=text_only python server.py

# POST /analyze (multipart form)
curl -X POST http://localhost:5000/analyze \
  -F "image=@circuit.jpg" \
  -F "backend=transformers_llava"

# POST /analyze (JSON + base64)
curl -X POST http://localhost:5000/analyze \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "<base64_data>", "backend": "text_only"}'
```

### Python API

```python
import cv2
from pipeline import run

# From file path
result = run("circuit_diagram.png", verbose=True)
print(result["concept_name"])
print(result["explanation"])

# From numpy array
image = cv2.imread("flowchart.jpg")
result = run(image, model_backend="text_only")

# Output structure
{
  "subject_area": "Digital Electronics / Computer Engineering",
  "concept_name": "4-bit Ripple Carry Adder",
  "explanation": "...",
  "learning_points": ["...", "...", "...", "..."],
  "confidence": 0.87,
  "domain_evidence": ["Circuit keywords detected (score=0.80)", ...],
  "locked_domain": "digital_circuit",
  "display_name": "Digital Electronics / Circuit Diagram",
  "structural_domain_guess": "digital_circuit",
  "structural_scores": {"digital_circuit": 0.82, "flowchart": 0.41, ...},
  "ocr_text": "VCC GND CLK Q ...",
  "ocr_keywords": ["adder", "carry", "sum", "VCC"],
  "model_used": "LLaVA-1.5-7B (4bit)",
  "processing_time_ms": 4200,
  "pipeline_version": "2.0.0"
}
```

---

## Module Reference

### `modules/structural_classifier.py`
Pure OpenCV image feature extraction. No AI/ML.

**Key features extracted:**
- `edge_density` — Canny edge pixel ratio
- `horizontal_line_count`, `vertical_line_count`, `diagonal_line_count` — Hough line detection
- `rect_count` — Rectangular contour detection (circuit boxes, slide frames)
- `circle_count` — Circular contour detection (biology/chemistry)
- `background_brightness` — Mean grayscale luminance
- `text_region_ratio` — Dark pixel density on bright background
- `color_variance` — HSV saturation variance (photographs vs diagrams)
- `curve_presence` — Edge energy not accounted for by lines
- `grid_score` — FFT periodicity (axes/grids)
- `connected_component_count` — Isolated symbol count
- `arrow_indicator` — Diagonal lines relative to rectangle count
- `symbol_density` — Small isolated component count

### `modules/layout_analyzer.py`
EasyOCR text extraction with domain-specific keyword analysis.

### `modules/domain_engine.py`
Rule-based fusion engine. Priority-ordered rules combine CV + OCR signals.

### `modules/academic_reasoner.py`
LLM reasoning with domain-locked prompting. Supports multiple backends.

---

## Hardware Targets

| Hardware | Recommended Backend | Speed |
|----------|---------------------|-------|
| RTX 4060 8GB | `transformers_llava` (4-bit) | ~4-8s |
| RTX 3080 10GB+ | `transformers_llava` (8-bit) | ~3-5s |
| CPU only | `text_only` (TinyLlama) | ~15-30s |
| Local Ollama | `ollama_llava` | ~5-10s |

---

## Design Principles

1. **Deterministic before neural** — CV and OCR run before any LLM call
2. **Domain lock** — LLM receives locked domain; cannot reclassify
3. **Graceful degradation** — Falls back through LLaVA → TinyLlama → rule-based
4. **Modular** — Each stage is an independent, testable module
5. **Zero hallucination budget** — Structural evidence must support every claim

---

## License

MIT — Academic and commercial use permitted.
