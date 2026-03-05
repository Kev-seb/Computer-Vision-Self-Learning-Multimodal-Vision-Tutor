"""
SLMVT — Academic Reasoner Module (Improved)

Improvements:
- Forces specific concept identification
- Enforces visual reasoning
- Faster RTX 4060 inference settings
- Robust JSON parsing
- Removed template duplication bug
"""

import base64
import json
import re
import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import cv2

from modules.domain_engine import DomainLock
from modules.layout_analyzer import LayoutResult

logger = logging.getLogger("SLMVT.Reasoner")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "llava-llama3:8b"
OLLAMA_TIMEOUT = 120

TEXT_ONLY_DOMAINS = {"math_derivation"}

# ─────────────────────────────────────────────
# OUTPUT STRUCTURE
# ─────────────────────────────────────────────

@dataclass
class ReasoningResult:
    concept_name: str
    explanation: str
    learning_points: List[str]
    confidence: float
    model_used: str
    raw_response: str


# ─────────────────────────────────────────────
# DOMAIN REASONING PROCEDURES
# ─────────────────────────────────────────────

DOMAIN_PROCEDURES = {

"block_diagram": """
1. Identify every block and read its label.
2. Trace arrows to determine signal flow.
3. Identify system inputs and outputs.
4. Detect feedback loops or control paths.
5. Determine the overall system architecture.
6. Identify what engineering system this diagram represents.
""",

"digital_circuit": """
1. Identify all logic gates or components.
2. Read signal labels and pin names.
3. Trace how inputs propagate through gates.
4. Determine the logical function performed.
5. Identify the specific circuit type.
""",

"graph_plot": """
1. Read x-axis and y-axis labels and units.
2. Identify plotted variables.
3. Analyze curve shape and trends.
4. Identify peaks, slopes, oscillations.
5. Determine the relationship between variables.
""",

"flowchart": """
1. Identify the start node.
2. List process steps in order.
3. Identify decision points.
4. Follow YES/NO branches.
5. Identify loops.
6. Determine the algorithm represented.
""",

"lecture_slide": """
1. Read the slide title.
2. Extract key bullet points.
3. Identify diagrams or figures.
4. Determine the core concept taught.
""",

"math_derivation": """
1. Identify the mathematical domain.
2. Read the starting equation.
3. Follow each transformation step.
4. Determine the derived result.
5. Identify the theorem or formula derived.
""",

"scientific_diagram": """
1. Identify labeled structures.
2. Read annotations.
3. Determine the scientific system shown.
4. Explain relationships between components.
""",

"photograph": """
1. Identify the main object or equipment.
2. Read any visible labels.
3. Determine the engineering/scientific context.
4. Explain the object's purpose.
"""
}

DEFAULT_PROCEDURE = """
1. Identify the main visual elements.
2. Determine how they interact.
3. Infer the academic concept represented.
"""


# ─────────────────────────────────────────────
# PROMPT BUILDER
# ─────────────────────────────────────────────

def _build_prompt(domain_lock: DomainLock, layout: LayoutResult) -> str:

    ocr_text = layout.extracted_text or "[no text detected]"

    evidence_lines = "\n".join(f"- {e}" for e in domain_lock.evidence[:4])
    procedure = DOMAIN_PROCEDURES.get(domain_lock.locked_domain, DEFAULT_PROCEDURE)

    return f"""
You are an AI component in an academic image analysis pipeline.

The domain classification has already been determined by earlier stages.
You must explain the concept within this domain only.

------------------------------------------------
DOMAIN CLASSIFICATION
------------------------------------------------

Domain: {domain_lock.display_name}
Subject area: {domain_lock.subject_area}

Structural signals:
{evidence_lines}

OCR text detected:
{ocr_text[:1200]}

------------------------------------------------
CONCEPT IDENTIFICATION
------------------------------------------------

Before explaining the image, identify the MOST SPECIFIC concept.

Examples:

Bad:
"Block Diagram"

Good:
"Closed Loop Feedback Control System"

Bad:
"Digital Circuit"

Good:
"Full Adder Using NAND Gates"

Your concept_name must describe the actual concept shown.

------------------------------------------------
VISUAL ANALYSIS REQUIREMENT
------------------------------------------------

Your explanation must reference visual elements visible in the image:

- blocks
- arrows
- gates
- curves
- axes
- labeled components

If OCR text is missing, rely entirely on visual structure.

------------------------------------------------
REASONING PROCEDURE
------------------------------------------------

{procedure}

------------------------------------------------
OUTPUT FORMAT
------------------------------------------------

Respond ONLY with valid JSON:

{{
 "concept_name": "specific concept name (max 10 words)",
 "explanation": "3–4 paragraphs explaining the concept shown in the image",
 "learning_points": [
  "important takeaway from this diagram",
  "another key concept illustrated",
  "practical insight related to the system",
  "important engineering principle demonstrated"
 ]
}}
"""


# ─────────────────────────────────────────────
# JSON PARSER
# ─────────────────────────────────────────────

def _parse_response(raw: str):

    try:
        clean = re.sub(r'```json|```', '', raw).strip()
        clean = clean.replace("\n", " ")

        match = re.search(r"\{.*\}", clean)

        if match:
            data = json.loads(match.group())

            return (
                data.get("concept_name", "Academic Concept"),
                data.get("explanation", raw),
                data.get("learning_points", [])
            )

    except Exception:
        pass

    return ("Academic Concept", raw, [])


# ─────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────

def reason(
    image: np.ndarray,
    domain_lock: DomainLock,
    layout: LayoutResult,
    model_backend: str = "ollama_llava",
):

    if domain_lock.locked_domain in TEXT_ONLY_DOMAINS:
        return _reason_text_only(
            _build_prompt(domain_lock, layout),
            domain_lock
        )

    if model_backend == "ollama_llava":
        return _reason_ollama(image, domain_lock, layout)

    return _reason_text_only(
        _build_prompt(domain_lock, layout),
        domain_lock
    )


# ─────────────────────────────────────────────
# OLLAMA BACKEND
# ─────────────────────────────────────────────

def _reason_ollama(image, domain_lock, layout):

    try:
        import requests

        _, buf = cv2.imencode(".jpg", image)
        img_b64 = base64.b64encode(buf.tobytes()).decode()

        payload = {
            "model": OLLAMA_MODEL,
            "prompt": _build_prompt(domain_lock, layout),
            "images": [img_b64],
            "stream": False,
            "options": {

                # RTX 4060 optimized
                "temperature": 0.1,
                "num_predict": 600,
                "num_ctx": 4096,
                "num_gpu": 1,
                "top_p": 0.9,
                "repeat_penalty": 1.1
            }
        }

        resp = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json=payload,
            timeout=OLLAMA_TIMEOUT
        )

        resp.raise_for_status()

        raw = resp.json()["response"]

        concept, explanation, points = _parse_response(raw)

        return ReasoningResult(
            concept,
            explanation,
            points,
            domain_lock.confidence,
            f"Ollama/{OLLAMA_MODEL}",
            raw
        )

    except Exception as e:

        logger.warning(f"Ollama failed: {e}")

        return _rule_based_explanation(domain_lock, layout)


# ─────────────────────────────────────────────
# TEXT ONLY BACKEND
# ─────────────────────────────────────────────

def _reason_text_only(prompt, domain_lock):

    return ReasoningResult(
        domain_lock.display_name,
        "Explanation generated without vision model.",
        ["Fallback explanation"],
        0.5,
        "text_only",
        prompt
    )


# ─────────────────────────────────────────────
# RULE BASED FALLBACK
# ─────────────────────────────────────────────

def _rule_based_explanation(domain_lock, layout):

    explanation = f"""
This image represents a {domain_lock.display_name} in {domain_lock.subject_area}.
The diagram contains structural components consistent with this domain classification.
The explanation is generated using rule-based domain templates because the language model was unavailable.
"""

    return ReasoningResult(
        domain_lock.display_name,
        explanation,
        [
            f"Domain: {domain_lock.display_name}",
            f"Subject: {domain_lock.subject_area}",
            "Generated using rule-based fallback"
        ],
        0.5,
        "rule_based",
        explanation
    )