"""
SLMVT — Web Server
Serves the UI and exposes the analysis API.
"""

import os
import sys
import json
import tempfile
from pathlib import Path

import numpy as np
from flask import Flask, request, jsonify, send_from_directory

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline import run as pipeline_run


# --------------------------------------------------
# Flask App
# --------------------------------------------------

app = Flask(__name__, static_folder="static")


# --------------------------------------------------
# JSON serializer (fix numpy types)
# --------------------------------------------------

def convert_numpy(obj):

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    return obj


# --------------------------------------------------
# Backend mapping
# --------------------------------------------------

BACKEND_MAP = {
    "LLaVA-1.5-7B (GPU)": "ollama_llava",
    "llava": "ollama_llava",
    "ollama_llava": "ollama_llava",
    "text_only": "text_only",
    "rule_based": "rule_based"
}


# --------------------------------------------------
# Routes
# --------------------------------------------------

@app.route("/")
def index():
    """Serve frontend UI"""
    return send_from_directory("static", "index.html")


# --------------------------------------------------
# Analyze endpoint
# --------------------------------------------------

@app.route("/analyze", methods=["POST"])
def analyze():

    try:

        # -----------------------------
        # Validate image
        # -----------------------------

        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        image_file = request.files["image"]

        if image_file.filename == "":
            return jsonify({"error": "Empty filename"}), 400

        # -----------------------------
        # Detect backend
        # -----------------------------

        backend = None

        # Form data
        if request.form:
            backend = request.form.get("backend")

        # JSON payload
        if not backend and request.is_json:
            backend = request.json.get("backend")

        # Default backend
        if not backend:
            backend = "ollama_llava"

        # Normalize backend names
        backend = BACKEND_MAP.get(backend, "ollama_llava")

        # -----------------------------
        # Save image
        # -----------------------------

        suffix = Path(image_file.filename).suffix or ".jpg"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:

            image_file.save(tmp.name)
            image_path = tmp.name

        # -----------------------------
        # Run pipeline
        # -----------------------------

        result = pipeline_run(
            image_path,
            model_backend=backend,
            verbose=False
        )

        # -----------------------------
        # Fix numpy serialization
        # -----------------------------

        result = json.loads(json.dumps(result, default=convert_numpy))

        return jsonify(result)

    except Exception as e:

        return jsonify({
            "status": "pipeline_failed",
            "error": str(e)
        }), 500

    finally:

        if "image_path" in locals() and os.path.exists(image_path):
            os.remove(image_path)


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.route("/health")
def health():

    return jsonify({
        "status": "ok",
        "service": "SLMVT",
        "version": "1.0.0"
    })


# --------------------------------------------------
# Start server
# --------------------------------------------------

if __name__ == "__main__":

    print()
    print("====================================")
    print(" SLMVT Server Starting")
    print(" http://localhost:5000")
    print("====================================")
    print()

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )