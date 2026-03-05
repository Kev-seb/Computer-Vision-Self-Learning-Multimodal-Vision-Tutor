"""
SLMVT — Flask API Server
Provides REST endpoints for the web UI and external clients.

Usage:
  pip install flask flask-cors --break-system-packages
  python server.py

  # With LLM backend override:
  SLMVT_BACKEND=text_only python server.py
"""

import base64
import io
import json
import logging
import os
import sys
import time
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import cv2

# Ensure modules are importable
sys.path.insert(0, str(Path(__file__).parent))
from pipeline import run as pipeline_run

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [SLMVT] %(message)s")
logger = logging.getLogger("SLMVT.Server")

BACKEND = os.environ.get("SLMVT_BACKEND", "transformers_llava")


@app.route("/", methods=["GET"])
def index():
    return send_from_directory("static", "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "backend": BACKEND,
        "pipeline_version": "2.0.0",
        "timestamp": time.time(),
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    POST /analyze
    Accepts:
      - multipart/form-data with 'image' file (+ optional 'backend' field)
      - application/json with 'image_base64' key (+ optional 'backend')
    Returns: structured JSON per SLMVT spec
    """
    t_start = time.monotonic()
    try:
        backend = request.form.get("backend") or \
                  (request.json.get("backend") if request.is_json else None) or \
                  BACKEND

        # Load image bytes
        img_bytes = None
        if "image" in request.files:
            img_bytes = request.files["image"].read()
        elif request.is_json and "image_base64" in request.json:
            b64 = request.json["image_base64"]
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            img_bytes = base64.b64decode(b64)
        else:
            return jsonify({"error": "No image provided. Send multipart 'image' or JSON 'image_base64'."}), 400

        # Decode to numpy
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            return jsonify({"error": "Could not decode image. Ensure it is a valid image file."}), 400

        logger.info(f"Analyzing image {image.shape} with backend={backend}")
        result = pipeline_run(image, model_backend=backend, verbose=True)
        result["server_time_ms"] = int((time.monotonic() - t_start) * 1000)
        return jsonify(result)

    except Exception as e:
        logger.exception("Pipeline failed")
        return jsonify({"error": str(e), "status": "pipeline_error"}), 500


@app.route("/domains", methods=["GET"])
def domains():
    """Return the list of supported domains and their metadata."""
    from modules.domain_engine import DOMAIN_DISPLAY_NAMES, DOMAIN_SUBJECTS
    return jsonify({
        k: {"display": v, "subject": DOMAIN_SUBJECTS.get(k, "")}
        for k, v in DOMAIN_DISPLAY_NAMES.items()
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logger.info(f"Starting SLMVT server on port {port} with backend={BACKEND}")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
