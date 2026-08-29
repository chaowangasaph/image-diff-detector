import base64
import os
import time
import tempfile

import cv2
import numpy as np
from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

from diff_detector import compare_images
from log_config import setup_logging, register_request_logging, request_id

app = Flask(__name__)

ACCESS_LOG, RESULT_LOG, APP_LOG = setup_logging("server")
register_request_logging(app, ACCESS_LOG, APP_LOG)

MAX_IMAGE_SIZE = 16 * 1024 * 1024


def encode_image(img_bgr):
    _, buffer = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buffer).decode("utf-8")


def decode_image(b64_str):
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@app.route("/compare", methods=["POST"])
def compare():
    start = time.time()
    try:
        if request.content_type and "application/json" in request.content_type:
            data = request.get_json()
            if not data or "base" not in data or "test" not in data:
                return jsonify({"error": "Both base and test image base64 data are required"}), 400

            b64_base = data["base"]
            b64_test = data["test"]
            area_threshold = data.get("area_threshold", 50)

            img_base = decode_image(b64_base)
            img_test = decode_image(b64_test)

        else:
            if "base" not in request.files or "test" not in request.files:
                return jsonify({"error": "Both base and test image files are required"}), 400

            file_base = request.files["base"]
            file_test = request.files["test"]
            area_threshold = request.form.get("area_threshold", 50, type=int)

            img_base = cv2.imdecode(np.frombuffer(file_base.read(), np.uint8), cv2.IMREAD_COLOR)
            img_test = cv2.imdecode(np.frombuffer(file_test.read(), np.uint8), cv2.IMREAD_COLOR)

        if img_base is None or img_test is None:
            return jsonify({"error": "Image decode failed, please check the image format"}), 400

        result = compare_images(img_base, img_test, area_threshold)
        elapsed = (time.time() - start) * 1000
        RESULT_LOG.info(
            "[%s] comparison done | alarm=%s | box_count=%d | area_threshold=%s | "
            "boxes=%s | base_shape=%s | test_shape=%s | elapsed=%.0fms",
            request_id(),
            result["alarm"],
            len(result["boxes"]),
            area_threshold,
            [(b[0], b[1], b[2], b[3]) for b in result["boxes"]],
            list(img_base.shape),
            list(img_test.shape),
            elapsed,
        )

        return jsonify({
            "alarm": result["alarm"],
            "box_count": len(result["boxes"]),
            "boxes": [{"x": b[0], "y": b[1], "w": b[2], "h": b[3]} for b in result["boxes"]],
            "annotated_base": encode_image(result["annotated_base"]),
            "annotated_test": encode_image(result["annotated_test"]),
            "diff_visual": encode_image(result["diff_visual"]),
        })
    except Exception as e:
        APP_LOG.error("[%s] /compare processing exception: %s", request_id(), str(e), exc_info=True)
        return jsonify({"error": f"comparison failed: {str(e)}"}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("SERVER_PORT", 5000))
    print(f"Server started, listening on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)
