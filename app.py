import os
import io
import time
import base64
import gc

import cv2
import numpy as np
import requests
from flask import Flask, render_template, request, jsonify

try:
    import torch
except ModuleNotFoundError:
    torch = None

from diff_detector import compare_images
from log_config import setup_logging, register_request_logging, request_id

app = Flask(__name__)

ACCESS_LOG, RESULT_LOG, APP_LOG = setup_logging("app")
register_request_logging(app, ACCESS_LOG, APP_LOG)


def encode_image(img_bgr):
    _, buffer = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buffer).decode("utf-8")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/compare", methods=["POST"])
def compare_post():
    start = time.time()
    try:
        if request.content_type and "application/json" in request.content_type:
            data = request.get_json()
            if not data or "base" not in data or "test" not in data:
                return jsonify({"error": "Both base and test image base64 data are required"}), 400
            b64_base = data["base"]
            b64_test = data["test"]
            area_threshold = data.get("area_threshold", 50)
            img_base = cv2.imdecode(np.frombuffer(base64.b64decode(b64_base), np.uint8), cv2.IMREAD_COLOR)
            img_test = cv2.imdecode(np.frombuffer(base64.b64decode(b64_test), np.uint8), cv2.IMREAD_COLOR)
        else:
            if "base" not in request.files or "test" not in request.files:
                return jsonify({"error": "Please upload two images"}), 400
            file_base = request.files["base"]
            file_test = request.files["test"]
            if file_base.filename == "" or file_test.filename == "":
                return jsonify({"error": "Please select two images"}), 400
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


@app.route("/compare", methods=["GET"])
def compare_get():
    base_url = request.args.get("base_url", "")
    test_url = request.args.get("test_url", "")

    if not base_url or not test_url:
        return jsonify({"error": "Both base_url and test_url parameters are required"}), 400

    area_threshold = request.args.get("area_threshold", 50, type=int)
    start = time.time()

    try:
        resp_base = requests.get(base_url, timeout=30)
        resp_base.raise_for_status()
        img_base = cv2.imdecode(np.frombuffer(resp_base.content, np.uint8), cv2.IMREAD_COLOR)

        resp_test = requests.get(test_url, timeout=30)
        resp_test.raise_for_status()
        img_test = cv2.imdecode(np.frombuffer(resp_test.content, np.uint8), cv2.IMREAD_COLOR)

        if img_base is None or img_test is None:
            return jsonify({"error": "Image loading failed, please check the path or format"}), 400

        result = compare_images(img_base, img_test, area_threshold)
        elapsed = (time.time() - start) * 1000
        RESULT_LOG.info(
            "[%s] comparison done | base_url=%s | test_url=%s | alarm=%s | box_count=%d | "
            "area_threshold=%s | boxes=%s | base_shape=%s | test_shape=%s | elapsed=%.0fms",
            request_id(),
            base_url,
            test_url,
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
        })
    except requests.exceptions.RequestException as e:
        APP_LOG.error(
            "[%s] failed to download image: base_url=%s, test_url=%s, error=%s",
            request_id(), base_url, test_url, str(e),
        )
        return jsonify({"error": f"failed to download image: {str(e)}"}), 400
    except Exception as e:
        APP_LOG.error("[%s] comparison error: %s", request_id(), str(e), exc_info=True)
        return jsonify({"error": str(e)}), 500
    finally:
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 52771))
    print(f"Server started: http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
