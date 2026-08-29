import os
import time

import requests
from flask import Flask, render_template, request, jsonify

from log_config import setup_logging, register_request_logging, request_id

app = Flask(__name__)

ACCESS_LOG, RESULT_LOG, APP_LOG = setup_logging("client")
register_request_logging(app, ACCESS_LOG, APP_LOG)

SERVER_URL = os.environ.get("SERVER_URL", "http://127.0.0.1:5000")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/compare", methods=["POST"])
def compare():
    if "base" not in request.files or "test" not in request.files:
        return jsonify({"error": "Please upload two images"}), 400

    file_base = request.files["base"]
    file_test = request.files["test"]

    if file_base.filename == "" or file_test.filename == "":
        return jsonify({"error": "Please select two images"}), 400

    try:
        start = time.time()
        r = requests.post(
            f"{SERVER_URL}/compare",
            files={
                "base": (file_base.filename, file_base.stream, file_base.content_type),
                "test": (file_test.filename, file_test.stream, file_test.content_type),
            },
            data={"area_threshold": request.form.get("area_threshold", 50, type=int)},
            timeout=60,
        )
        r.raise_for_status()
        elapsed = (time.time() - start) * 1000
        data = r.json()
        if "error" in data:
            RESULT_LOG.warning(
                "[%s] upstream returned error | server=%s | elapsed=%.0fms | content=%s",
                request_id(), SERVER_URL, elapsed, data,
            )
        else:
            RESULT_LOG.info(
                "[%s] upstream comparison done | server=%s | alarm=%s | box_count=%s | elapsed=%.0fms",
                request_id(), SERVER_URL, data.get("alarm"), data.get("box_count"), elapsed,
            )
        return jsonify(data)
    except requests.exceptions.ConnectionError:
        RESULT_LOG.error("[%s] cannot connect to server %s", request_id(), SERVER_URL)
        return jsonify({"error": f"Cannot connect to server ({SERVER_URL}), please make sure the server is running"}), 502
    except requests.exceptions.Timeout:
        RESULT_LOG.error("[%s] server processing timeout server=%s", request_id(), SERVER_URL)
        return jsonify({"error": "Server processing timeout"}), 504
    except requests.exceptions.RequestException as e:
        RESULT_LOG.error("[%s] request failed server=%s error=%s", request_id(), SERVER_URL, str(e))
        return jsonify({"error": f"request failed: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("CLIENT_PORT", 8000))
    print(f"Client started: http://127.0.0.1:{port}")
    print(f"Image comparison server address: {SERVER_URL}")
    app.run(host="0.0.0.0", port=port, debug=False)
