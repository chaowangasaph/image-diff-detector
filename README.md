# image-diff-detector

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9-orange.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An image difference detection system that compares a **base (reference)** image against a **test** image, aligns them via SIFT feature matching + homography, and reports differences as bounding boxes with a boolean alarm flag.

Designed for visual inspection / quality-control scenarios (e.g. "is the object different from the standard part?"), and exposed as a REST API for easy integration with external systems.

---

## Features

- **Robust alignment** — SIFT keypoints + FLANN matching + RANSAC homography, so slight rotation/scale/shift of the test image is tolerated.
- **Region-level diff detection** — pixel difference thresholding + morphological closing + contour extraction.
- **Configurable sensitivity** — `area_threshold` controls the minimum diff area (in pixels) that triggers an alarm.
- **Three deployment modes**:
  - `server.py` — standalone REST API backend (port `5000`).
  - `client.py` — lightweight proxy/frontend that forwards requests to a backend (port `8000`).
  - `app.py` — all-in-one web app with a built-in UI (port `52771`).
- **Web UI** — drag-and-drop page showing annotated base/test images plus a difference heatmap.
- **Structured logging** — per-request access/result/error logs with request IDs (rotating files under `logs/`).

## Architecture

```
┌────────────┐   /compare   ┌────────────┐   HTTP   ┌────────────┐
│  client.py │ ───────────▶ │ server.py  │ ───────▶ │ external   │
│  (UI proxy)│              │  (REST API)│          │ callers    │
└────────────┘              └─────┬──────┘          └────────────┘
                                  │
                              diff_detector.py
                       (SIFT match → warp → diff → boxes)
```

## Installation

```bash
# 1. Clone / copy the project
git clone <your-repo-url> && cd image-diff-detector

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Usage

### Web UI (all-in-one)

```bash
python app.py
# open http://127.0.0.1:52771
```

Upload a base image and a test image, adjust the area threshold if needed, and click **Compare**.

### REST API (server)

```bash
python server.py        # listens on 0.0.0.0:5000
```

### Frontend client (proxy + UI)

```bash
# optionally point the client at a remote backend
export SERVER_URL=http://127.0.0.1:5000
python client.py        # listens on 0.0.0.0:8000
```

### Standalone CLI (local files)

```bash
python diff_detector.py
```

Generates mock `base.jpg` / `test.jpg` if missing, runs the comparison, and saves
`alert_output_base.jpg`, `alert_output_test.jpg`, `alert_output_diff.jpg` on alarm.

### Example images

Sample images are provided in `data/` (`base.jpg`, `base1.jpg`, `test.JPG`) and at the
project root (`base.jpg`, `test.jpg`, etc.) for quick testing.

## API Reference

### `POST /compare`

Compares two images.

**multipart/form-data:**

| Field            | Type   | Required | Description                      |
|------------------|--------|----------|----------------------------------|
| `base`           | file   | Yes      | Base (reference) image file      |
| `test`           | file   | Yes      | Test image file                  |
| `area_threshold` | int    | No       | Min diff area in px to alarm (default `50`) |

**application/json:**

```json
{
  "base": "<base64 of base image>",
  "test": "<base64 of test image>",
  "area_threshold": 50
}
```

**Response `200`:**

```json
{
  "alarm": true,
  "box_count": 2,
  "boxes": [
    {"x": 120, "y": 80, "w": 30, "h": 40}
  ],
  "annotated_base": "<base64 jpeg with diff boxes>",
  "annotated_test": "<base64 jpeg with diff boxes>",
  "diff_visual": "<base64 jpeg heatmap>"
}
```

| Field             | Description                          |
|-------------------|--------------------------------------|
| `alarm`           | `true` if any diff region exceeded the threshold |
| `box_count`       | Number of detected diff regions      |
| `boxes`           | Bounding boxes `(x, y, w, h)`        |
| `annotated_base`  | Base image with red diff boxes drawn |
| `annotated_test`  | Aligned test image with diff boxes   |
| `diff_visual`     | Grayscale difference heatmap         |

**Errors:** `400` (bad/missing input), `500` (processing failure), `502`/`504` (upstream client errors).

### `GET /compare`

Compares two images fetched by URL.

```
GET /compare?base_url=<url>&test_url=<url>&area_threshold=50
```

Returns the same JSON as above (without the base64 image fields).

### `GET /health`

```
{"status": "ok"}
```

### `curl` example

```bash
curl "http://127.0.0.1:52771/compare?base_url=https://example.com/base.jpg&test_url=https://example.com/test.jpg"
```

## Environment Variables

| Variable      | Used by    | Default                 | Description            |
|---------------|------------|-------------------------|------------------------|
| `PORT`        | `app.py`   | `52771`                 | All-in-one app port    |
| `SERVER_PORT` | `server.py`| `5000`                  | Backend API port       |
| `CLIENT_PORT` | `client.py`| `8000`                  | Frontend client port   |
| `SERVER_URL`  | `client.py`| `http://127.0.0.1:5000` | Upstream backend URL   |

## Project Structure

```
image-diff-detector/
├── app.py               # All-in-one web app (UI + API)
├── server.py            # Backend REST API
├── client.py            # Frontend proxy / UI
├── diff_detector.py     # Core diff detection logic
├── log_config.py        # Logging setup (access / result / app)
├── requirements.txt     # Python dependencies
├── templates/
│   └── index.html       # Web UI
├── data/                # Sample images
└── logs/                # Rotating log files (auto-generated)
```

## Contributing

Bug reports, feature requests, and pull requests are welcome. Please open an
issue first for significant changes.

## License

[MIT](LICENSE)
