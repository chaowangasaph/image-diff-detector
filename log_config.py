import os
import time
import uuid
import logging
from logging.handlers import RotatingFileHandler

from flask import g, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")

_MAX_BYTES = 10 * 1024 * 1024
_BACKUP_COUNT = 10

_LOGGER_CACHE = {}


def _file_handler(filename, fmt):
    return RotatingFileHandler(
        os.path.join(LOG_DIR, filename),
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )


def setup_logging(app_name="app"):
    """Initialize logging, returns (access_logger, result_logger, app_logger).

    - access: per-request access logs (method/path/params/status/elapsed), written to logs/access_<app_name>.log
    - result: detailed comparison result logs, written to logs/result_<app_name>.log
    - app:    application error/general logs, written to logs/app_<app_name>.log and also printed to console
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    loggers = {}
    for kind in ("access", "result", "app"):
        name = f"{app_name}.{kind}"
        if name in _LOGGER_CACHE:
            loggers[kind] = _LOGGER_CACHE[name]
            continue
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(_file_handler(f"{kind}_{app_name}.log", fmt))
        if kind == "app":
            console = logging.StreamHandler()
            console.setFormatter(fmt)
            logger.addHandler(console)
        _LOGGER_CACHE[name] = logger
        loggers[kind] = logger

    return loggers["access"], loggers["result"], loggers["app"]


def request_id():
    return getattr(g, "request_id", "-")


def _summarize_mapping(data):
    if data is None:
        return None
    if isinstance(data, dict):
        items = list(data.items())
    else:
        items = [(k, data.get(k)) for k in data.keys()]
    out = {}
    for k, v in items:
        if isinstance(v, str):
            out[str(k)] = (
                f"<str len={len(v)} head={v[:80]!r}...>"
                if len(v) > 200
                else v
            )
        elif isinstance(v, (dict, list, tuple)):
            out[str(k)] = f"<{type(v).__name__} len={len(v)}>"
        else:
            out[str(k)] = v
    return out


def _summarize_files(files):
    out = {}
    for k in files.keys():
        f = files.get(k)
        out[k] = {"filename": f.filename, "content_type": f.content_type}
    return out


def register_request_logging(app, access_logger, app_logger):
    """Register per-request access logging middleware for a Flask app."""

    @app.before_request
    def _request_start():
        g.request_id = uuid.uuid4().hex[:12]
        g.request_start_time = time.time()

    @app.after_request
    def _request_log(response):
        elapsed_ms = (time.time() - g.request_start_time) * 1000
        req = request
        params = {}
        if req.files:
            params["files"] = _summarize_files(req.files)
        if req.form:
            params["form"] = _summarize_mapping(req.form)
        if req.is_json:
            params["json"] = _summarize_mapping(req.get_json(silent=True))
        query = req.query_string.decode("utf-8", "replace") if req.query_string else ""
        access_logger.info(
            "[%s] %s %s%s | client=%s | status=%s | elapsed=%.0fms | response=%dB | params=%s",
            g.request_id,
            req.method,
            req.path,
            f"?{query}" if query else "",
            request.remote_addr or "-",
            response.status_code,
            elapsed_ms,
            len(response.get_data()),
            params or "-",
        )
        return response

    return app
