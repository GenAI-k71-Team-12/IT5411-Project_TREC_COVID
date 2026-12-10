"""Ứng dụng Flask.

Dạng trang kết quả:
    - ô tìm kiếm ở đầu trang
    - 10 kết quả/trang, phân trang
    - mỗi kết quả: tiêu đề (link PMC/DOI) | nguồn | snippet tô sáng | hạng
    - chế độ ``debug=1``: điểm BM25/Dense/Fusion/Rerank + độ trễ từng tầng

Snippet tính theo TRANG, không tính trước cả 45 bài. Cache theo
(query_hash, cord_uid).

Chạy hoàn toàn cục bộ, không cần mạng.
"""

from __future__ import annotations

import logging
from typing import Any

from flask import Flask, jsonify, render_template, request

from trec_covid.web.service import SearchService

logger = logging.getLogger(__name__)


def _parse_page(raw: str | None) -> int:
    try:
        value = int(raw or "1")
    except (TypeError, ValueError):
        return 1
    return max(1, value)


def create_app(*, service: Any | None = None) -> Flask:
    """Tạo Flask app; ``service`` được inject trong test, mặc định nạp pipeline thật."""
    app = Flask(__name__)
    if service is None:
        service = SearchService.from_config()
    app.config["SEARCH_SERVICE"] = service

    @app.get("/")
    def index():
        query = request.args.get("q", "").strip()
        page = _parse_page(request.args.get("page"))
        debug = request.args.get("debug") == "1"

        if not query:
            return render_template("index.html", q="", page_data=None, debug=debug)

        try:
            page_data = service.search(query, page=page)
        except Exception:  # noqa: BLE001 - lỗi pipeline phải thành trang thân thiện
            logger.exception("Tìm kiếm thất bại cho query=%r page=%s", query, page)
            return (
                render_template(
                    "error.html",
                    message="Có lỗi khi tìm kiếm. Vui lòng thử lại sau.",
                ),
                500,
            )

        return render_template(
            "index.html",
            q=query,
            page_data=page_data,
            debug=debug,
        )

    @app.get("/healthz")
    def healthz():
        return jsonify(service.health())

    @app.errorhandler(404)
    def not_found(error):  # noqa: ARG001
        return render_template("error.html", message="Không tìm thấy trang."), 404

    @app.errorhandler(500)
    def server_error(error):  # noqa: ARG001
        return render_template("error.html", message="Có lỗi xảy ra."), 500

    return app
