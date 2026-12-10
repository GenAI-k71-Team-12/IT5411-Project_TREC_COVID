"""Chạy ứng dụng Flask ở localhost với pipeline thật.

Ví dụ:

    python scripts/06_serve_web.py
    python scripts/06_serve_web.py --port 5001 --warmup
    python scripts/06_serve_web.py --debug

Doc Store, BM25, FAISS và MedCPT Cross-Encoder được nạp MỘT LẦN lúc khởi
động; mỗi request chỉ chạy retrieval -> fusion -> rerank -> snippet.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # noqa: E402

from trec_covid.web.app import create_app  # noqa: E402
from trec_covid.web.service import SearchService  # noqa: E402

DEFAULT_WARMUP_QUERY = "remdesivir covid treatment"


def _configure_console() -> None:
    """Ép stdout/stderr sang UTF-8 để tiếng Việt không lỗi trên console Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy web demo TREC-COVID ở localhost")
    parser.add_argument("--host", default="127.0.0.1", help="địa chỉ lắng nghe")
    parser.add_argument("--port", type=int, default=5000, help="cổng (mặc định 5000)")
    parser.add_argument("--debug", action="store_true", help="bật chế độ debug của Flask")
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="chạy một query làm nóng model/index trước khi mở cổng",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _configure_console()
    args = parse_args(argv)

    print("[web] Đang nạp Doc Store, chỉ mục và model (có thể mất vài chục giây)...")
    started = time.perf_counter()
    service = SearchService.from_config()
    elapsed = time.perf_counter() - started
    print(
        f"[web] Sẵn sàng: {len(service.documents):,} tài liệu, "
        f"{service.page_size} kết quả/trang, nạp trong {elapsed:.1f} s"
    )

    if args.warmup:
        print(f"[web] Warmup: {DEFAULT_WARMUP_QUERY!r}")
        warmup_started = time.perf_counter()
        page = service.search(DEFAULT_WARMUP_QUERY, page=1)
        warmup_ms = (time.perf_counter() - warmup_started) * 1000
        print(
            f"[web] Warmup xong: {page.total_hits} kết quả, "
            f"{warmup_ms:.0f} ms (snippet {page.timings.snippet_ms:.0f} ms)"
        )

    app = create_app(service=service)
    url = f"http://{args.host}:{args.port}"
    print(f"[web] Mở {url}")
    print("[web] Thêm ?debug=1 để xem điểm từng tầng; Ctrl+C để dừng.")
    print("[web] Lần tìm kiếm đầu tiên có thể chậm hơn do CUDA khởi tạo.")
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
