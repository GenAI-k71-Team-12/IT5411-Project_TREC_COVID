"""Smoke test với index thật — chỉ chạy khi đặt RUN_SLOW=1.

    $env:RUN_SLOW="1"; python -m pytest tests/test_web_smoke.py -q -s

Test này nạp Doc Store, BM25, FAISS và MedCPT Cross-Encoder từ đĩa nên mất
vài chục giây ở lần đầu; mục đích là xác nhận pipeline thật nối đúng vào web.
"""

from __future__ import annotations

import os

import pytest

from trec_covid.web.service import SearchService


@pytest.mark.skipif(
    os.getenv("RUN_SLOW") != "1",
    reason="cần index thật và model; đặt RUN_SLOW=1 để chạy",
)
def test_real_pipeline_returns_page_with_snippets_and_timings():
    service = SearchService.from_config()

    page = service.search("remdesivir covid treatment", page=1)

    assert page.total_hits > 0
    assert 1 <= len(page.results) <= 10
    assert any(result.snippet_text for result in page.results if result.has_abstract)
    assert page.timings.total_ms > 0
