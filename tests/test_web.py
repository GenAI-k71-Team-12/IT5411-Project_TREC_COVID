"""Test tầng web: SearchService (fake pipeline) và Flask routes."""

from __future__ import annotations

import subprocess
import sys
import threading
from dataclasses import asdict, replace
from pathlib import Path

from trec_covid.schemas import DocumentRecord, ScoredDocument, SnippetResult
from trec_covid.web.app import create_app
from trec_covid.web.service import BranchScores, SearchPage, SearchService, StageTimings


def make_documents(count: int = 25) -> dict[str, DocumentRecord]:
    return {
        f"d{index:02d}": DocumentRecord(
            cord_uid=f"d{index:02d}",
            title=f"Title {index}",
            abstract=f"Abstract about vaccine number {index}.",
            authors="Author A",
            journal="Journal",
            publish_time="2020-01-01",
            doi=f"10.1000/{index}",
        )
        for index in range(count)
    }


class FakeSnippetGenerator:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def generate(self, query, documents):
        self.calls.append([document.cord_uid for document in documents])
        return {
            document.cord_uid: SnippetResult(
                cord_uid=document.cord_uid,
                sentence=f"Snippet {document.cord_uid}",
                sentence_index=0,
                score=1.0,
                highlighted_html=f"<mark>{document.cord_uid}</mark>",
                has_abstract=bool(document.abstract),
            )
            for document in documents
        }


def fake_bm25(query, top_k=1000):
    return [ScoredDocument(f"d{index:02d}", 10.0 - index, index + 1) for index in range(25)]


def fake_dense(query, top_k=1000):
    return [ScoredDocument(f"d{index:02d}", 1.0, index + 1) for index in range(25)]


def fake_fuse(bm25_results, dense_results, config):
    return [
        ScoredDocument(
            cord_uid=document.cord_uid,
            score=document.score,
            rank=document.rank,
            metadata={
                "bm25_rank": document.rank,
                "bm25_score": document.score,
                "dense_rank": document.rank,
                "dense_score": 1.0,
            },
        )
        for document in bm25_results
    ]


def fake_rerank(query, fused, docs, scorer, top_k=50):
    return [
        ScoredDocument(
            cord_uid=document.cord_uid,
            score=5.0,
            rank=index + 1,
            metadata={**document.metadata, "fused_rank": index + 1, "ce_score": 5.0},
        )
        for index, document in enumerate(fused[:top_k])
    ]


def make_service(documents=None, snippet=None):
    return SearchService(
        bm25_search=fake_bm25,
        dense_search=fake_dense,
        documents=documents or make_documents(),
        fusion_config={"active": "convex", "alpha": 0.4},
        snippet_generator=snippet or FakeSnippetGenerator(),
        fuse_fn=fake_fuse,
        rerank_fn=fake_rerank,
    )


def test_service_paginates_and_calls_snippet_only_for_current_page():
    snippet = FakeSnippetGenerator()
    service = make_service(snippet=snippet)

    page = service.search("vaccine", page=2)

    assert page.page == 2
    assert page.page_size == 10
    assert page.total_hits == 25
    assert page.total_pages == 3
    assert [result.rank for result in page.results] == list(range(11, 21))
    assert snippet.calls == [[f"d{index:02d}" for index in range(10, 20)]]
    assert page.results[0].snippet_text == "Snippet d10"


def test_service_exposes_branch_scores_from_metadata():
    service = make_service()
    page = service.search("vaccine", page=2)
    branch = page.branch_scores["d10"]

    assert branch.bm25_rank == 11
    assert branch.bm25_score == 0.0
    assert branch.dense_rank == 11
    assert branch.fused_rank == 11
    assert branch.rerank_score == 5.0
    assert branch.final_rank == 11


def test_empty_query_short_circuits_pipeline():
    calls: list[str] = []

    def bm25(query, top_k=1000):
        calls.append(query)
        return []

    service = SearchService(
        bm25_search=bm25,
        dense_search=fake_dense,
        documents=make_documents(),
        snippet_generator=FakeSnippetGenerator(),
        fuse_fn=fake_fuse,
        rerank_fn=fake_rerank,
    )
    page = service.search("   ", page=9)

    assert page.total_hits == 0
    assert page.total_pages == 0
    assert page.page == 1
    assert page.results == []
    assert calls == []


def test_page_is_clamped_to_valid_range():
    service = make_service()
    assert service.search("vaccine", page=0).page == 1
    last = service.search("vaccine", page=999)
    assert last.page == 3
    assert len(last.results) == 5


def test_unknown_docids_are_skipped():
    documents = make_documents(10)
    service = SearchService(
        bm25_search=lambda query, top_k=1000: [ScoredDocument("missing", 1.0, 1)],
        dense_search=lambda query, top_k=1000: [],
        documents=documents,
        snippet_generator=FakeSnippetGenerator(),
        fuse_fn=lambda bm25, dense, config: [ScoredDocument("missing", 1.0, 1)],
        rerank_fn=lambda query, fused, docs, scorer, top_k=50: [
            ScoredDocument("missing", 1.0, 1, metadata={})
        ],
    )
    page = service.search("vaccine")
    assert page.total_hits == 0
    assert page.results == []


def test_unknown_docids_are_filtered_before_real_rerank():
    class FixedScorer:
        def __call__(self, query, texts):
            return [1.0 for _ in texts]

    service = SearchService(
        bm25_search=lambda query, top_k=1000: [],
        dense_search=lambda query, top_k=1000: [],
        documents=make_documents(2),
        fusion_config={},
        scorer=FixedScorer(),
        snippet_generator=FakeSnippetGenerator(),
        fuse_fn=lambda bm25, dense, config: [
            ScoredDocument("ghost", 2.0, 1),
            ScoredDocument("d00", 1.0, 2),
        ],
    )

    page = service.search("vaccine")

    assert page.total_hits == 1
    assert [result.cord_uid for result in page.results] == ["d00"]
    assert page.results[0].snippet_text == "Snippet d00"


def test_rerank_is_serialized_with_snippet():
    first_entered = threading.Event()
    release_first = threading.Event()
    second_entered = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def blocking_rerank(query, fused, docs, scorer, top_k=50):
        nonlocal calls
        with calls_lock:
            calls += 1
            call_number = calls
        if call_number == 1:
            first_entered.set()
            release_first.wait(timeout=2)
        else:
            second_entered.set()
        return [
            ScoredDocument(
                document.cord_uid,
                1.0,
                index + 1,
                metadata={"fused_rank": index + 1},
            )
            for index, document in enumerate(fused)
        ]

    service = SearchService(
        bm25_search=lambda query, top_k=1000: [ScoredDocument("d00", 1.0, 1)],
        dense_search=lambda query, top_k=1000: [],
        documents=make_documents(1),
        snippet_generator=FakeSnippetGenerator(),
        fuse_fn=lambda bm25, dense, config: [ScoredDocument("d00", 1.0, 1)],
        rerank_fn=blocking_rerank,
    )
    errors: list[Exception] = []

    def run_search() -> None:
        try:
            service.search("vaccine")
        except Exception as exc:  # noqa: BLE001 - ghi lại lỗi thread để assert
            errors.append(exc)

    first = threading.Thread(target=run_search)
    first.start()
    assert first_entered.wait(timeout=2), "rerank đầu tiên không chạy"

    second = threading.Thread(target=run_search)
    second.start()
    try:
        assert not second_entered.wait(timeout=0.3), "rerank chạy song song ngoài lock"
    finally:
        release_first.set()
        first.join(timeout=2)
        second.join(timeout=2)

    assert not errors
    assert not first.is_alive() and not second.is_alive()


def test_timings_have_all_stages():
    page = make_service().search("vaccine")
    assert set(asdict(page.timings)) == {
        "bm25_ms",
        "dense_ms",
        "fusion_ms",
        "rerank_ms",
        "snippet_ms",
        "total_ms",
    }
    assert page.timings.total_ms >= 0


# ---------------------------------------------------------------------------
# Flask routes (fake service)
# ---------------------------------------------------------------------------


def make_page(*, total_hits=25, total_pages=3, page=1, results=None):
    if results is None:
        results = [
            {
                "cord_uid": f"d{index}",
                "rank": (page - 1) * 10 + index + 1,
                "score": 9.0,
                "title": f"Title {index}",
                "authors": "Author A",
                "journal": "Journal",
                "publish_time": "2020-01-01",
                "doi": "10.1000/example",
                "abstract": "Abstract about vaccine.",
                "snippet_html": "<mark>vaccine</mark> was effective.",
                "snippet_text": "vaccine was effective.",
                "has_abstract": True,
            }
            for index in range(min(10, total_hits))
        ]

    from trec_covid.schemas import SearchResultItem

    items = [SearchResultItem(**result) for result in results]
    return SearchPage(
        query="covid",
        page=page,
        page_size=10,
        total_hits=total_hits,
        total_pages=total_pages,
        results=items,
        timings=StageTimings(1.0, 2.0, 3.0, 4.0, 5.0, 15.0),
        branch_scores={
            item.cord_uid: BranchScores(1, 10.0, 2, 0.9, 3, 5.0, item.rank)
            for item in items
        },
    )


class FakeService:
    def __init__(self, page=None, *, error=None):
        self.page = page or make_page()
        self.error = error
        self.calls = []

    def search(self, query, page=1):
        self.calls.append((query, page))
        if self.error:
            raise self.error
        return replace(self.page, query=query, page=page)

    def health(self):
        return {"status": "ok", "documents": 25, "page_size": 10}


def make_client(service=None):
    app = create_app(service=service or FakeService())
    app.config.update(TESTING=True)
    return app.test_client()


def test_home_renders_search_form():
    response = make_client().get("/")
    text = response.get_data(as_text=True)
    assert response.status_code == 200
    assert 'name="q"' in text
    assert "Tìm kiếm" in text


def test_results_render_cards_with_snippet_and_source_label():
    text = make_client().get("/?q=covid").get_data(as_text=True)
    assert "Title 0" in text
    assert "10.1000/example" in text
    assert "trích nguyên văn" in text
    assert "<mark>vaccine</mark>" in text
    assert 'title="Điểm xếp hạng"' in text


def test_pagination_preserves_query_and_page():
    text = make_client().get("/?q=covid&page=2").get_data(as_text=True)
    assert "q=covid" in text
    assert "page=3" in text


def test_debug_mode_shows_four_branch_scores_and_latency():
    client = make_client()
    debug_text = client.get("/?q=covid&debug=1").get_data(as_text=True)
    plain_text = client.get("/?q=covid").get_data(as_text=True)

    assert 'class="latency-bar"' in debug_text
    assert 'class="debug-table"' in debug_text
    for stage in ("BM25", "Dense", "Fusion", "Rerank"):
        assert stage in debug_text
    assert "Tổng" in debug_text and "ms" in debug_text

    assert 'class="latency-bar"' not in plain_text
    assert 'class="debug-table"' not in plain_text


def test_invalid_page_falls_back_to_one():
    service = FakeService()
    response = make_client(service).get("/?q=covid&page=abc")
    assert response.status_code == 200
    assert service.calls == [("covid", 1)]


def test_empty_query_does_not_call_service():
    service = FakeService()
    response = make_client(service).get("/?q=+++")
    assert response.status_code == 200
    assert service.calls == []


def test_empty_results_show_message():
    service = FakeService(make_page(total_hits=0, total_pages=0, results=[]))
    text = make_client(service).get("/?q=covid").get_data(as_text=True)
    assert "Không tìm thấy" in text


def test_service_error_returns_friendly_500():
    service = FakeService(error=RuntimeError("boom"))
    response = make_client(service).get("/?q=covid")
    text = response.get_data(as_text=True)
    assert response.status_code == 500
    assert "Có lỗi" in text
    assert "Traceback" not in text


def test_unknown_route_returns_friendly_404():
    response = make_client().get("/khong-ton-tai")
    text = response.get_data(as_text=True)

    assert response.status_code == 404
    assert "Không tìm thấy trang" in text
    assert "Traceback" not in text


def test_title_is_html_escaped():
    page = make_page()
    page.results[0].title = "<script>alert(1)</script>"
    text = make_client(FakeService(page)).get("/?q=covid").get_data(as_text=True)
    assert "<script>alert(1)</script>" not in text
    assert "&lt;script&gt;" in text


def test_title_only_document_renders_without_breaking_card():
    page = make_page(total_hits=1, total_pages=1)
    item = page.results[0]
    item.title = "Title only"
    item.abstract = ""
    item.snippet_html = '<span class="text-muted">Không có tóm tắt</span>'
    item.snippet_text = ""
    item.has_abstract = False

    text = make_client(FakeService(page)).get("/?q=covid").get_data(as_text=True)

    assert "Title only" in text
    assert "Không có tóm tắt" in text
    assert "bài không có abstract" in text
    assert "trích nguyên văn từ abstract" not in text


def test_healthz_reports_ready():
    response = make_client().get("/healthz")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Giao diện: tài nguyên cục bộ, trạng thái tải, responsive
# ---------------------------------------------------------------------------

STATIC_DIR = Path(__file__).resolve().parents[1] / "src" / "trec_covid" / "web" / "static"


def test_page_uses_only_local_assets():
    text = make_client().get("/?q=covid").get_data(as_text=True).lower()

    assert 'href="/static/style.css"' in text
    assert 'src="/static/app.js"' in text
    for marker in ("cdn.", "unpkg", "jsdelivr", "fonts.googleapis", "@import"):
        assert marker not in text


def test_stylesheet_is_responsive_and_self_contained():
    stylesheet = STATIC_DIR / "style.css"
    assert stylesheet.exists(), "style.css phải nằm trong web/static"

    css = stylesheet.read_text(encoding="utf-8").lower()
    assert "@media" in css
    assert "font-family" in css
    assert "@import" not in css
    for marker in ("cdn.", "unpkg", "jsdelivr", "fonts.googleapis"):
        assert marker not in css


def test_script_shows_loading_state_on_submit():
    script = STATIC_DIR / "app.js"
    assert script.exists(), "app.js phải nằm trong web/static"

    source = script.read_text(encoding="utf-8")
    assert 'addEventListener("submit"' in source
    assert "loading" in source
    assert "disabled" in source

    text = make_client().get("/").get_data(as_text=True)
    assert 'id="loading"' in text
    assert "hidden" in text[text.index('id="loading"') :].split(">", 1)[0]


def test_serve_script_help_works_on_windows_console():
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "06_serve_web.py"), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    assert result.returncode == 0, result.stderr
    assert "--port" in result.stdout
    assert "--warmup" in result.stdout
