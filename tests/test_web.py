"""Test tầng web: SearchService (fake pipeline) và Flask routes."""

from __future__ import annotations

from dataclasses import asdict

from trec_covid.schemas import DocumentRecord, ScoredDocument, SnippetResult
from trec_covid.web.service import SearchService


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
