"""Ghép pipeline tìm kiếm cho web.

Một instance ``SearchService`` được tạo lúc khởi động Flask: nạp Doc Store,
BM25, Dense và Cross-Encoder một lần. Mỗi query chạy đúng pipeline của đồ án:

    BM25 top-1000 + Dense top-1000 -> fusion -> rerank top-50 -> cắt trang
    -> snippet cho đúng 10 bài của trang.

Không có HTTP call sang service khác; mọi thứ chạy trong process Flask.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import ceil
from time import perf_counter
from typing import Any

from trec_covid.config import load_config, resolve_path
from trec_covid.fuse.rrf import fuse
from trec_covid.io.doc_store import ALL_COLUMNS, load_doc_store
from trec_covid.rerank.cross_encoder import rerank
from trec_covid.schemas import (
    DocumentRecord,
    ScoredDocument,
    SearchResultItem,
    SnippetResult,
)
from trec_covid.snippet.scorer import SnippetGenerator


@dataclass(frozen=True)
class StageTimings:
    bm25_ms: float
    dense_ms: float
    fusion_ms: float
    rerank_ms: float
    snippet_ms: float
    total_ms: float


@dataclass(frozen=True)
class BranchScores:
    bm25_rank: int | None
    bm25_score: float | None
    dense_rank: int | None
    dense_score: float | None
    fused_rank: int | None
    rerank_score: float | None
    final_rank: int


@dataclass
class SearchPage:
    query: str
    page: int
    page_size: int
    total_hits: int
    total_pages: int
    results: list[SearchResultItem]
    timings: StageTimings
    branch_scores: dict[str, BranchScores]


class SearchService:
    """Điều phối retrieval -> fusion -> rerank -> snippet -> phân trang."""

    def __init__(
        self,
        bm25_search: Callable[..., list[ScoredDocument]],
        dense_search: Callable[..., list[ScoredDocument]],
        documents: Mapping[str, DocumentRecord],
        *,
        fusion_config: Mapping[str, Any] | None = None,
        scorer: Any | None = None,
        snippet_generator: Any | None = None,
        rerank_top_k: int = 50,
        page_size: int = 10,
        fuse_fn: Callable[..., list[ScoredDocument]] = fuse,
        rerank_fn: Callable[..., list[ScoredDocument]] = rerank,
    ) -> None:
        self._bm25_search = bm25_search
        self._dense_search = dense_search
        self.documents = dict(documents)
        self._docs_text = {
            uid: (document.title, document.abstract)
            for uid, document in self.documents.items()
        }
        self._fusion_config = dict(fusion_config or {})
        self._scorer = scorer
        self._snippet = snippet_generator or SnippetGenerator(scorer=scorer)
        self._rerank_top_k = max(1, int(rerank_top_k))
        self.page_size = max(1, int(page_size))
        self._fuse = fuse_fn
        self._rerank = rerank_fn
        # GPU/CPU model không an toàn khi chấm song song; serialize rerank + snippet.
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls) -> SearchService:
        """Nạp mọi thành phần thật từ ``configs/`` và index trên đĩa."""
        from trec_covid.rerank.pipeline import default_scorer
        from trec_covid.retrieve.bm25 import search_bm25
        from trec_covid.retrieve.dense import search_dense

        cfg = load_config()
        snippet_cfg = load_config("snippet")
        doc_path = resolve_path(cfg, "doc_store")
        frame = load_doc_store(doc_path, columns=ALL_COLUMNS)
        documents = {
            record["cord_uid"]: DocumentRecord(**record)
            for record in frame.to_dict("records")
        }
        scorer = default_scorer()
        generator = SnippetGenerator(scorer=scorer, config=snippet_cfg)
        return cls(
            bm25_search=search_bm25,
            dense_search=search_dense,
            documents=documents,
            fusion_config=load_config("fusion"),
            scorer=scorer,
            snippet_generator=generator,
            rerank_top_k=50,
            page_size=int(snippet_cfg.get("documents_per_page", 10)),
        )

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "documents": len(self.documents),
            "page_size": self.page_size,
        }

    def search(self, query: str, page: int = 1) -> SearchPage:
        query = (query or "").strip()
        try:
            page = int(page)
        except (TypeError, ValueError):
            page = 1

        if not query:
            return SearchPage(
                query="",
                page=1,
                page_size=self.page_size,
                total_hits=0,
                total_pages=0,
                results=[],
                timings=StageTimings(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                branch_scores={},
            )

        started = perf_counter()

        bm25_results = self._bm25_search(query, top_k=1000)
        after_bm25 = perf_counter()

        dense_results = self._dense_search(query, top_k=1000)
        after_dense = perf_counter()

        fused = [
            document
            for document in self._fuse(bm25_results, dense_results, self._fusion_config)
            if document.cord_uid in self.documents
        ]
        after_fusion = perf_counter()

        # Rerank và snippet dùng chung một model; serialize để tránh OOM/CUDA.
        with self._lock:
            reranked = [
                document
                for document in self._rerank(
                    query,
                    fused,
                    self._docs_text,
                    self._scorer,
                    top_k=self._rerank_top_k,
                )
                if document.cord_uid in self.documents
            ]
            after_rerank = perf_counter()

            total_hits = len(reranked)
            total_pages = ceil(total_hits / self.page_size) if total_hits else 0
            page = max(1, min(page, max(total_pages, 1)))
            start = (page - 1) * self.page_size
            page_docs = reranked[start : start + self.page_size]

            page_records = [self.documents[document.cord_uid] for document in page_docs]
            snippets: dict[str, SnippetResult] = self._snippet.generate(query, page_records)
            after_snippet = perf_counter()

        results: list[SearchResultItem] = []
        branch_scores: dict[str, BranchScores] = {}
        for document, record in zip(page_docs, page_records, strict=True):
            snippet = snippets[record.cord_uid]
            results.append(
                SearchResultItem(
                    cord_uid=record.cord_uid,
                    rank=document.rank,
                    score=document.score,
                    title=record.title,
                    authors=record.authors,
                    journal=record.journal,
                    publish_time=record.publish_time,
                    doi=record.doi,
                    abstract=record.abstract,
                    snippet_html=snippet.highlighted_html,
                    snippet_text=snippet.sentence,
                    has_abstract=snippet.has_abstract,
                )
            )
            metadata = document.metadata or {}
            branch_scores[record.cord_uid] = BranchScores(
                bm25_rank=metadata.get("bm25_rank"),
                bm25_score=metadata.get("bm25_score"),
                dense_rank=metadata.get("dense_rank"),
                dense_score=metadata.get("dense_score"),
                fused_rank=metadata.get("fused_rank"),
                rerank_score=metadata.get("ce_score"),
                final_rank=document.rank,
            )

        timings = StageTimings(
            bm25_ms=(after_bm25 - started) * 1000,
            dense_ms=(after_dense - after_bm25) * 1000,
            fusion_ms=(after_fusion - after_dense) * 1000,
            rerank_ms=(after_rerank - after_fusion) * 1000,
            snippet_ms=(after_snippet - after_rerank) * 1000,
            total_ms=(after_snippet - started) * 1000,
        )
        return SearchPage(
            query=query,
            page=page,
            page_size=self.page_size,
            total_hits=total_hits,
            total_pages=total_pages,
            results=results,
            timings=timings,
            branch_scores=branch_scores,
        )
