"""Test pipeline: truy vấn COVID -> BM25 + Dense -> Fusion -> Rerank.

Kiểm tra:
1. Hàm search_bm25() và search_dense() trả về đúng ScoredDocument.
2. Định dạng khớp docs/DATA_CONTRACTS.md.
3. Có thể đưa vào fuse() và rerank().
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # noqa: E402

from trec_covid.config import load_config, resolve_any_path  # noqa: E402
from trec_covid.evaluate.run_writer import read_run, write_run  # noqa: E402
from trec_covid.fuse.rrf import fuse  # noqa: E402
from trec_covid.postfilter.residual import apply_postfilter, load_judged  # noqa: E402
from trec_covid.rerank.cross_encoder import rerank  # noqa: E402
from trec_covid.rerank.pipeline import default_docs, default_scorer  # noqa: E402
from trec_covid.retrieve.bm25 import search_bm25  # noqa: E402
from trec_covid.retrieve.dense import search_dense  # noqa: E402
from trec_covid.schemas import ScoredDocument  # noqa: E402


def utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def validate_scored_documents(docs: list[ScoredDocument], source: str) -> bool:
    """Kiểm tra danh sách ScoredDocument đúng hợp đồng."""
    if not docs:
        print(f"  [{source}] CẢNH BÁO: danh sách rỗng")
        return False

    ok = True
    for i, doc in enumerate(docs[:5]):
        if not isinstance(doc.cord_uid, str) or not doc.cord_uid:
            print(f"  [{source}] LỖI dòng {i}: cord_uid rỗng hoặc không phải str")
            ok = False
        if not isinstance(doc.score, (int, float)):
            print(f"  [{source}] LỖI dòng {i}: score không phải số")
            ok = False
        if not isinstance(doc.rank, int) or doc.rank < 1:
            print(f"  [{source}] LỖI dòng {i}: rank không hợp lệ ({doc.rank})")
            ok = False
        if doc.source != source:
            print(f"  [{source}] LỖI dòng {i}: source sai ({doc.source})")
            ok = False
        if i > 0 and doc.rank != i + 1:
            print(
                f"  [{source}] LỖI dòng {i}: rank không liên tục "
                f"({doc.rank} != {i + 1})"
            )
            ok = False
        if i > 0 and doc.score > docs[i - 1].score + 1e-9:
            print(
                f"  [{source}] LỖI dòng {i}: score không giảm dần "
                f"({doc.score} > {docs[i - 1].score})"
            )
            ok = False

    if ok:
        print(
            f"  [{source}] OK: {len(docs)} kết quả, "
            f"top-1: {docs[0].cord_uid} (score={docs[0].score:.4f})"
        )
    return ok


def main() -> int:
    utf8_console()

    test_query = "coronavirus treatment remdesivir efficacy"
    print(f"\n{'=' * 60}")
    print(f"TRUY VẤN TEST: {test_query}")
    print(f"{'=' * 60}\n")

    bm25_cfg = load_config("bm25")
    dense_cfg = load_config("dense")
    fusion_cfg = load_config("fusion")
    rerank_cfg = load_config("rerank")

    all_ok = True

    print("[1] Gọi search_bm25()...")
    bm25_results = search_bm25(test_query, top_k=20, config=bm25_cfg)
    all_ok &= validate_scored_documents(bm25_results, "bm25")

    print("\n[2] Gọi search_dense()...")
    dense_results = search_dense(test_query, top_k=20, config=dense_cfg)
    all_ok &= validate_scored_documents(dense_results, "dense")

    print("\n[3] Test Fusion (RRF/Convex)...")
    fused = fuse(bm25_results, dense_results, fusion_cfg)
    fusion_source = str(fusion_cfg.get("active", "fusion"))
    all_ok &= validate_scored_documents(fused, fusion_source)

    print("\n[4] Test Rerank (Cross-Encoder)...")
    docs = default_docs()
    scorer = default_scorer()
    top_k = int(rerank_cfg["top_k"])
    reranked = rerank(test_query, fused, docs, scorer, top_k=top_k)
    all_ok &= validate_scored_documents(reranked, "rerank")

    print("\n[5] Test Postfilter (judged)...")
    from trec_covid.evaluate.trec_eval import load_qrels

    qrels = load_qrels(resolve_any_path(load_config("base"), "qrels", "competition"))
    judged = load_judged(qrels)
    postfiltered = apply_postfilter(reranked, mode="judged", topic_id="test", judged=judged)
    print(f"  [postfilter] OK: {len(postfiltered)} kết quả sau lọc judged")

    print("\n[6] Test write_run + read_run (round-trip)...")
    run_dict = {"test": postfiltered}
    test_out = Path("runs/test_pipeline.txt")
    write_run(run_dict, test_out, "test")
    read_back = read_run(test_out)
    roundtrip_ok = len(read_back["test"]) == len(postfiltered)
    all_ok &= roundtrip_ok
    print(
        f"  [write/read] {'OK' if roundtrip_ok else 'LỖI'}: ghi {len(postfiltered)} dòng, "
        f"đọc lại {len(read_back['test'])} dòng"
    )

    print(f"\n{'=' * 60}")
    if all_ok:
        print("TẤT CẢ KIỂM TRA ĐÃ PASS - Pipeline hoạt động đúng!")
    else:
        print("CÓ KIỂM TRA THẤT BẠI - Xem chi tiết ở trên.")
    print(f"{'=' * 60}\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
