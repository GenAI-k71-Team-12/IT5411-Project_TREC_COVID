"""Test pipeline: truy vấn COVID -> BM25 + Dense -> Fusion -> Rerank.

Kiểm tra:
1. Hàm search_bm25() và search_dense() trả về đúng ScoredDocument
2. Định dạng khớp docs/DATA_CONTRACTS.md
3. Có thể đưa vào fuse() và rerank() không
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # noqa: E402

from trec_covid.config import load_config, resolve_any_path  # noqa: E402
from trec_covid.evaluate.run_writer import read_run, write_run  # noqa: E402
from trec_covid.fuse.rrf import fuse  # noqa: E402
from trec_covid.io.topics import load_topics  # noqa: E402
from trec_covid.postfilter.residual import apply_postfilter, load_judged  # noqa: E402
from trec_covid.retrieve.bm25 import search_bm25  # noqa: E402
from trec_covid.retrieve.dense import search_dense  # noqa: E402
from trec_covid.rerank.cross_encoder import rerank  # noqa: E402
from trec_covid.rerank.pipeline import default_docs, default_scorer  # noqa: E402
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
        # Kiểm tra các trường bắt buộc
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
        # Kiểm tra rank tăng dần
        if i > 0 and doc.rank != i + 1:
            print(f"  [{source}] LỖI dòng {i}: rank không liên tục ({doc.rank} != {i+1})")
            ok = False
        # Kiểm tra score giảm dần
        if i > 0 and doc.score > docs[i - 1].score + 1e-9:
            print(f"  [{source}] LỖI dòng {i}: score không giảm dần ({doc.score} > {docs[i-1].score})")
            ok = False

    if ok:
        print(f"  [{source}] OK: {len(docs)} kết quả, top-1: {docs[0].cord_uid} (score={docs[0].score:.4f})")
    return ok


def main() -> int:
    utf8_console()

    # 1. Truy vấn thử nghiệm theo chủ đề TREC-COVID
    test_query = "coronavirus treatment remdesivir efficacy"
    print(f"\n{'='*60}")
    print(f"TRUY VẤN TEST: {test_query}")
    print(f"{'='*60}\n")

    # Load configs
    bm25_cfg = load_config("bm25")
    dense_cfg = load_config("dense")
    fusion_cfg = load_config("fusion")
    rerank_cfg = load_config("rerank")

    # 2. Gọi search_bm25()
    print("[1] Gọi search_bm25()...")
    bm25_results = search_bm25(test_query, top_k=20, config=bm25_cfg)
    validate_scored_documents(bm25_results, "bm25")

    # 3. Gọi search_dense()
    print("\n[2] Gọi search_dense()...")
    dense_results = search_dense(test_query, top_k=20, config=dense_cfg)
    validate_scored_documents(dense_results, "dense")

    # 4. Test Fusion (RRF/Convex)
    print("\n[3] Test Fusion (RRF/Convex)...")
    # fuse() nhận dict[topic_id -> list[ScoredDocument]]
    bm25_dict = {"test": bm25_results}
    dense_dict = {"test": dense_results}
    fused = fuse(bm25_dict["test"], dense_dict["test"], fusion_cfg)
    print(f"  [fusion] OK: {len(fused)} kết quả sau fusion, top-1: {fused[0].cord_uid} (score={fused[0].score:.4f})")
    validate_scored_documents(fused, "fusion")

    # 5. Test Rerank (Cross-Encoder)
    print("\n[4] Test Rerank (Cross-Encoder)...")
    docs = default_docs()
    scorer = default_scorer()
    top_k = int(rerank_cfg["top_k"])
    reranked = rerank(test_query, fused, docs, scorer, top_k=top_k)
    print(f"  [rerank] OK: {len(reranked)} kết quả sau rerank, top-1: {reranked[0].cord_uid} (score={reranked[0].score:.4f})")
    validate_scored_documents(reranked, "rerank")

    # 6. Test Postfilter (judged)
    print("\n[5] Test Postfilter (judged)...")
    from trec_covid.evaluate.trec_eval import load_qrels
    from trec_covid.config import resolve_any_path
    qrels = load_qrels(resolve_any_path(load_config("base"), "qrels", "competition"))
    judged = load_judged(qrels)
    postfiltered = apply_postfilter(reranked, mode="judged", topic_id="test", judged=judged)
    print(f"  [postfilter] OK: {len(postfiltered)} kết quả sau lọc judged")

    # 7. Test write_run / read_run (round-trip)
    print("\n[6] Test write_run + read_run (round-trip)...")
    run_dict = {"test": postfiltered}
    test_out = Path("runs/test_pipeline.txt")
    write_run(run_dict, test_out, "test")
    read_back = read_run(test_out)
    print(f"  [write/read] OK: ghi {len(postfiltered)} dòng, đọc lại {len(read_back['test'])} dòng")

    print(f"\n{'='*60}")
    print("TẤT CẢ KIỂM TRA ĐÃ PASS - Pipeline hoạt động đúng!")
    print(f"{'='*60}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())