"""Chấm điểm và chọn câu trích dẫn từ abstract.

Snippet là **trích nguyên văn**: không sinh văn bản, không tóm tắt bằng LLM.
Phần tô sáng chạy trên text gốc rồi mới escape HTML, nên không thể phá cấu
trúc trang.
"""

from __future__ import annotations

import hashlib
import html
import logging
import re
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

from trec_covid.preprocess.text import query_terms
from trec_covid.schemas import DocumentRecord, SnippetResult
from trec_covid.snippet.splitter import split_sentences

_TOKEN = re.compile(r"\b\w+\b", re.UNICODE)
_EDGE_PUNCT = re.compile(r"^\W+|\W+$", re.UNICODE)

logger = logging.getLogger(__name__)

_EMPTY_HTML = '<span class="text-muted">Không có tóm tắt</span>'


def _stem(token: str) -> str:
    """Stem nhẹ, đủ để ``treatments`` khớp ``treatment`` mà không cần thư viện mới."""
    word = _EDGE_PUNCT.sub("", token.lower())
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("es"):
        base = word[:-2]
        if base.endswith(("s", "x", "z", "ch", "sh")):
            return base
        return word[:-1]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    if word.endswith("ly") and len(word) > 5:
        return word[:-2]
    return word


def _keyword_stems(keywords: Sequence[str]) -> set[str]:
    return {_stem(keyword) for keyword in keywords if keyword and keyword.strip()}


def highlight_terms(
    text: str,
    keywords: Sequence[str],
    *,
    css_class: str = "hl",
) -> str:
    """Escape ``text`` rồi bọc các token khớp keyword trong ``<mark>``.

    So khớp theo token (không khớp giữa từ) và stem nhẹ, nên ``treatment``
    vẫn tô được ``treatments``. Không bao giờ chạy regex trên HTML đã escape.
    """
    stems = _keyword_stems(keywords)
    if not stems:
        return html.escape(text, quote=False)

    attr = html.escape(css_class, quote=True)
    pieces: list[str] = []
    last = 0

    for match in _TOKEN.finditer(text):
        if _stem(match.group()) not in stems:
            continue
        pieces.append(html.escape(text[last : match.start()], quote=False))
        pieces.append(f'<mark class="{attr}">{html.escape(match.group(), quote=False)}</mark>')
        last = match.end()

    pieces.append(html.escape(text[last:], quote=False))
    return "".join(pieces)


def truncate_sentence(
    sentence: str,
    keywords: Sequence[str],
    *,
    max_words: int = 40,
) -> str:
    """Cắt câu dài thành cửa sổ quanh keyword đầu tiên, không làm mất keyword.

    Câu ngắn hơn hoặc bằng ``max_words`` được trả nguyên văn.
    """
    words = sentence.split()
    if len(words) <= max_words:
        return sentence

    stems = _keyword_stems(keywords)
    keyword_index = 0
    for index, word in enumerate(words):
        if _stem(word) in stems:
            keyword_index = index
            break

    start = max(0, min(keyword_index - max_words // 2, len(words) - max_words))
    end = start + max_words
    window = " ".join(words[start:end])
    if start > 0:
        window = "… " + window
    if end < len(words):
        window = window + " …"
    return window


# ---------------------------------------------------------------------------
# Chọn câu + cache
# ---------------------------------------------------------------------------


class SnippetGenerator:
    """Chọn một câu trích dẫn cho mỗi tài liệu trong trang hiện tại.

    Bộ chấm mặc định là MedCPT Cross-Encoder **đang dùng cho rerank** — truyền
    cùng instance vào để không nạp model thứ hai. Nếu model lỗi, tự lùi về
    lexical cho request đó thay vì làm hỏng trang kết quả.
    """

    def __init__(
        self,
        *,
        scorer: Any | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self._config = dict(config or {})
        self._scorer = scorer
        self._cache: OrderedDict[tuple[str, str], SnippetResult] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._score_lock = threading.Lock()

        splitter_cfg = self._config.get("splitter") or {}
        scoring_cfg = self._config.get("scoring") or {}
        highlight_cfg = self._config.get("highlight") or {}
        cache_cfg = self._config.get("cache") or {}

        self._abbreviations = tuple(splitter_cfg.get("abbreviations") or ())
        self._min_length = int(splitter_cfg.get("min_length", 30))
        self._max_candidates = int(self._config.get("max_sentences_per_doc", 5))
        self._max_words = int(self._config.get("truncate_words", 40))
        self._method = str(scoring_cfg.get("method", "cross_encoder"))
        self._css_class = str(highlight_cfg.get("css_class", "hl"))
        self._cache_enabled = bool(cache_cfg.get("enabled", True))
        self._cache_size = int(cache_cfg.get("max_entries", 500))

    # -- chấm điểm ---------------------------------------------------------

    def _ensure_scorer(self) -> Any:
        if self._scorer is None:
            from trec_covid.rerank.pipeline import default_scorer

            self._scorer = default_scorer()
        return self._scorer

    def _score(self, query: str, texts: Sequence[str]) -> list[float]:
        with self._score_lock:
            scorer = self._ensure_scorer()
            return [float(value) for value in scorer(query, list(texts))]

    def _lexical_scores(self, query: str, texts: Sequence[str]) -> list[float]:
        stems = _keyword_stems(self._keywords(query))
        if not stems:
            return [0.0 for _ in texts]
        scores = []
        for text in texts:
            matched = {_stem(token) for token in _TOKEN.findall(text)} & stems
            scores.append(len(matched) / len(stems))
        return scores

    def _keywords(self, query: str) -> list[str]:
        return list(dict.fromkeys(query_terms(query)))

    # -- chọn câu ----------------------------------------------------------

    @staticmethod
    def _is_junk(sentence: str) -> bool:
        lowered = sentence.lower().strip()
        if lowered.startswith(
            ("©", "copyright", "all rights reserved", "doi:", "http://", "https://", "www.")
        ):
            return True
        return not re.sub(r"[\W\d_]+", "", sentence, flags=re.UNICODE)

    def _select(self, query: str, abstract: str) -> tuple[int, str, float, bool]:
        """Trả ``(sentence_index, sentence, score, has_abstract)``."""
        if not abstract or not abstract.strip():
            return -1, "", 0.0, False

        sentences = split_sentences(abstract, abbreviations=self._abbreviations)
        if not sentences:
            return -1, "", 0.0, False

        keywords = self._keywords(query)
        stems = _keyword_stems(keywords)
        candidates: list[tuple[int, str]] = []
        for index, sentence in enumerate(sentences):
            if len(sentence) < self._min_length or self._is_junk(sentence):
                continue
            tokens = {_stem(token) for token in _TOKEN.findall(sentence)}
            if stems and not (tokens & stems):
                continue
            candidates.append((index, sentence))
            if len(candidates) >= self._max_candidates:
                break

        if not candidates:
            return 0, sentences[0], 0.0, True

        texts = [sentence for _, sentence in candidates]
        scores = self._lexical_scores(query, texts)
        if self._method != "lexical":
            try:
                scores = self._score(query, texts)
            except Exception:  # noqa: BLE001 - model lỗi không được làm sập trang
                logger.warning("Cross-Encoder lỗi khi chấm snippet; dùng lexical", exc_info=True)

        best = max(
            range(len(candidates)),
            key=lambda i: (scores[i], -candidates[i][0]),
        )
        index, sentence = candidates[best]
        return index, sentence, float(scores[best]), True

    # -- cache -------------------------------------------------------------

    @staticmethod
    def _cache_key(query: str, cord_uid: str) -> tuple[str, str]:
        digest = hashlib.sha1(query.strip().lower().encode("utf-8")).hexdigest()[:16]
        return digest, cord_uid

    def _remember(self, key: tuple[str, str], result: SnippetResult) -> None:
        if not self._cache_enabled:
            return
        with self._cache_lock:
            self._cache[key] = result
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    def _lookup(self, key: tuple[str, str]) -> SnippetResult | None:
        if not self._cache_enabled:
            return None
        with self._cache_lock:
            result = self._cache.get(key)
            if result is not None:
                self._cache.move_to_end(key)
            return result

    # -- API ---------------------------------------------------------------

    def generate(
        self,
        query: str,
        documents: Sequence[DocumentRecord],
    ) -> dict[str, SnippetResult]:
        """Sinh snippet cho từng tài liệu, giữ nguyên thứ tự đầu vào."""
        results: dict[str, SnippetResult] = {}
        keywords = self._keywords(query)

        for document in documents:
            key = self._cache_key(query, document.cord_uid)
            cached = self._lookup(key)
            if cached is not None:
                results[document.cord_uid] = cached
                continue

            index, sentence, score, has_abstract = self._select(query, document.abstract)
            if has_abstract:
                sentence = truncate_sentence(
                    sentence,
                    keywords,
                    max_words=self._max_words,
                )
                highlighted = highlight_terms(
                    sentence,
                    keywords,
                    css_class=self._css_class,
                )
            else:
                highlighted = _EMPTY_HTML

            result = SnippetResult(
                cord_uid=document.cord_uid,
                sentence=sentence,
                sentence_index=index,
                score=score,
                highlighted_html=highlighted,
                has_abstract=has_abstract,
            )
            self._remember(key, result)
            results[document.cord_uid] = result

        return results


_default_generator: SnippetGenerator | None = None
_default_lock = threading.Lock()


def generate_snippets(
    query: str,
    documents: Sequence[DocumentRecord],
    *,
    config: Mapping[str, Any] | None = None,
    scorer: Any | None = None,
) -> dict[str, SnippetResult]:
    """API cấp module, dùng generator mặc định (cache dùng chung) khi không có config."""
    global _default_generator

    if config is not None or scorer is not None:
        return SnippetGenerator(scorer=scorer, config=config).generate(query, documents)

    with _default_lock:
        if _default_generator is None:
            _default_generator = SnippetGenerator()
        generator = _default_generator
    return generator.generate(query, documents)


def clear_cache() -> None:
    """Xoá cache của generator mặc định (dùng trong test hoặc khi đổi cấu hình)."""
    global _default_generator
    with _default_lock:
        _default_generator = None
