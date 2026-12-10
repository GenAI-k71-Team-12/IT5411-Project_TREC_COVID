"""Chấm điểm và chọn câu trích dẫn từ abstract.

Snippet là **trích nguyên văn**: không sinh văn bản, không tóm tắt bằng LLM.
Phần tô sáng chạy trên text gốc rồi mới escape HTML, nên không thể phá cấu
trúc trang.
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence

_TOKEN = re.compile(r"\b\w+\b", re.UNICODE)
_EDGE_PUNCT = re.compile(r"^\W+|\W+$", re.UNICODE)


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
