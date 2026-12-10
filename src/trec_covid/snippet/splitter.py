"""Tách abstract thành câu, chạy lúc truy vấn cho 10 bài mỗi trang.

Quy tắc: chỉ cắt tại ``.``/``?``/``!`` khi ký tự kế tiếp (sau khoảng trắng)
là chữ hoa, chữ số, dấu mở ngoặc hoặc nháy mở. Không cắt sau viết tắt y sinh,
đơn vị đo, chữ cái đầu tên, số thập phân hay ellipsis.

Khác với bản nháp cũ: dấu chấm sau **năm** vẫn là biên câu
(``in 2020. The next`` phải cắt), nên không dùng quy tắc "chữ số trước dấu
chấm thì bỏ qua".
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Viết tắt thường gặp trong abstract y sinh. So khớp lowercase, đã bỏ dấu chấm.
DEFAULT_ABBREVIATIONS = frozenset(
    {
        "al",
        "approx",
        "ca",
        "cf",
        "cm",
        "dl",
        "dr",
        "e.g",
        "eq",
        "eqs",
        "fig",
        "hr",
        "hrs",
        "i.e",
        "iu",
        "kg",
        "l",
        "mg",
        "min",
        "ml",
        "mm",
        "mr",
        "mrs",
        "ms",
        "ng",
        "nm",
        "no",
        "pg",
        "prof",
        "ref",
        "resp",
        "sec",
        "st",
        "u",
        "vs",
        "vol",
        "wt",
        "µg",
        "μg",
    }
)

# Dấu kết câu + các dấu đóng đi kèm (ngoặc, nháy), rồi mới đến khoảng trắng.
_TERMINAL = re.compile(r"[.!?]+[\)\]\"”’']*(?=\s)")
_WORD_BEFORE_PERIOD = re.compile(r"([A-Za-z][A-Za-z.]*)\.$")
_OPENERS = "([{"


def _normalise_token(token: str) -> str:
    return token.lower().rstrip(".")


def _is_abbreviation(
    text: str,
    period_index: int,
    abbreviations: frozenset[str],
) -> bool:
    """True nếu dấu chấm tại ``period_index`` thuộc viết tắt/chữ số, không phải biên câu."""
    match = _WORD_BEFORE_PERIOD.search(text[: period_index + 1])
    if not match:
        return False

    token = match.group(1)
    normalised = _normalise_token(token)

    if normalised in abbreviations:
        return True
    if len(token) == 1 and token.isupper():
        return True
    # U.S., J.R.R. ... coi là viết tắt; cắt sau chúng dễ sai hơn là bỏ sót.
    if "." in token and all(len(part) == 1 for part in token.split(".")):
        return True
    return False


def _starts_new_sentence(text: str, position: int) -> bool:
    rest = text[position:].lstrip()
    if not rest:
        return False

    first = rest[0]
    if first in _OPENERS:
        return True
    if first.isupper() or first.isdigit():
        return True
    if first in "\"'“‘":
        return len(rest) > 1 and (rest[1].isupper() or rest[1].isdigit() or rest[1] in _OPENERS)
    return False


def split_sentences(
    text: str,
    *,
    abbreviations: Iterable[str] | None = None,
) -> list[str]:
    """Tách ``text`` thành câu, giữ nguyên dấu câu và thứ tự.

    Args:
        text: abstract hoặc một đoạn văn bản.
        abbreviations: viết tắt bổ sung; mặc định dùng ``DEFAULT_ABBREVIATIONS``.

    Returns:
        Danh sách câu đã strip; ``[]`` nếu đầu vào rỗng.
    """
    if not text or not text.strip():
        return []

    words = abbreviations or DEFAULT_ABBREVIATIONS
    extra = {_normalise_token(item) for item in words}
    known = DEFAULT_ABBREVIATIONS | frozenset(extra)

    normalised = re.sub(r"\s+", " ", text).strip()
    sentences: list[str] = []
    start = 0

    for match in _TERMINAL.finditer(normalised):
        period_index = match.start()
        if normalised[period_index] == "." and _is_abbreviation(
            normalised, period_index, known
        ):
            continue
        if not _starts_new_sentence(normalised, match.end()):
            continue

        sentence = normalised[start : match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()

    remainder = normalised[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences
