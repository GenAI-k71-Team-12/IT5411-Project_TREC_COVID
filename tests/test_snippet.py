"""Test tách câu, tô sáng và chọn câu trích dẫn (GĐ4)."""

from __future__ import annotations

from trec_covid.snippet.scorer import highlight_terms, truncate_sentence
from trec_covid.snippet.splitter import split_sentences


def test_empty_text_returns_empty_list():
    assert split_sentences("") == []
    assert split_sentences("   \n\t ") == []


def test_abbreviations_units_and_initials_do_not_split():
    text = "Dr. J. Smith led the trial. The dose was 0.5 mg. Daily dosing continued."
    assert split_sentences(text) == [
        "Dr. J. Smith led the trial.",
        "The dose was 0.5 mg. Daily dosing continued.",
    ]


def test_year_ending_sentence_still_splits():
    text = "The outbreak began in 2019. The next wave arrived in 2020. Vaccines followed."
    assert split_sentences(text) == [
        "The outbreak began in 2019.",
        "The next wave arrived in 2020.",
        "Vaccines followed.",
    ]


def test_et_al_followed_by_capital_does_not_split():
    text = "The Smith et al. Group enrolled patients. The trial continued."
    assert split_sentences(text) == [
        "The Smith et al. Group enrolled patients.",
        "The trial continued.",
    ]


def test_fig_reference_does_not_split():
    text = "See Fig. 2 for the flowchart. It shows the enrollment."
    assert split_sentences(text) == [
        "See Fig. 2 for the flowchart.",
        "It shows the enrollment.",
    ]


def test_latin_abbreviations_do_not_split():
    text = "The assay (i.e. PCR) was used. It was sensitive (e.g. at 0.1 ng.)."
    assert split_sentences(text) == [
        "The assay (i.e. PCR) was used.",
        "It was sensitive (e.g. at 0.1 ng.).",
    ]


def test_parenthetical_sentence_boundary():
    text = "Treatment improved outcomes. (See supplementary data.) The trial ended."
    assert split_sentences(text) == [
        "Treatment improved outcomes.",
        "(See supplementary data.)",
        "The trial ended.",
    ]


def test_five_complex_abstracts_are_not_cut_short():
    text = (
        "BACKGROUND: In December 2019, pneumonia was detected. "
        "We enrolled 41 patients (median age 49 years; 0.5 mg. daily). "
        "The Fig. 2 panel shows outcomes. "
        "Authors et al. The cohort improved. "
        "CONCLUSIONS: Treatment was safe."
    )
    sentences = split_sentences(text)
    assert len(sentences) == 5
    assert sentences[0].startswith("BACKGROUND:")
    assert sentences[-1] == "CONCLUSIONS: Treatment was safe."


def test_reassembling_sentences_preserves_all_text():
    text = (
        "The outbreak began in 2019. The next wave arrived in 2020. "
        "Dr. J. Smith led the trial. The dose was 0.5 mg. Daily dosing continued."
    )
    assert " ".join(split_sentences(text)) == " ".join(text.split())


def test_highlight_escapes_html_before_marking():
    out = highlight_terms("Use <b>remdesivir</b> for COVID-19.", ["remdesivir", "covid"])
    assert "<b>" not in out
    assert "&lt;b&gt;" in out
    assert '<mark class="hl">remdesivir</mark>' in out
    assert '<mark class="hl">COVID</mark>' in out


def test_highlight_matches_plural_variant():
    out = highlight_terms("Two treatments reduced deaths.", ["treatment", "death"])
    assert out.count("<mark") == 2


def test_highlight_does_not_match_inside_word():
    assert "<mark" not in highlight_terms("heart attack", ["art"])


def test_highlight_custom_css_class():
    out = highlight_terms("COVID-19 is here.", ["covid"], css_class="hl2")
    assert '<mark class="hl2">COVID</mark>' in out


def test_truncate_keeps_keyword_near_end():
    sentence = ("word " * 60 + "remdesivir " + "tail " * 5).strip()
    out = truncate_sentence(sentence, ["remdesivir"], max_words=40)
    assert "remdesivir" in out
    assert len(out.split()) <= 42
    assert out.startswith("\u2026") or out.endswith("\u2026")


def test_truncate_returns_short_sentence_unchanged():
    sentence = "A short sentence."
    assert truncate_sentence(sentence, ["short"], max_words=40) == sentence


def test_truncate_window_contains_keyword_at_start():
    sentence = ("remdesivir " + "word " * 60).strip()
    out = truncate_sentence(sentence, ["remdesivir"], max_words=40)
    assert "remdesivir" in out
    assert out.endswith("\u2026")
