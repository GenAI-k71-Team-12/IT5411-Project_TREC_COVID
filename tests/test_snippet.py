"""Test tách câu, tô sáng và chọn câu trích dẫn (GĐ4)."""

from __future__ import annotations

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
