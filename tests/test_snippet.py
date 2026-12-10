"""Test tách câu, tô sáng và chọn câu trích dẫn (GĐ4)."""

from __future__ import annotations

from trec_covid.schemas import DocumentRecord
from trec_covid.snippet.scorer import SnippetGenerator, highlight_terms, truncate_sentence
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

CFG = {
    "max_sentences_per_doc": 5,
    "sentences_in_output": 1,
    "truncate_words": 40,
    "splitter": {"min_length": 10, "abbreviations": ["al", "e.g", "i.e", "vs", "Fig", "No", "Dr"]},
    "scoring": {"method": "cross_encoder"},
    "highlight": {"stem": True, "css_class": "hl"},
    "cache": {"enabled": True, "max_entries": 500},
}


class FakeScorer:
    def __init__(self, scores=None, *, fail=False):
        self.scores = scores or {}
        self.fail = fail
        self.calls = []

    def __call__(self, query, articles):
        self.calls.append((query, list(articles)))
        if self.fail:
            raise RuntimeError("model boom")
        return [self.scores.get(article, 0.0) for article in articles]


def test_selects_keyword_sentence_with_highest_ce_score():
    doc = DocumentRecord(
        "d1",
        "T",
        "Short intro. The vaccine was effective. Other vaccine text.",
    )
    scorer = FakeScorer(
        {
            "The vaccine was effective.": 10.0,
            "Other vaccine text.": 2.0,
        }
    )
    result = SnippetGenerator(scorer=scorer, config=CFG).generate("vaccine", [doc])["d1"]
    assert result.sentence == "The vaccine was effective."
    assert result.sentence_index == 1
    assert result.score == 10.0
    assert '<mark class="hl">vaccine</mark>' in result.highlighted_html


def test_falls_back_to_first_sentence_when_no_keyword():
    doc = DocumentRecord("d1", "T", "First sentence here. Second sentence there.")
    result = (
        SnippetGenerator(scorer=FakeScorer(), config=CFG)
        .generate("remdesivir", [doc])["d1"]
    )
    assert result.sentence == "First sentence here."
    assert result.sentence_index == 0
    assert result.score == 0.0
    assert result.has_abstract is True


def test_empty_abstract_contract():
    doc = DocumentRecord("d1", "Only title", "")
    result = (
        SnippetGenerator(scorer=FakeScorer(), config=CFG)
        .generate("covid", [doc])["d1"]
    )
    assert result.sentence == ""
    assert result.sentence_index == -1
    assert result.score == 0.0
    assert result.has_abstract is False
    assert "Không có tóm tắt" in result.highlighted_html


def test_cache_hit_skips_scorer_on_second_call():
    doc = DocumentRecord("d1", "T", "The vaccine was effective in 2020.")
    scorer = FakeScorer({"The vaccine was effective in 2020.": 7.0})
    generator = SnippetGenerator(scorer=scorer, config=CFG)
    first = generator.generate("vaccine", [doc])["d1"]
    second = generator.generate("vaccine", [doc])["d1"]
    assert first == second
    assert len(scorer.calls) == 1


def test_lexical_method_does_not_call_scorer():
    doc = DocumentRecord("d1", "T", "The vaccine was effective in 2020.")
    scorer = FakeScorer(fail=True)
    cfg = {**CFG, "scoring": {"method": "lexical"}}
    result = SnippetGenerator(scorer=scorer, config=cfg).generate("vaccine", [doc])["d1"]
    assert scorer.calls == []
    assert result.sentence == "The vaccine was effective in 2020."
    assert result.score > 0


def test_scorer_failure_falls_back_to_lexical():
    doc = DocumentRecord("d1", "T", "The vaccine was effective in 2020.")
    result = (
        SnippetGenerator(scorer=FakeScorer(fail=True), config=CFG)
        .generate("vaccine", [doc])["d1"]
    )
    assert result.sentence == "The vaccine was effective in 2020."
    assert result.score > 0


def test_sentence_is_verbatim_substring_of_abstract():
    abstract = "BACKGROUND: The trial enrolled patients. The vaccine reduced deaths by 30%."
    doc = DocumentRecord("d1", "T", abstract)
    result = (
        SnippetGenerator(scorer=FakeScorer(), config=CFG)
        .generate("vaccine", [doc])["d1"]
    )
    assert result.sentence in abstract


def test_truncation_keeps_keyword_for_long_sentence():
    abstract = ("word " * 60 + "vaccine " + "tail " * 5).strip() + "."
    doc = DocumentRecord("d1", "T", abstract)
    result = (
        SnippetGenerator(scorer=FakeScorer(), config=CFG)
        .generate("vaccine", [doc])["d1"]
    )
    assert "vaccine" in result.sentence
    assert "…" in result.sentence


def test_generate_snippets_helper_returns_all_documents():
    docs = [
        DocumentRecord("d1", "T1", "The vaccine was effective."),
        DocumentRecord("d2", "T2", ""),
    ]
    results = SnippetGenerator(scorer=FakeScorer(), config=CFG).generate("vaccine", docs)
    assert set(results) == {"d1", "d2"}
    assert results["d2"].has_abstract is False


def test_config_abbreviations_are_all_strings():
    from trec_covid.config import load_config

    abbreviations = load_config("snippet")["splitter"]["abbreviations"]

    assert abbreviations
    assert all(isinstance(item, str) for item in abbreviations)


def test_config_highlight_class_reaches_generated_snippet():
    from trec_covid.config import load_config

    config = load_config("snippet")
    doc = DocumentRecord("d1", "T", "The vaccine was effective in 2020.")
    result = SnippetGenerator(scorer=FakeScorer(), config=config).generate("vaccine", [doc])["d1"]

    assert '<mark class="hl">vaccine</mark>' in result.highlighted_html
