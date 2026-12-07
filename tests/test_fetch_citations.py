"""OpenAlex result -> arXiv ID mapping (no network)."""
from ingestion.fetch_citations import _arxiv_keys


def test_preprint_only_work_matches_on_doi():
    w = {"doi": "https://doi.org/10.48550/arxiv.1706.03762", "locations": []}
    assert _arxiv_keys(w) == {"1706.03762"}


def test_published_work_matches_via_arxiv_location():
    # OpenAlex returns the journal DOI once a paper is published; the arXiv link is only
    # in `locations`. This shape stored 0 citations for most well-cited papers.
    w = {
        "doi": "https://doi.org/10.1007/s10817-020-09580-x",
        "locations": [
            {"landing_page_url": "https://doi.org/10.1007/s10817-020-09580-x"},
            {"landing_page_url": "http://arxiv.org/abs/1804.00596"},
        ],
    }
    assert _arxiv_keys(w) == {"1804.00596"}


def test_version_suffix_and_pdf_urls_are_stripped():
    w = {"doi": None, "locations": [
        {"landing_page_url": "https://arxiv.org/abs/1804.00596v3"},
        {"pdf_url": "https://arxiv.org/pdf/1811.03970v2.pdf"},
    ]}
    assert _arxiv_keys(w) == {"1804.00596", "1811.03970"}


def test_unrelated_work_yields_no_keys():
    assert _arxiv_keys({"doi": "https://doi.org/10.1/x", "locations": [{"landing_page_url": "https://example.org/a"}]}) == set()
    assert _arxiv_keys({}) == set()
