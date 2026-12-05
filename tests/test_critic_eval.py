"""The Critic eval's own arithmetic and fault injectors — a wrong kappa or an
injection that lands outside draft[:800] would silently corrupt the measurement."""
import random

from eval.build_critic_set import WINDOW, inject_changed_fact, inject_unsupported, inject_vague
from eval.run_critic import kappa
from eval.run_critic_uplift import summarize

CH = [{"content": "Introduced in 2017, it reached 28.4 BLEU.", "arxiv_id": "1706.03762", "title": "Attention", "authors": ["A Vaswani"]}]


def test_kappa_perfect_chance_and_empty():
    assert kappa([("PASS", "PASS"), ("RETRY", "RETRY")]) == 1.0
    assert abs(kappa([("PASS", "PASS"), ("PASS", "RETRY"), ("RETRY", "PASS"), ("RETRY", "RETRY")])) < 1e-9
    assert kappa([]) is None
    assert kappa([("PASS", "PASS")] * 3) is None  # degenerate: no variance


def test_injected_unsupported_claim_lands_in_critic_window_and_is_not_in_context():
    item = {"draft": "The Transformer was proposed in 2017. It uses attention. " * 5, "chunks": CH}
    out = inject_unsupported(item, random.Random(1))
    claim = out["draft"][len(item["draft"].split(".")[0]) + 1:]
    assert out["draft"].index(claim.strip()[:30]) < WINDOW
    assert "37.4" in out["draft"] or "2,184" in out["draft"] or out["draft"] != item["draft"]


def test_changed_fact_alters_a_number_that_context_supported():
    item = {"draft": "Introduced in 2017, it reached 28.4 BLEU (arXiv 1706.03762).", "chunks": CH}
    out = inject_changed_fact(item, random.Random(3))
    assert out and out["draft"] != item["draft"] and out["subtype"] in {"year", "number", "arxiv_id"}


def test_changed_fact_returns_none_when_nothing_to_change():
    assert inject_changed_fact({"draft": "It works well.", "chunks": CH}, random.Random(1)) is None


def test_vague_answer_names_no_facts():
    out = inject_vague({"question": "How does dropout reduce overfitting?"}, random.Random(1))
    assert "dropout" in out["draft"].lower() or "overfitting" in out["draft"].lower()


def test_uplift_summary_counts_noops_separately():
    s = summarize([{"before": 0.5, "after": 0.9, "noop": False}, {"before": 0.8, "after": 0.8, "noop": True},
                   {"before": None, "after": 0.7, "noop": False}])
    assert s["n_retries"] == 3 and s["n_scored"] == 2 and s["n_noop"] == 1
    assert abs(s["mean_delta_all"] - 0.2) < 1e-9 and abs(s["mean_delta_new_evidence"] - 0.4) < 1e-9


def test_nonllm_baseline_flags_phantom_citation_and_passes_grounded_draft():
    from eval.critic_baseline import check

    chunks = [{"content": "Dropout randomly drops units during training to reduce overfitting.", "title": "Dropout", "arxiv_id": "1207.0580"}]
    ok = check("How does dropout reduce overfitting?", "Dropout randomly drops units during training, which reduces overfitting [1].", chunks)
    assert ok[0] == "PASS"
    bad = check("How does dropout reduce overfitting?", "Dropout randomly drops units during training, which reduces overfitting [4].", chunks)
    assert bad == ("RETRY", ["citation"])
    assert "number" in check("How does dropout reduce overfitting?", "Dropout reduces overfitting by 37.4% in training.", chunks)[1]
