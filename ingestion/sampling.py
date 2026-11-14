from __future__ import annotations

"""
Corpus sampling rules shared by the bulk loader and the nightly arXiv job.

Two rules, chosen by year:
- Citation years (2016-2024 by default): keep the N most-cited papers per year,
  using a per-year threshold computed from citations.csv (ingestion/fetch_citations.py).
- Hash years (2025+): citations are too young to rank by, so keep a paper iff
  md5(arxiv_id) mod HASH_MOD < threshold. Deterministic and uniform across months,
  and the nightly job applies the identical test so new papers join on equal terms.
"""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

HASH_MOD = 10_000


def hash_bucket(arxiv_id: str) -> int:
    """Stable bucket in [0, HASH_MOD) for an arXiv ID."""
    return int(hashlib.md5(arxiv_id.encode()).hexdigest(), 16) % HASH_MOD


def hash_keep(arxiv_id: str, threshold: int) -> bool:
    return hash_bucket(arxiv_id) < threshold


def hash_threshold(per_year: int, papers_in_year: int) -> int:
    """Bucket cutoff that keeps roughly `per_year` of `papers_in_year` papers."""
    if papers_in_year <= 0:
        return HASH_MOD
    return min(HASH_MOD, (per_year * HASH_MOD + papers_in_year - 1) // papers_in_year)


def load_citation_cutoffs(rank_file: Path, per_year: int) -> tuple[dict[str, int], dict[int, tuple[int, int]]]:
    """Read citations.csv -> (counts by arxiv_id, {year: (cutoff, tie_threshold)}).

    cutoff = count of the N-th most-cited paper that year. Papers above it are kept;
    papers exactly at it are kept by hash with `tie_threshold` sized so the quota is
    exact (see `citation_keep`).
    """
    counts: dict[str, int] = {}
    by_year: dict[int, list[int]] = defaultdict(list)
    with open(rank_file, newline="") as f:
        for row in csv.DictReader(f):
            n = int(row["citation_count"] or 0)
            counts[row["arxiv_id"]] = n
            by_year[int(row["year"])].append(n)
    cutoffs: dict[int, tuple[int, int]] = {}
    for year, vals in by_year.items():
        if len(vals) <= per_year:
            cutoffs[year] = (0, HASH_MOD)  # fewer papers than quota: keep all
            continue
        vals.sort(reverse=True)
        cutoff = vals[per_year - 1]
        above = sum(1 for v in vals if v > cutoff)
        ties = sum(1 for v in vals if v == cutoff)
        cutoffs[year] = (cutoff, hash_threshold(per_year - above, ties))
    return counts, cutoffs


def citation_keep(arxiv_id: str, count: int, cutoff: int, tie_threshold: int) -> bool:
    """Above the cutoff: keep. At the cutoff: keep by hash to break ties."""
    if count > cutoff:
        return True
    if count == cutoff:
        return hash_keep(arxiv_id, tie_threshold)
    return False
