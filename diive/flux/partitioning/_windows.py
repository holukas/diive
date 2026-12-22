"""
PARTITIONING WINDOWS: FIT WINDOW COUNTS
=======================================

Counts the fit windows of the NEE partitioning ports per year: how many
windows the method has, and how many it skipped, rejected and accepted. The
counts are only collected. They do not change a result.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import numpy as np

OUTCOMES = ('skipped', 'rejected', 'accepted')
"""Outcome of a fit window. ``skipped``: not fitted, for example too few
records. ``rejected``: the fit gave no result, or the method rejected its
parameters. ``accepted``: the method used the fit."""


def new_counts() -> dict:
    """``{'windows': 0, 'skipped': 0, 'rejected': 0, 'accepted': 0}``."""
    return dict.fromkeys(('windows',) + OUTCOMES, 0)


def add(counts: dict | None, outcome: str) -> None:
    """Count one window with ``outcome`` in ``counts``. Nothing when ``counts`` is None."""
    if counts is not None:
        counts['windows'] += 1
        counts[outcome] += 1


def counts_by_year(years, outcomes) -> dict:
    """Window counts per year, from the year and the outcome of each window.

    Args:
        years: Year of each window (the year of its central record).
        outcomes: Outcome of each window, one of :data:`OUTCOMES`.

    Returns:
        ``{year: counts}`` sorted by year.
    """
    out = {}
    for year, outcome in zip(np.asarray(years).tolist(), outcomes, strict=True):
        add(out.setdefault(int(year), new_counts()), outcome)
    return dict(sorted(out.items()))
