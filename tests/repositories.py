"""The two labelled repositories the tests read, as fetched from Bitbucket or GitHub.

    python -m prdetect.cli.fetch --repo dar_olcum_reposu
    python -m prdetect.cli.fetch --repo genis_olcum_reposu

A test that needs one skips, naming that command, when it has not been fetched.
A test of the labels also skips when it was fetched without its answer key.
"""
from __future__ import annotations

import pytest

from prdetect import paths
from prdetect.cases import Case, load_cases

NARROW = "dar_olcum_reposu"
WIDE = "genis_olcum_reposu"
REPOSITORIES = (NARROW, WIDE)

_loaded: dict[str, list[Case]] = {}


def cases(repo: str) -> list[Case]:
    path = paths.cases_file(repo)
    if not path.exists():
        pytest.skip(f"{path.name} is not fetched: python -m prdetect.cli.fetch --repo {repo}")
    if repo not in _loaded:
        _loaded[repo] = load_cases(path)
    return _loaded[repo]


def labelled_cases(repo: str) -> list[Case]:
    """`cases`, for a test that reads the labels: it skips when none were fetched."""
    loaded = cases(repo)
    if not any(item.labelled for item in loaded):
        pytest.skip(f"{repo} was fetched without labels: {paths.answer_key_file(repo)} is missing")
    return loaded


def case(repo: str, case_id: str | None = None) -> Case:
    """The first pull request, or the one named."""
    loaded = cases(repo)
    if case_id is None:
        return loaded[0]
    return next(item for item in loaded if item.case_id == case_id)
