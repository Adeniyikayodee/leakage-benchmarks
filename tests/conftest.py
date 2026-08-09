"""Shared test setup.

Puts the repository root and scripts/ on the path so the suite runs from a
clean clone with no install step. CI installs the package as well, so both
paths are exercised.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

for p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def seeds():
    from provclose import seeds as _seeds

    return _seeds.load()
