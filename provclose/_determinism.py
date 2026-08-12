"""Byte-reproducibility controls.

The protocol requires two clean-clone rebuilds to produce byte-identical
CSVs and figures. Three things break that by default, and all three are set
here rather than discovered when the figures are built:

* ``PYTHONHASHSEED`` changes set and dict iteration order between processes;
* matplotlib stamps a wall-clock ``CreationDate`` into every PDF it writes;
* matplotlib's SVG id salt is randomised per process.

``savefig_kwargs`` returns the metadata argument that suppresses the PDF
timestamp. Every ``savefig`` call in ``scripts/make_figures.py`` passes it.
"""

from __future__ import annotations

import os
from typing import Any

from ._seeds import SeedConfig, load

__all__ = ["apply", "check_environment", "savefig_kwargs", "EnvironmentNotDeterministic"]


class EnvironmentNotDeterministic(RuntimeError):
    """Raised when the process environment cannot produce reproducible output."""


def check_environment(cfg: SeedConfig | None = None) -> None:
    """Raise if the interpreter was not started with the required environment.

    ``PYTHONHASHSEED`` cannot be set from inside a running process, so this is
    a check rather than a fix. ``paper/build.sh``, the ``Makefile``, the
    ``Dockerfile``, and the CI workflow all export it.
    """
    cfg = cfg if cfg is not None else load()
    problems = []

    actual_hashseed = os.environ.get("PYTHONHASHSEED")
    if actual_hashseed != str(cfg.pythonhashseed):
        problems.append(
            f"PYTHONHASHSEED is {actual_hashseed!r}, expected "
            f"{str(cfg.pythonhashseed)!r}. It has to be set before the "
            f"interpreter starts; re-run through `make` or `paper/build.sh`."
        )

    actual_epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if actual_epoch != str(cfg.source_date_epoch):
        problems.append(
            f"SOURCE_DATE_EPOCH is {actual_epoch!r}, expected "
            f"{str(cfg.source_date_epoch)!r}."
        )

    if problems:
        raise EnvironmentNotDeterministic("\n".join(problems))


def apply(cfg: SeedConfig | None = None) -> None:
    """Set the matplotlib state that affects output bytes.

    Imports matplotlib lazily so that importing ``provclose`` in a context with
    no plotting installed stays cheap.
    """
    cfg = cfg if cfg is not None else load()
    import matplotlib

    matplotlib.rcParams["pdf.fonttype"] = cfg.pdf_fonttype
    matplotlib.rcParams["ps.fonttype"] = cfg.pdf_fonttype
    matplotlib.rcParams["svg.hashsalt"] = cfg.svg_hashsalt
    matplotlib.rcParams["pdf.compression"] = 6


def savefig_kwargs() -> dict[str, Any]:
    """Keyword arguments every ``savefig`` call passes.

    ``CreationDate: None`` suppresses the wall-clock timestamp that otherwise
    makes two identical figures differ byte for byte.

    ``Creator`` and ``Producer`` are emptied because the figure files are
    published alongside the manuscript, and the plotting library and its
    version number are not part of the paper. Nothing downstream reads them.
    """
    return {"metadata": {"CreationDate": None, "Creator": "", "Producer": ""}}
