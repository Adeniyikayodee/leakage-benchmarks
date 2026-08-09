"""Seed derivation. The only sanctioned source of randomness in the package.

PLAN.md prime directive 3: every random operation takes its seed from
``config/seeds.yaml``. No bare ``np.random``, no unseeded split, no
default-seeded estimator.

Seeds are derived rather than stored. A single master is combined with a
namespace string and an integer index through SHA-256. Two properties follow,
both of them wanted:

* adding a namespace never perturbs the stream of an existing one, so the
  seed tree can grow between phases without invalidating earlier results;
* changing the master moves every stream together, so "re-run under a new
  master" is a single unambiguous operation.

An unknown namespace raises. Silently minting a fresh stream for a typo is
exactly how an unseeded operation gets into a paper that argues for rigour.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import yaml

__all__ = [
    "SeedConfig",
    "UnknownNamespace",
    "load",
    "default_path",
]

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SEED_BITS = 32
_SEED_MASK = (1 << _SEED_BITS) - 1


class UnknownNamespace(KeyError):
    """Raised when a seed is requested for a namespace not declared in config."""


def default_path() -> Path:
    """Location of the seed configuration relative to the repository root."""
    return _REPO_ROOT / "config" / "seeds.yaml"


@dataclass(frozen=True)
class SeedConfig:
    """A parsed ``config/seeds.yaml``.

    Immutable on purpose. A mutable seed table is a seed table that something
    will mutate halfway through a sweep.
    """

    master: int
    namespaces: frozenset[str]
    n_seeds: int
    n_block_seeds: int
    pythonhashseed: int
    source_date_epoch: int
    pdf_fonttype: int
    svg_hashsalt: str
    path: Path

    # -- derivation -------------------------------------------------------

    def derive(self, namespace: str, index: int = 0) -> int:
        """Return the 32-bit seed for ``namespace`` at ``index``.

        Deterministic across machines, Python versions, and ``PYTHONHASHSEED``,
        because it uses SHA-256 rather than the built-in hash.
        """
        if namespace not in self.namespaces:
            raise UnknownNamespace(
                f"{namespace!r} is not declared in {self.path}. "
                f"Declare it under `namespaces:` before using it."
            )
        if not isinstance(index, (int, np.integer)) or isinstance(index, bool):
            raise TypeError(f"index must be an integer, got {type(index).__name__}")
        if index < 0:
            raise ValueError(f"index must be non-negative, got {index}")
        payload = f"{self.master}:{namespace}:{int(index)}".encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        return int.from_bytes(digest[:4], "big") & _SEED_MASK

    def rng(self, namespace: str, index: int = 0) -> np.random.Generator:
        """A fresh ``numpy`` generator for ``namespace`` at ``index``."""
        return np.random.default_rng(self.derive(namespace, index))

    # -- sweep helpers ----------------------------------------------------

    def seed_indices(self) -> range:
        """Indices of the model and data seed sweep."""
        return range(self.n_seeds)

    def block_seed_indices(self) -> range:
        """Indices of the spatial-block-origin seed sweep."""
        return range(self.n_block_seeds)

    def sweep(self, namespace: str) -> Iterator[tuple[int, int]]:
        """Yield ``(index, seed)`` across the full model seed sweep."""
        for i in self.seed_indices():
            yield i, self.derive(namespace, i)


def load(path: str | Path | None = None) -> SeedConfig:
    """Read and validate the seed configuration."""
    p = Path(path) if path is not None else default_path()
    if not p.is_file():
        raise FileNotFoundError(f"seed configuration not found: {p}")

    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{p} does not parse to a mapping")

    missing = {"schema_version", "master", "sweeps", "namespaces", "environment"} - set(raw)
    if missing:
        raise ValueError(f"{p} is missing required keys: {sorted(missing)}")
    if raw["schema_version"] != 1:
        raise ValueError(f"{p}: unsupported schema_version {raw['schema_version']!r}")

    namespaces = raw["namespaces"]
    if not namespaces or not all(isinstance(n, str) for n in namespaces):
        raise ValueError(f"{p}: `namespaces` must be a non-empty list of strings")
    if len(set(namespaces)) != len(namespaces):
        dupes = sorted({n for n in namespaces if namespaces.count(n) > 1})
        raise ValueError(f"{p}: duplicate namespaces {dupes}")

    env = raw["environment"]
    mpl = env.get("matplotlib", {})

    return SeedConfig(
        master=int(raw["master"]),
        namespaces=frozenset(namespaces),
        n_seeds=int(raw["sweeps"]["n_seeds"]),
        n_block_seeds=int(raw["sweeps"]["n_block_seeds"]),
        pythonhashseed=int(env["pythonhashseed"]),
        source_date_epoch=int(env["source_date_epoch"]),
        pdf_fonttype=int(mpl.get("pdf_fonttype", 42)),
        svg_hashsalt=str(mpl.get("svg_hashsalt", "leakage-benchmarks")),
        path=p,
    )
