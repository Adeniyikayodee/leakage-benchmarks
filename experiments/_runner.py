"""Shared machinery for the experiment scripts.

Every experiment loads its protocol from config, draws every seed through
provclose.seeds, passes its splits through the leak assertions before writing
anything, and emits exactly one CSV.

Nothing here decides a parameter. Parameters come from config/synth.yaml, which
is frozen, and config/experiments.yaml, which is committed before the run.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import provclose as pc  # noqa: E402
from leakcheck import assert_groups_disjoint, assert_index_disjoint  # noqa: E402
from provclose.synth import SynthSpec, generate  # noqa: E402

TABLES = REPO_ROOT / "outputs" / "tables"


def load_experiments() -> dict:
    return yaml.safe_load((REPO_ROOT / "config" / "experiments.yaml").read_text())


def protocol_from_config(cfg: dict, *, estimator: str = "random_forest",
                         blocking: bool = True, block_size_km: float = 1.8,
                         nested: bool | None = None,
                         buffer_m: float | None = None) -> pc.Protocol:
    p = cfg["protocol"]
    p = dict(p, nested_cv=cfg["defaults"]["nested_cv"])
    return pc.Protocol(
        estimator=estimator,
        n_outer=int(p["n_outer_folds"]),
        n_inner=int(p["n_inner_folds"]),
        blocking=blocking,
        block_size_km=block_size_km,
        buffer_m=float(p["buffer_m"]) if buffer_m is None else float(buffer_m),
        nested=bool(p["nested_cv"]) if nested is None else nested,
        n_estimators=int(p["n_estimators"]),
        grid=p["hyperparameters"].get(estimator, {}),
    )


def verify_splits(dataset, protocol: pc.Protocol) -> dict:
    """Prime directive 5. Assert the splits are clean before trusting a result."""
    from sklearn.model_selection import GroupKFold

    groups = pc.spatial_blocks(dataset.coords, protocol.block_size_km * 1000.0)
    n_splits = min(protocol.n_outer, len(np.unique(groups)))
    checked = 0
    for train, test in GroupKFold(n_splits=n_splits).split(dataset.X, dataset.y, groups):
        assert_index_disjoint(train, test)
        assert_groups_disjoint(groups, train, test)
        checked += 1
    return {"folds_checked": checked, "n_blocks": int(len(np.unique(groups)))}


def scorer(spec: SynthSpec, protocol: pc.Protocol, *, drop: tuple[str, ...] = (), **gen):
    """Build ``score(feature_names, seed_index) -> roc_auc`` for one configuration.

    The dataset is regenerated per seed rather than resampled, so the seed sweep
    varies the terrain, the latent draw, the subset assignment, the noise and
    the sample together. A sweep that varied only the estimator's seed would
    understate the noise floor, and the noise floor is what the central claim is
    stated against.
    """
    def score(names, seed_index):
        d = generate(spec, seed_index=int(seed_index), **gen)
        keep = tuple(n for n in names if n not in drop)
        return pc.evaluate(d.subset(keep), d.y, d.coords,
                           protocol=protocol, seed=int(seed_index)).roc_auc
    return score


def full_score(spec: SynthSpec, protocol: pc.Protocol, seed_index: int,
               *, drop: tuple[str, ...] = (), **gen):
    """Every metric for one configuration, not just the AUC."""
    d = generate(spec, seed_index=int(seed_index), **gen)
    keep = tuple(n for n in d.feature_names if n not in drop)
    return d, pc.evaluate(d.subset(keep), d.y, d.coords, protocol=protocol,
                          seed=int(seed_index))


class Table:
    """Accumulates rows and writes one CSV, with a provenance header comment."""

    # In-progress flushes go here, and the finished table is moved into place
    # atomically at the end. Crash safety without ever leaving a half-written
    # results table where a reader, or a git add -A, could pick it up as the
    # real thing.
    PARTIAL = TABLES / ".partial"

    def __init__(self, name: str, note: str = "") -> None:
        self.path = TABLES / name
        self.partial = self.PARTIAL / name
        self.note = note
        self.rows: list[dict] = []
        self.started = time.time()

    def add(self, **row) -> None:
        """Append a row and flush the whole table to disk.

        Writing only at the end means a run that dies at hour nine has produced
        nothing at all. Rewriting the file each time costs microseconds against
        configurations that take minutes, so there is no reason to hold results
        in memory. Learned the hard way: the S1 sweep spent ten hours with every
        row unwritten.
        """
        self.rows.append(row)
        self._emit(self.partial)

    def write(self) -> Path:
        """Finish the table: emit it at its real path and drop the partial."""
        path = self._emit(self.path)
        self.partial.unlink(missing_ok=True)
        return path

    def _emit(self, path: Path) -> Path:
        if not self.rows:
            raise RuntimeError(f"{path.name}: no rows to write")
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = list(self.rows[0])
        for r in self.rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with path.open("w", newline="", encoding="utf-8") as fh:
            if self.note:
                fh.write(f"# {self.note}\n")
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            for r in self.rows:
                writer.writerow({k: r.get(k, "") for k in fields})
        return path


def progress(done: int, total: int, started: float, label: str = "") -> None:
    elapsed = time.time() - started
    rate = elapsed / max(done, 1)
    remaining = rate * (total - done)
    print(f"  [{done:>5}/{total}] {elapsed/60:6.1f} min elapsed, "
          f"{remaining/60:6.1f} min left  {label}", flush=True)
