"""The evaluation protocol, implemented at best current practice.

PLAN.md section 1.4 lists what the repaired model gets. All of it is here,
because the paper's claim is negative and a negative claim is only as strong as
the best version of the thing it defeats:

* spatially blocked GroupKFold, block size swept, block origin seeded;
* buffered sampling, so no training cell sits inside the declared buffer of an
  evaluation cell;
* nested cross-validation, so no hyperparameter is chosen on the fold it is
  scored on;
* class balance stated, and PR-AUC and Brier reported beside ROC-AUC.

Provenance-aware removal is the caller's business: it passes the feature
subset. Everything else is here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = ["Protocol", "Score", "spatial_blocks", "make_estimator", "evaluate",
           "MissingEstimator"]

DEFAULT_GRIDS = {
    "random_forest": {"min_samples_leaf": [1, 4, 16]},
    "xgboost": {"max_depth": [3, 6]},
    "logistic_regression": {"C": [0.1, 1.0, 10.0]},
    "mlp": {"alpha": [1e-4, 1e-2]},
}


class MissingEstimator(ImportError):
    """Raised when an estimator declared in the grid is not installed."""


@dataclass(frozen=True)
class Protocol:
    """One instantiation of the section 1.4 protocol."""

    estimator: str = "random_forest"
    n_outer: int = 5
    n_inner: int = 3
    blocking: bool = True
    block_size_km: float = 1.8
    buffer_m: float = 0.0
    nested: bool = True
    n_estimators: int = 200
    grid: dict = field(default_factory=dict)

    def parameter_grid(self) -> list[dict]:
        grid = self.grid or DEFAULT_GRIDS.get(self.estimator, {})
        if not grid or not self.nested:
            return [{}]
        keys = sorted(grid)
        out: list[dict] = [{}]
        for key in keys:
            out = [dict(base, **{key: v}) for base in out for v in grid[key]]
        return out


@dataclass(frozen=True)
class Score:
    """What one evaluation returns. Never an AUC on its own."""

    roc_auc: float
    pr_auc: float
    brier: float
    prevalence: float
    n_cells: int
    n_blocks: int
    block_size_km: float
    blocking: bool
    buffer_m: float
    estimator: str
    fold_auc: tuple[float, ...] = ()


# --------------------------------------------------------------------------

def spatial_blocks(
    coords: np.ndarray, block_size_m: float, origin: tuple[float, float] = (0.0, 0.0)
) -> np.ndarray:
    """Block identifier per cell, from a square grid with a seeded origin.

    Sweeping the origin across block seeds is what stops a single arbitrary
    grid alignment from standing in for the whole blocking design.
    """
    if block_size_m <= 0:
        raise ValueError(f"block size must be positive, got {block_size_m}")
    shifted = (np.asarray(coords, dtype=float) - np.asarray(origin, dtype=float))
    ij = np.floor(shifted / block_size_m).astype(np.int64)
    span = ij[:, 0].max() - ij[:, 0].min() + 1
    return (ij[:, 1] - ij[:, 1].min()) * span + (ij[:, 0] - ij[:, 0].min())


def make_estimator(name: str, seed: int, n_estimators: int = 200, **params):
    """Build an estimator. Every one of them is seeded; none takes its default."""
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=n_estimators, random_state=seed, n_jobs=-1, **params)

    if name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=seed, **params))

    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=400,
                          random_state=seed, **params))

    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:  # pragma: no cover, environment dependent
            raise MissingEstimator(
                "xgboost is declared in config/synth.yaml but is not installed. "
                "Install it from requirements.lock.") from exc

        return XGBClassifier(
            n_estimators=n_estimators, random_state=seed, tree_method="hist",
            eval_metric="logloss", verbosity=0, **params)

    raise ValueError(f"unknown estimator {name!r}")


def _buffered_train(
    coords: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, buffer_m: float
) -> np.ndarray:
    """Drop training cells that sit within the declared buffer of a test cell."""
    if buffer_m <= 0:
        return train_idx
    from scipy.spatial import cKDTree

    tree = cKDTree(coords[test_idx])
    too_close = tree.query_ball_point(coords[train_idx], r=buffer_m)
    keep = np.array([len(hits) == 0 for hits in too_close], dtype=bool)
    return train_idx[keep]


def _fit_predict(X, y, train_idx, test_idx, protocol, groups, seed):
    """Fit on the training fold, choosing hyperparameters inside it only."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    candidates = protocol.parameter_grid()
    best = candidates[0]

    if len(candidates) > 1:
        inner_groups = groups[train_idx]
        n_inner = min(protocol.n_inner, len(np.unique(inner_groups)))
        if n_inner >= 2:
            scores = []
            for params in candidates:
                fold_scores = []
                splitter = GroupKFold(n_splits=n_inner)
                for tr, te in splitter.split(X[train_idx], y[train_idx], inner_groups):
                    if len(np.unique(y[train_idx][tr])) < 2 or len(np.unique(y[train_idx][te])) < 2:
                        continue
                    model = make_estimator(protocol.estimator, seed,
                                           protocol.n_estimators, **params)
                    model.fit(X[train_idx][tr], y[train_idx][tr])
                    p = model.predict_proba(X[train_idx][te])[:, 1]
                    fold_scores.append(roc_auc_score(y[train_idx][te], p))
                scores.append(float(np.mean(fold_scores)) if fold_scores else -np.inf)
            best = candidates[int(np.argmax(scores))]

    model = make_estimator(protocol.estimator, seed, protocol.n_estimators, **best)
    model.fit(X[train_idx], y[train_idx])
    return model.predict_proba(X[test_idx])[:, 1]


def evaluate(
    X: np.ndarray,
    y: np.ndarray,
    coords: np.ndarray,
    *,
    protocol: Protocol,
    seed: int,
    block_origin: tuple[float, float] = (0.0, 0.0),
) -> Score:
    """Run the protocol once and return every metric, never just the AUC."""
    from sklearn.metrics import (average_precision_score, brier_score_loss,
                                 roc_auc_score)
    from sklearn.model_selection import GroupKFold, KFold

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    coords = np.asarray(coords, dtype=float)
    if X.ndim != 2 or len(X) != len(y) or len(coords) != len(y):
        raise ValueError("X, y and coords must agree on the number of rows")
    if len(np.unique(y)) < 2:
        raise ValueError("evaluation needs both classes present")
    if protocol.buffer_m > 0 and not protocol.blocking:
        # A buffer is part of the blocked design. Under a random split the test
        # cells are scattered through the domain, so buffering removes very
        # nearly the whole training set and the run dies with a confusing error
        # several folds later. The unblocked arm is the naive design the paper
        # argues against, and the naive design has no buffer. Say so here rather
        # than silently dropping the buffer, which would hide a caller's mistake.
        raise ValueError(
            "a buffer distance is only meaningful with spatial blocking. Set "
            "buffer_m=0 for the unblocked arm, and record that in the output.")

    if protocol.blocking:
        groups = spatial_blocks(coords, protocol.block_size_km * 1000.0, block_origin)
        n_splits = min(protocol.n_outer, len(np.unique(groups)))
        splitter = GroupKFold(n_splits=n_splits)
        folds = list(splitter.split(X, y, groups))
    else:
        # The unblocked arm S3 needs. Cells are shuffled with a seeded splitter,
        # which is the design the paper is arguing is not enough.
        groups = np.arange(len(y))
        splitter = KFold(n_splits=protocol.n_outer, shuffle=True, random_state=seed)
        folds = list(splitter.split(X, y))

    oof = np.full(len(y), np.nan)
    fold_auc: list[float] = []
    for train_idx, test_idx in folds:
        train_idx = _buffered_train(coords, train_idx, test_idx, protocol.buffer_m)
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
            continue
        p = _fit_predict(X, y, train_idx, test_idx, protocol, groups, seed)
        oof[test_idx] = p
        fold_auc.append(float(roc_auc_score(y[test_idx], p)))

    scored = np.isfinite(oof)
    if scored.sum() == 0 or len(np.unique(y[scored])) < 2:
        raise ValueError(
            f"no fold produced a scorable prediction over {len(folds)} folds. "
            f"With buffer_m={protocol.buffer_m:g} on {len(y):,} cells this is "
            f"usually the buffer emptying the training side; check that the "
            f"buffer is smaller than the block size ({protocol.block_size_km} km).")

    return Score(
        roc_auc=float(roc_auc_score(y[scored], oof[scored])),
        pr_auc=float(average_precision_score(y[scored], oof[scored])),
        brier=float(brier_score_loss(y[scored], oof[scored])),
        prevalence=float(y[scored].mean()),
        n_cells=int(scored.sum()),
        n_blocks=int(len(np.unique(groups))),
        block_size_km=protocol.block_size_km,
        blocking=protocol.blocking,
        buffer_m=protocol.buffer_m,
        estimator=protocol.estimator,
        fold_auc=tuple(fold_auc),
    )
