#!/usr/bin/env python3
"""A tabular toy example of the redundancy diagnostic. No geospatial data.

The diagnostic is not specific to flood modelling, so this
demonstrates it on a synthetic table of three columns and four thousand rows.
Two of the columns observe the same latent variable. One is identified as a
leak and removed, and the metric does not move, because the second pathway is
still in the design matrix.

Expected output, on the seed set below:

    delta_1 = +0.0019   removing the identified leak
    delta_C = +0.4099   removing its closure
    R       = 0.995

    pip install provclose
    python3 toy_example.py
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import provclose as pc


def make_table(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    y = (latent > 0.4).astype(int)
    return {
        "honest": 0.4 * latent + 0.9 * rng.normal(size=n),
        "leak_a": latent + 0.05 * rng.normal(size=n),
        "leak_b": latent + 0.05 * rng.normal(size=n),
    }, y, rng.integers(0, 20, size=n)


def declared_graph():
    """Both leaks descend from the latent variable the label descends from."""
    dag = pc.ProvenanceDAG()
    dag.add_node("latent", pc.NodeKind.DERIVED)
    dag.add_node("noise", pc.NodeKind.SOURCE)
    dag.add_node("y", pc.NodeKind.LABEL)
    for f in ("honest", "leak_a", "leak_b"):
        dag.add_node(f, pc.NodeKind.FEATURE)
    dag.add_edge("latent", "y")
    dag.add_edge("noise", "honest")
    dag.add_edge("latent", "leak_a")
    dag.add_edge("latent", "leak_b")
    dag.validate()
    return dag


def score(columns, table, y, groups, seed):
    X = np.column_stack([table[c] for c in columns])
    out = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=5).split(X, y, groups):
        model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        model.fit(X[train], y[train])
        out[test] = model.predict_proba(X[test])[:, 1]
    return roc_auc_score(y, out)


def main():
    table, y, groups = make_table()
    dag = declared_graph()
    names = ("honest", "leak_a", "leak_b")

    closure = dag.closure(["leak_a"])
    print(f"identified leak: leak_a")
    print(f"its closure:     {sorted(closure)}")

    result = pc.assess(lambda cols, s: score(cols, table, y, groups, int(s)),
                       names, dag, ["leak_a"], seed_indices=range(3))
    print(f"\ndelta_1 = {result.delta_one:+.4f}   removing the identified leak")
    print(f"delta_C = {result.delta_closure:+.4f}   removing its closure")
    print(f"R       = {result.ratio:.3f}"
          if result.ratio is not None else f"R       = NA ({result.reason})")
    print(f"seed sd = {result.sd_seed:.4f}")
    if result.ratio is not None and result.ratio > 0.8:
        print("\nRemoving the identified leak recovered almost none of what removing")
        print("the closure recovers. A stable metric under that repair is not an")
        print("all-clear; it is the signature of a second pathway still carrying")
        print("the signal.")


if __name__ == "__main__":
    main()
