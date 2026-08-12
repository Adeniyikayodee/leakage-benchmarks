# Removing Data Leakage Does Not Fix Benchmarks

Analysis code and configuration for the study described in the accompanying
paper, together with `provclose`, the diagnostic package it introduces.

The claim: when shortcut pathways are redundant, removing an identified leak
leaves the evaluation metric unchanged and the benchmark just as
uninformative. Metric invariance under leak repair is therefore a warning
rather than an all-clear.

This is not about test-set contamination in language models. It is about the
audit procedure applied to a benchmark whose shortcuts have more than one
route to the label.

## What is here

`provclose` implements the provenance closure and the redundancy ratio. It
depends only on NumPy and scikit-learn, so the diagnostic can be applied to
tabular data with no geospatial stack installed; `examples/toy_example.py` is
a self-contained demonstration of that kind.

The remaining directories reproduce the study: the synthetic sweep S1 to S4,
the real-data experiments R0 to R6 over twelve river basins, and the literature
sample L1. Each experiment writes one CSV to `outputs/tables/`, and the figures
are rebuilt from those tables by `scripts/make_figures.py`.

## Layout

```
config/      seeds.yaml, synth.yaml (frozen), basins.yaml, experiments.yaml
provclose/   the installable package
pipeline/    terrain, basin selection, projection, hydrology
experiments/ one script per experiment: S1-S4, R0-R6, L1
examples/    toy_example.py, the diagnostic on a plain table
outputs/     results tables and figures. Never hand-edited.
scripts/     make_figures.py, resolve_basins.py, stratify_candidates.py
tests/       pytest suite, including the split assertions
```

## Running it

```bash
python3 -m pip install -r requirements.lock
python3 -m pip install -e .

make check          # run the test suite
make figures        # rebuild the figures into outputs/figures/
make docker         # build the analysis container and run the tests inside it
```

Every target exports `PYTHONHASHSEED=0` and a fixed `SOURCE_DATE_EPOCH`.
Both have to be set before the interpreter starts, which is why they live in
the `Makefile`, the `Dockerfile`, and the CI workflow rather than inside a
Python module.

## The frozen generator specification

`config/synth.yaml` is the root commit of this repository. It was committed
alone, before any code existed that could read it, and it declares the full
synthetic parameter grid in advance: the redundancy count `k`, the observation
noise `sigma`, the subset-overlap parameter `phi`, the extent ladder, the
evaluation protocol, and the GATE 1 clauses.

That commit is the answer to the objection that the generator was tuned until
it produced the result. The defence only works because nothing else was in the
repository at the time, and it is void the moment the file is amended without
a stated reason.

## Rules this repository is built under

- Nothing under `outputs/` is hand-edited. If a figure or a table needs
  changing, the script that writes it changes.
- Every random operation draws its seed from `config/seeds.yaml`.
- The style linter runs before every build and never rewrites prose.
- The study argues that audits miss leakage, so its own splits are asserted
  clean before any result is recorded.

## Provenance

The worked example in Section 6 draws on an earlier flood-susceptibility
analysis by the same author. No code from that project is used here. The
terrain pipeline is implemented from published algorithms against public,
unauthenticated inputs: Copernicus DEM, ESA WorldCover, JRC Global Surface
Water, HydroSHEDS.

## Citing this work

If you use `provclose` or the results here, please cite the paper.
`CITATION.cff` carries the machine-readable record.

## Licence

MIT. See `LICENSE`.
