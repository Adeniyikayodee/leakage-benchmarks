# Removing Data Leakage Does Not Fix Benchmarks

Code, configuration, and manuscript for a single-author preprint, plus
`provclose`, the diagnostic package it describes.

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
tabular data with no geospatial stack installed; `paper/anc/toy_example.py` is
a self-contained demonstration of that kind.

The remaining directories reproduce the study in the manuscript: the synthetic
sweep S1 to S4, the real-data experiments R0 to R6, and the literature sample
L1. Each experiment writes one CSV to `outputs/tables/`, and every number in
the manuscript is a named cell of one of those files.

## Layout

```
config/      seeds.yaml, synth.yaml (frozen), numbers_manifest.yaml, experiments.yaml
provclose/   the shippable package
experiments/ one script per experiment, S1-S4 and R0-R5 and L1
outputs/     build products. Never hand-edited.
paper/       main.tex, refs.bib, generated macros, figures, build.sh
scripts/     style_lint.py, emit_numbers.py, make_figures.py, build_arxiv.sh
tests/       pytest suite, including the split assertions and the linter's own tests
```

## Running it

```bash
python3 -m pip install -r requirements.lock
python3 -m pip install -e .

make check          # pytest, then the style linter
make paper          # lint, emit numbers, compile if TeX is installed
make docker         # build the analysis container and run the tests inside it
```

Every target exports `PYTHONHASHSEED=0` and a fixed `SOURCE_DATE_EPOCH`.
Both have to be set before the interpreter starts, which is why they live in
the `Makefile`, `paper/build.sh`, the `Dockerfile`, and the CI workflow rather
than inside a Python module.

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

- No number is written into the manuscript by hand. Every one is a cell of a
  CSV, named in `config/numbers_manifest.yaml`, reaching the paper as a macro.
- Nothing under `outputs/` or `paper/figures/` is hand-edited. If a figure
  needs changing, the script changes.
- Every random operation draws its seed from `config/seeds.yaml`.
- The style linter runs before every build and never rewrites prose.
- This paper argues that audits miss leakage, so its own splits are asserted
  clean before any result is recorded.

## Provenance

The worked example in Section 6 draws on an earlier flood-susceptibility
analysis by the same author. No code from that project is used here. The
terrain pipeline is implemented from published algorithms against public,
unauthenticated inputs: Copernicus DEM, ESA WorldCover, JRC Global Surface
Water, HydroSHEDS.

## Citing this work

If you use `provclose` or the results here, cite the paper. `CITATION.cff`
carries the machine-readable record.

## Licence

Code is MIT. See `LICENSE`. The manuscript is CC BY 4.0.
