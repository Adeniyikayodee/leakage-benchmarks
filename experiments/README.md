# experiments/

One script per experiment. Each writes exactly one CSV to `outputs/tables/`
and nothing else, so that a table has one producer and a stale table is
obvious.

Registry, including which alternative explanation each experiment rules out:
`config/experiments.yaml`.

| Script | Phase | Output |
|---|---|---|
| `s1_redundancy.py` | 3 | `s1_redundancy.csv` |
| `s2_extent.py` | 3 | `s2_extent.csv` |
| `s3_blocking.py` | 3 | `s3_blocking.csv` |
| `s4_recovery.py` | 3 | `s4_recovery.csv` |
| `r0_baseline.py` | 5 | `r0_baseline.csv` |
| `r1_nested_extent.py` | 5 | `r1_extent_auc.csv` |
| `r2_transfer.py` | 5 | `r2_transfer.csv` |
| `r3_ablation.py` | 5 | `r3_ablation.csv` |
| `r4_indep_labels.py` | 5 | `r4_indep_labels.csv` |
| `r5_model_class.py` | 5 | `r5_model_class.csv` |
| `l1_literature_scatter.py` | 6 | `l1_literature.csv` |

Every script:

- draws every seed from `config/seeds.yaml` through `provclose.seeds`
- passes its splits through `tests/leakcheck.py` before writing anything
- writes the evaluation extent and the class prevalence as columns, not as
  prose in a caption
- records the number of seeds and the seed standard deviation alongside every
  mean

None of them exist yet. Phase 1 is the scaffold.
