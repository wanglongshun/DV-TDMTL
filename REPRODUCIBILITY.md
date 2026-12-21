# Data and reproducibility

## Which results can I check?

All commands below run from the repository root. Install only the dependencies needed for the task, as described in the [README](README.md).

| Question | Command or implementation | Scope |
|---|---|---|
| Can I run preprocessing, fitting, prediction and ranking? | `python portable/demo.py --output runs/demo` | One synthetic split with 60 training, 12 validation and 12 held-out cells. No study downloads. |
| Does the implementation handle both expression scales? | `python portable/check_training.py` | Synthetic CPU fits on both scales, partial dependency coverage, exclusion of test labels and rejection of overlapping cells. |
| Can I verify the central comparisons in Table 2, Fig. 2, S7 and S14? | `python verify_examples.py` | Synthetic scoring tests plus replay of 45 archived estimates and intervals and an additional expression-view contrast. See the [statistical replay](statistics/README.md) for exact coverage. |
| Can I check the screening calculations in Section 3.5 and S10? | [Ranking and screening](SCREENING.md) | Toy data and code for precision, fixed-top-five recall and ranks. Original cell-level predictions and case annotations are separate. |
| Can I redraw the figures? | [Figure commands](README.md#figures) | Export figures 2–5 and S2–S3 from summary tables. Figures 1 and S1 were produced separately. |

The replay conditions on fitted predictions and the original additive projection. It does not reconstruct the individual predictions or account for retraining variability. The synthetic demo illustrates software behavior. Its scores are unrelated to study performance.

## Inputs for study-scale runs

Use one dataset at a time. See [Training](TRAINING.md) for file schemas and CLI arguments.

| Input | Source and processing |
|---|---|
| Drug response | [DrEval](https://doi.org/10.5281/zenodo.12633909) harmonized GDSC2 and CTRPv2 tables. Use `LN_IC50_curvecurator` in ln micromolar units. |
| Expression | Use the supplied GDSC2 RMA log2 values directly. Supply CTRPv2 CCLE expression as linear TPM. The program applies log2(TPM + 1) internally. |
| Gene dependency | [DepMap Public 24Q4](https://doi.org/10.25452/figshare.plus.27993248.v1), Model and CRISPRGeneEffect tables. |
| Pathways | [MSigDB](https://www.gsea-msigdb.org/gsea/msigdb/) v6.1, C2 canonical pathway collection. Use the gene union after filtering each set to 5–2,000 matching genes. |
| Target annotations | [GDSC](https://www.cancerrxgene.org/downloads/bulk_download) fitted dose-response releases of 27 October 2023. The study used a separately curated mapping based on the putative targets from GDSC1 and GDSC2. |

The upstream links identify providers. Exact agreement of the DrEval download version with local snapshots remains unverified. A fresh download does not supply the original curation decisions or cell partitions. Follow each provider’s terms.

## Reading the results

| Panel | GDSC2 | CTRPv2 |
|---|---:|---:|
| Full evaluation pairs | 88,401 | 214,859 |
| Matched core pairs | 88,073 | 195,656 |
| Core cells with at least 20 candidates | 935 | 745 |
| Cells on the separate TransCDR screening panel | 899 | 487 |

Each dataset used seven outer folds with cell-line holdout and separate model fitting. The full panels were used for the main ablations. Comparisons on the core panels include only held-out pairs shared by all core models. The four-model TransCDR screening results in Table S25 use a different intersection.

Internal model labels in the archived tables are M0 (fitting-set drug mean), M1 (tuned random forest), M2 (TraceNormMTL), M3 (primary predictor), M4 (expression fusion), M5 (direct dependency correction) and M6 (full DV-TDMTL).

## Separate study materials

The study’s cell partitions, target mapping, preprocessing assets, 14 fitted models, individual evaluation records and comparator training workflows are outside this repository. `portable/registry.json` identifies the archived assets by checksum. A new run produces its own registry. Supply its directory to `predict.py --assets`. See [verification scope](TRAINING.md#verification-scope) before comparing a new run with the manuscript.
