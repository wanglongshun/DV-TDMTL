# DV-TDMTL

[Run the demo](#end-to-end-demo) · [Training](TRAINING.md) · [Screening](SCREENING.md) · [Reproducibility](REPRODUCIBILITY.md) · [Citation](CITATION.cff)

**Dual-view low-rank multitask learning for drug response prediction in unseen cancer cell lines**

DV-TDMTL predicts responses to **known drugs** in previously unseen cancer cell lines. Two low-rank expression predictors are combined using out-of-fold estimates. Target expression and optional measured CRISPR gene dependency refine the prediction. The outcome is the natural logarithm of CurveCurator-fitted IC50 in micromolar units.

GDSC2 and CTRPv2 were fitted separately in seven cell-line holdout folds. Drug-centered screening ranks compounds by relative sensitivity within each cell line. It does not estimate clinical benefit or establish absolute potency.

## Quick start

From the repository root, use a fresh Python 3.13 environment. The following checks run on CPU with no external datasets, model downloads or network access after package installation.

```sh
python -m pip install -r portable/requirements-scoring.txt
python verify_examples.py
```

This checks the synthetic scoring fixture, the [screening metrics](SCREENING.md) and a [paired statistical replay](statistics/README.md) using group summaries. Expect the scoring check, four screening tests and a final PASS for 45 estimates and intervals plus one additional contrast.

For a separate end-to-end synthetic training and prediction check, run the following commands.

```sh
python -m pip install -r portable/requirements-training.txt
python portable/check_training.py
```

Both synthetic datasets should reproduce 44 predictions after reloading the trained model. This also tests missing dependency inputs, exclusion of query responses and separation of cell lines.

## End-to-end demo

Run a small CPU example from simulated source files through fold preparation, model fitting, model reload and drug ranking. No study data or pretrained weights are required.

```sh
python -m pip install -r portable/requirements-training.txt
python portable/demo.py --output runs/demo
```

The example predicts 25 known drugs in each of 12 held-out synthetic cell lines and checks all 300 predictions after reloading. Inspect `scores.json`, `screening.csv` and `ranks.csv` in the output directory. Use a new directory for each run. For the alternative expression scale, add `--dataset CTRPv2`. The dataset argument selects the input transformation for simulated data.

## Study workflow

| Task | Entry point | Inputs |
|---|---|---|
| Prepare data and fit a fold | [Training guide](TRAINING.md) | Source data, target mapping and cell partitions |
| Predict from an exported model | [predict.py](portable/predict.py) | Model assets, cell and drug keys, expression and optional dependency |
| Evaluate prediction errors | [score_predictions.py](portable/score_predictions.py) | Matched panel, labels, predictions and training drug means |
| Rank drugs and calculate precision and recall | [Screening guide](SCREENING.md) | Matched predictions and observations for each dataset |
| Replay paired intervals | [replay.py](statistics/replay.py) | Included anonymous group summaries |
| Regenerate main figures 2–5 and supplementary figures S2–S3 | [Plotting scripts](figures/Source) | Included summary tables |

## Data and model access

The study used [DrEval](https://doi.org/10.5281/zenodo.12633909) for harmonized GDSC2 and CTRPv2, [DepMap Public 24Q4](https://doi.org/10.25452/figshare.plus.27993248.v1) and MSigDB v6.1 canonical pathways. See [input specifications and verification limits](TRAINING.md) before using these sources. GDSC2 expects RMA log2 expression and CTRPv2 expects linear TPM. Exact correspondence between the local inputs and upstream DrEval versions remains under review.

This repository excludes source data, study cell partitions, curated target mappings, individual study records, baseline training pipelines and the fourteen fitted models with preprocessing assets. These are separate research materials. The included [registry](portable/registry.json) contains checksums, not weights. Use `--assets` with the directory exported by a new training run. Full reproduction of the original panels requires the separate inputs.

## Figures

```sh
python -m pip install -r requirements.txt
python figures/Source/plot_main.py
python figures/Source/plot_FigS2.py
python figures/Source/plot_FigS3.py
```

Plots are written to `figures/Figures/`. Reference plots used Arial on Windows. Figures 1 and S1 are outside these scripts.

## Citation and distribution

To reference this software, use [CITATION.cff](CITATION.cff) and record the Git commit used. This repository provides the code and supporting materials for inspection and reproducibility. All rights are reserved. See [NOTICE.md](NOTICE.md).
