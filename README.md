# DV-TDMTL

Research code for **Dual-view low-rank multitask learning for drug response prediction in unseen cancer cell lines**.

The study estimates responses to known drugs in unseen cell lines. GDSC2 and CTRPv2 were fitted separately. The evaluation uses seven outer folds split by cell line.

## Run the checks

From the repository root, in a fresh Python 3.13 environment, run the following commands.

```sh
python -m pip install -r portable/requirements-scoring.txt
python verify_examples.py
```

This runs a synthetic scoring example and a paired bootstrap replay. A successful run prints `Scoring example passed` and a final `PASS` line. Neither step needs model weights, GPU access or raw response data.

## What the code covers

| Location | Purpose | Inputs |
| --- | --- | --- |
| [Scoring](portable/score_predictions.py) | Pooled RMSE, normalized R², MacroDrugPCC and interaction diagnostics | Synthetic example included |
| [Statistical replay](statistics/README.md) | 45 common-panel estimates and intervals plus the CTRPv2 V2 versus V4 contrast | Group-level sums and reference estimates included |
| [Figures](figures/Source) | Main figures 2–5 and supplementary figures S2–S3 | Summary tables included |
| [Inference](portable/predict.py) | CPU prediction from a fitted evaluation fold | Requires separate model assets |

## Regenerate plots

```sh
python -m pip install -r requirements.txt
python figures/Source/plot_main.py
python figures/Source/plot_FigS2.py
python figures/Source/plot_FigS3.py
```

Output goes to `figures/Figures/`. The reference plots used Arial on Windows. Figure 1 and Figure S1 are outside these scripts.

## Inference and data access

The inference interface requires PyTorch. Install `portable/requirements-inference.txt` in a compatible environment and run `python portable/predict.py --help`. For each dataset and fold, the program checks the files in `portable/weights/` against `portable/registry.json`. The registry contains checksums only. GDSC2 expects RMA log2 expression and CTRPv2 expects linear TPM.

This repository omits model weights, fitted preprocessing assets, source datasets, individual evaluation records and the full training and baseline-generation workflow. It supports selected checks from archived summaries. Rebuilding the group summaries and reproducing all fitted predictions require additional data and software.

The study uses GDSC2 and CTRPv2 harmonized through [DrEval](https://doi.org/10.5281/zenodo.12633909) and [DepMap Public 24Q4](https://doi.org/10.25452/figshare.plus.27993248.v1). Source-specific terms apply. The precise match between upstream releases and local snapshots remains under review.

## Attribution

Please cite the accompanying manuscript when reporting results based on this work. See [NOTICE.md](NOTICE.md) for the current distribution status.
