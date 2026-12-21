# Training DV-TDMTL

These scripts fit the final model for one leave-cell-line-out fold at a time. The same code supports GDSC2 and CTRPv2. Keep the two studies separate.

For a standalone example that generates artificial source files and keeps the trained model, start with the [end-to-end demo](README.md#end-to-end-demo). Study input requirements and reproduction limits are summarized in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Offline check

Run from the repository root with Python 3.13. The example generates all inputs in a temporary directory and uses the CPU.

```sh
python -m pip install -r portable/requirements-training.txt
python portable/check_training.py
```

Both synthetic panels should report 44 predictions verified after reloading. The test also checks both expression scales, missing dependencies, duplicate fitting observations, ignored query responses and rejection of overlapping cells. The smaller scoring and bootstrap tests remain available through `python verify_examples.py`.

## Prepare study inputs

Obtain data under the applicable source terms. Keep inputs and outputs private. Use a new output path for each preparation and fit.

| Input | Contents |
| --- | --- |
| `--source` | The dataset folder from the [DrEval harmonization](https://doi.org/10.5281/zenodo.12633909) containing `GDSC2.csv` or `CTRPv2.csv`, `gene_expression.csv` and `cell_line_names.csv`. Use the CurveCurator column `LN_IC50_curvecurator`. |
| `--depmap` | [DepMap Public 24Q4 v1](https://doi.org/10.25452/figshare.plus.27993248.v1) with `CRISPRGeneEffect.csv` and `Model.csv`. The first Gene Effect column identifies the model. |
| `--gmt` | [MSigDB](https://www.gsea-msigdb.org/gsea/msigdb/) v6.1 canonical pathways, `c2.cp.v6.1.symbols.gmt`. |
| `--mapping` | Curated CSV with `dataset,drug_id,depmap_gene_effect_column`. Each row assigns one target column to a drug. Preserve exact DepMap column names and string drug identifiers. |
| `--folds` | JSON array of records with `dataset`, integer `fold` (0–6) and three lists of cell names named `train`, `validation` and `query`. The lists define the eligible cell panel. |

The exact curated target table and study cell assignments are separate research inputs. A fresh download alone cannot reconstruct those decisions. The match between the upstream DrEval deposit and the study snapshot remains under review. Using different assignments or mappings defines a new evaluation.

```sh
python portable/prepare.py --dataset GDSC2 --source data/GDSC2 --depmap data/depmap --gmt data/c2.cp.v6.1.symbols.gmt --mapping data/drug_target_mapping.csv --folds data/lco_fold_cells.json --output data/prepared/GDSC2
```

Preparation filters to finite measured rows, removes exact duplicates, rejects conflicting responses and emits label-free query files. It maps DepMap models by RRID, then normalized cell name, keeping the first match in file order. The auxiliary view is the sorted union of genes in pathways with 5–2,000 matching genes. The model uses expression values for these genes. No enrichment scores are needed.

Alternatively, supply the following files directly to `--data` for each dataset.

- `cv_split_0_train.csv` and `cv_split_0_validation.csv` contain `cell_line_name,pubchem_id,response`. The response is ln(IC50 in micromolar).
- `cv_split_0_test.csv` needs only `cell_line_name,pubchem_id`. Use unique pairs and drugs represented in the combined fit. Change the fold number in each filename for other folds.
- `union_genes.json` is an ordered array of expression gene names. `targets.json` maps drug strings to arrays of dependency column names.
- `dependencies.csv` contains one row per `cell_line_name` and target gene columns. Leave unavailable values blank. Missing cell rows are allowed.
- `gene_expression.csv` contains `cell_line_name`, optional `cellosaurus_id` and numeric gene columns in the original order. Supply it separately with `--expression` when using the preparation command above. Duplicate cells are averaged before transformation. GDSC2 uses RMA log2 values as provided. CTRPv2 uses linear TPM and applies log2(TPM + 1) once.

## Fit and predict

```sh
python portable/train.py --dataset GDSC2 --fold 0 --data data/prepared/GDSC2 --expression data/GDSC2/gene_expression.csv --output runs/GDSC2/fold_0
python portable/predict.py --dataset GDSC2 --fold 0 --assets runs/GDSC2/fold_0 --keys data/prepared/GDSC2/cv_split_0_test.csv --expression data/GDSC2/gene_expression.csv --dependencies data/prepared/GDSC2/dependencies.csv --output runs/GDSC2/replay_0.csv
```

Repeat for folds 0 through 6 using distinct output folders. For CTRPv2, substitute `CTRPv2` throughout, including the preparation command. The CPU is the default. To match the tested CTRPv2 fold 0 PCA route, use a CUDA-enabled PyTorch build and add `--primary-pca cuda` to the training command. The remaining operations run on the CPU. Randomized PCA can yield different projections across devices even with the same seed. Full fits are computationally intensive.

Each fit writes `fit.json`, `predictions.csv`, a local checksum registry and a `weights/` folder. The training command verifies prediction equality after reloading. Keep the entire output private. To inspect stages, pass `--stage primary`, `expression`, `direct` or `full` to the prediction command. Evaluate by joining on both pair identifiers and the fold. The preparation script may change row order.

## Training protocol

1. Partition fitting cells into three groups with seed 20260927 plus the outer fold number. Repeat the grouping within each nested fit. Fit variance screening, scaling, randomized PCA (seed 2026) and drug response statistics only on that fit.
2. Select the primary trace penalty ratio from 0.03, 0.1 and 0.3 by pooled inner RMSE. Use up to 3,000 variable genes and 128 components. The primary ridge reference sets the penalty scale. The auxiliary branch uses up to 64 components, a shared ridge effect and a residual trace model with ratio 0.1.
3. Estimate a convex fusion coefficient from held-out branch predictions. Fit partially pooled dependency slopes on a separate layer of cross-fitted residuals. Construct a further layer of held-out predictions for the shared and drug-specific target-feature regression.
4. Select its penalty from 1, 10 and 100 on the validation partition. Rebuild the cross-fitted targets and final model using training and validation together. Only the query keys enter the training program.

## Verification scope

The standalone code was checked with Python 3.13.11, NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.8.0 and PyTorch 2.9.1. The checks below used local study assets. The synthetic tests and summary-based statistical replay run with this repository alone.

| Check | GDSC2 | CTRPv2 |
| --- | --- | --- |
| Rebuilt outer query keys and fold assignments matched the archived design | 88,401 | 214,859 |
| Maximum absolute difference after replaying all seven archived models with rebuilt inputs | 6.39e-15 or less | 2.59e-14 or less |
| Fold 0 predictions compared after partial refitting | 12,456 | 30,232 |
| Maximum absolute difference for the partial refit | 1.19e-14 or less | 5.97e-8 or less |
| Fresh small-panel training with six real drugs, predictions identical after CLI reload | 96 | 96 |

The fold 0 partial refit recomputed branch selection, branch fitting, fusion calibration, dependency slopes and the final regression. It reused the two archived out-of-fold prediction tables for residual targets and the selected final regression penalty. The small-panel tests ran the full nested workflow on reduced cell and gene sets. A fresh end-to-end retraining of all fourteen study folds remains unverified. Historical CTRPv2 fold 0 retraining showed sensitivity to the primary PCA device. Similar aggregate scores do not establish identical predictions.
