# Retrospective drug prioritization

This evaluation implements the drug-centered ranking calculations in Section 3.5 and Supplementary Sections S8.3 and S10. It takes **one dataset and one matched test panel per run**. The core comparisons and the additional TransCDR comparison use different candidate sets. Construct each intersection before running the script. Include only drugs with measured responses and finite predictions for every model on that panel.

## Run a synthetic example

```sh
python -m pip install -r portable/requirements-scoring.txt
python portable/screening.py --panel portable/scoring_examples/screening.csv --models exact reverse --output runs/screening_demo
```

Use a new output directory on each run. The artificial cell has 25 drugs. After centering, the exact predictor recovers all five observed leaders and the reversed predictor recovers none at budget five. Run `python portable/check_screening.py` to also test ties, small panels, unequal candidate counts and invalid keys.

To rerun the screening step on predictions from the [end-to-end demo](README.md#end-to-end-demo), use the following command.

```sh
python portable/screening.py --panel runs/demo/panel.csv --models full primary --output runs/demo_rescored
```

## Input

Use a single CSV with one record per held-out pair and the following columns.

| Column | Meaning |
|---|---|
| fold | Integer outer fold, with each cell line assigned to one fold |
| cell_line_name | Cell line identifier |
| pubchem_id | Drug identifier, read as text |
| response | Observed fitted ln IC50 |
| training_drug_mean | Mean ln IC50 for that drug from the fitting portion of the same fold |
| One column per model | Predictions on the original ln IC50 scale, named with `--models` |

Never estimate the reference means from held-out responses. The script subtracts the same drug mean from the observation and all predictions. Smaller values indicate greater relative sensitivity. Cells with fewer than 20 candidates are excluded. Ties across a cutoff share the available slots equally.

## Outputs

- `summary.csv` gives equal-weight means over eligible cell lines. All scores are fractions. Multiply by 100 for percentages.
- `per_cell.csv` contains cell-level metrics for budgets of 5, 10, 20 and 10% of candidates rounded up.
- `ranks.csv` contains ascending drug-centered ranks, with average ranks for ties. These ranks are for inspection. Scoring uses fractional membership at the cutoff.

Precision compares the selected set of size k with the observed top k and divides the overlap by k. Recall of five always uses the observed top five and divides the overlap by five. Each overlap sums the products of observed and predicted memberships. The two metrics agree at k = 5.

## Study checks

The core panels retained 935 GDSC2 and 745 CTRPv2 cell lines. The corresponding four-model panels including TransCDR retained 899 and 487. For Table 3 and Table S22, the illustrative cells were selected among cells with the median candidate count using the first canonical Cellosaurus ID in ascending order. LP-1 had 91 candidates and MG-63 had 270. The examples include both successful and unsuccessful selections.

The script computes point estimates. It does not perform drug annotation, choose illustrative cases, fit comparator models or generate paired intervals. Study predictions and labels are excluded. The synthetic example tests the calculations independently of study access.
