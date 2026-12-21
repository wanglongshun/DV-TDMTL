"""Drug-centered retrospective screening for one matched leave-cell-line-out panel."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from score_predictions import KEY, REFERENCE, RESPONSE, read_input


def membership(low, high, k):
    """Share the remaining slots equally among drugs tied at the cutoff."""
    return ((k - low + 1) / (high - low + 1)).clip(0, 1)


def evaluate(frame, models):
    columns = [RESPONSE, *models]
    if not models or len(set(models)) != len(models) or set(models) & {*KEY, REFERENCE, RESPONSE}:
        raise ValueError("Use distinct model names, different from the reserved columns.")
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError("Missing or duplicate cell-drug key.")
    cell = frame.groupby("cell_line_name")
    if cell.fold.nunique().gt(1).any():
        raise ValueError("A cell line appears in more than one test fold.")
    values = frame[[*columns, REFERENCE]].astype(float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Expected finite values on the entire matched panel.")
    if frame.groupby(["fold", "pubchem_id"])[REFERENCE].nunique().gt(1).any():
        raise ValueError("Inconsistent fitting-set mean for a fold and drug.")
    sizes = cell.fold.transform("size")
    eligible = sizes.ge(20)
    if not eligible.any():
        raise ValueError("No cell line has at least 20 candidates.")
    panel = frame.loc[eligible, KEY].copy()
    values = values.loc[eligible]
    centered = values[columns].sub(values[REFERENCE], axis=0)
    groups = [panel[k] for k in KEY[:2]]
    by_cell = centered.groupby(groups)
    low, high = by_cell.rank(method="min"), by_cell.rank(method="max")
    ranks = (low + high) / 2
    fixed = membership(low[RESPONSE], high[RESPONSE], 5)
    results = []
    for tag, k in [("5", 5), ("10", 10), ("10pct", np.ceil(sizes[eligible] / 10)), ("20", 20)]:
        observed = membership(low[RESPONSE], high[RESPONSE], k)
        for model in models:
            selected = membership(low[model], high[model], k)
            scores = pd.DataFrame({
                "candidates": 1,
                "precision": selected * observed / k,
                "recall_of_five": selected * fixed / 5,
            }).groupby(groups).sum()
            results.append(scores.assign(model=model, budget=tag).reset_index())
    per_cell = pd.concat(results, ignore_index=True)
    summary = per_cell.groupby(["model", "budget"], sort=False).agg(
        cell_lines=("candidates", "size"), precision=("precision", "mean"),
        recall_of_five=("recall_of_five", "mean")).reset_index()
    return summary, per_cell, panel.join(ranks.add_suffix("_rank"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True, help="One complete matched panel CSV")
    parser.add_argument("--models", nargs="+", required=True, help="Raw prediction columns")
    parser.add_argument("--output", type=Path, required=True, help="New directory for results")
    args = parser.parse_args()
    try:
        frame = read_input(args.panel, KEY, [RESPONSE, REFERENCE, *args.models])
        tables = evaluate(frame, args.models)
        args.output.mkdir(parents=True, exist_ok=False)
        for name, table in zip(("summary", "per_cell", "ranks"), tables, strict=True):
            table.to_csv(args.output / (name + ".csv"), index=False)
        print(tables[0].to_string(index=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
