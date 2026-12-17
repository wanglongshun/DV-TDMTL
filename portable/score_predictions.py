"""Score supplied predictions on the fixed DV-TDMTL core test panels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["fold", "cell_line_name", "pubchem_id"]
DRUG_KEY = ["fold", "pubchem_id"]
REFERENCE = "training_drug_mean"
RESPONSE = "response"


def read_input(path, keys, columns):
    try:
        frame = pd.read_csv(
            path, usecols=keys + columns, keep_default_na=False,
            dtype={"cell_line_name": str, "pubchem_id": str, "fold": int},
            float_precision="round_trip",
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if frame.duplicated(keys).any():
        raise ValueError(f"{path}: duplicate key in {', '.join(keys)}")
    if any(frame[column].eq("").any() for column in keys):
        raise ValueError(f"{path}: empty key")
    return frame


def attach(panel, input_frame, keys, columns, label):
    scored = panel.merge(input_frame, on=keys, how="left", validate="many_to_one")
    try:
        scored[columns] = scored[columns].apply(pd.to_numeric)
    except ValueError as exc:
        raise ValueError(f"{label}: non-numeric value on the fixed panel") from exc
    values = scored[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label}: missing or non-finite value on the fixed panel")
    return scored


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def table_scores(rows, candidates):
    eligible = [
        group for _, group in rows.groupby("pubchem_id")
        if len(group) >= 3 and (group[[RESPONSE, *candidates]].std() > 1e-12).all()
    ]
    observed = rows[RESPONSE].to_numpy(dtype=float)
    centered = observed - rows[REFERENCE].to_numpy(dtype=float)
    denominator = np.sum((centered - centered.mean()) ** 2)
    scores = {}
    for name in (REFERENCE, *candidates):
        squares = (observed - rows[name].to_numpy(dtype=float)) ** 2
        correlations = [pearson(g[RESPONSE], g[name]) for g in eligible] if name != REFERENCE else []
        scores[name] = {
            "rmse": float(np.sqrt(squares.mean())),
            "r2": float(1 - squares.sum() / denominator) if denominator > 0 else None,
            "pcc": float(np.mean(correlations)) if correlations else None,
        }
    return {"eligible_drugs": len(eligible), "scores": scores}


def interaction_scores(rows, candidate, comparator):
    observed, baseline, predicted = raw = rows[[RESPONSE, comparator, candidate]].to_numpy().T
    cells, _ = pd.factorize(rows["cell_line_name"])
    drugs, _ = pd.factorize(pd.MultiIndex.from_frame(rows[DRUG_KEY]))
    remainder = raw.copy()
    for _ in range(1000):
        maximum = 0.0
        for groups in (cells, drugs):
            counts = np.bincount(groups)
            centers = np.stack([np.bincount(groups, weights=values) / counts for values in remainder])
            delta = centers[:, groups]
            remainder -= delta
            maximum = max(maximum, np.abs(delta).max())
        if maximum < 1e-12:
            break
    else:
        raise ValueError("Additive projection did not converge")
    y, b, p = remainder
    denominator = np.sum(y ** 2)
    total_gain = np.sum((observed - baseline) ** 2) - np.sum((observed - predicted) ** 2)
    residual_gain = np.sum((y - b) ** 2) - np.sum((y - p) ** 2)
    return {
        label: {
            "pcc": pearson(y, values) if np.std(y) > 0 and np.std(values) > 0 else None,
            "r2": float(1 - np.sum((y - values) ** 2) / denominator) if denominator > 0 else None,
        }
        for label, values in ((comparator, b), (candidate, p))
    } | {"interaction_share_percent": float(100 * residual_gain / total_gain) if total_gain > 0 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True, help="Frozen query CSV, including the core_panel flag")
    parser.add_argument("--observations", type=Path, required=True, help="Keyed CSV with response in ln(IC50 in micromolar)")
    parser.add_argument("--predictions", type=Path, required=True, help="Keyed CSV with one column per candidate")
    parser.add_argument("--reference", type=Path, required=True, help="Frozen training_drug_mean by fold and drug")
    parser.add_argument("--models", nargs="+", required=True, help="Prediction column names")
    parser.add_argument("--interaction", nargs=2, metavar=("CANDIDATE", "COMPARATOR"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or set(args.models) & {*KEY, RESPONSE, REFERENCE}:
        parser.error("Model column names must be unique and distinct from the key, response and reference columns")
    if args.interaction and (len(set(args.interaction)) != 2 or not set(args.interaction) <= set(args.models)):
        parser.error("The interaction comparison requires two distinct columns included in --models")

    try:
        design = read_input(args.design, KEY, ["core_panel"])
        if not design["core_panel"].isin([0, 1]).all():
            raise ValueError("core_panel values must be 0 or 1")
        panel = design.loc[design["core_panel"].eq(1), KEY]
        if panel.empty:
            raise ValueError("The fixed core panel is empty")
        panel = attach(panel, read_input(args.observations, KEY, [RESPONSE]), KEY, [RESPONSE], "Observations")
        panel = attach(panel, read_input(args.predictions, KEY, args.models), KEY, args.models, "Predictions")
        panel = attach(panel, read_input(args.reference, DRUG_KEY, [REFERENCE]), DRUG_KEY, [REFERENCE], "Reference")
        result = {
            "rows": len(panel),
            "cells": int(panel["cell_line_name"].nunique()),
            "drugs": int(panel["pubchem_id"].nunique()),
            **table_scores(panel, args.models),
        }
        if args.interaction:
            result["interaction"] = interaction_scores(panel, *args.interaction)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
