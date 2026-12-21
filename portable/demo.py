"""Run a complete, artificial leave-cell-line-out example on CPU."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from predict import KEY, Model, input_csv
from prepare import prepare
from score_predictions import table_scores
from screening import evaluate
from train import panels, run, write_json


def make_inputs(folder, dataset):
    """Generate miniature files with the same column names as the study inputs."""
    rng = np.random.default_rng(2026)
    cells = [f"SYN-{i:03d}" for i in range(84)]
    genes = [f"GENE{i}" for i in range(12)]
    drugs = [f"D{i:02d}" for i in range(25)]
    ids = [f"SYN-ID-{i}" for i in range(len(cells))]
    models = [f"M{i}" for i in range(len(cells))]
    expr = rng.uniform(1, 8, (len(cells), len(genes)))
    dep = rng.normal(size=(len(cells), 4))
    effect = rng.normal(size=(len(genes), len(drugs))) / 6
    response = (expr - 4.5) @ effect + rng.normal(size=len(drugs))
    response[:, :4] += dep
    response += rng.normal(scale=.3, size=response.shape)
    dep[::3] = np.nan
    raw = expr if dataset == "GDSC2" else np.exp2(expr) - 1
    pd.DataFrame(raw, columns=genes, index=cells).to_csv(
        folder / "gene_expression.csv", index_label="cell_line_name")
    pd.DataFrame(dict(cell_line_name=cells, cellosaurus_id=ids)).to_csv(
        folder / "cell_line_names.csv", index=False)
    pd.DataFrame(dict(ModelID=models, RRID=ids, StrippedCellLineName=cells)).to_csv(
        folder / "Model.csv", index=False)
    pd.DataFrame(dep, columns=genes[:4], index=models).to_csv(
        folder / "CRISPRGeneEffect.csv", index_label="ModelID")
    pd.DataFrame(dict(dataset=dataset, drug_id=drugs[:4],
                      depmap_gene_effect_column=genes[:4])).to_csv(
        folder / "mapping.csv", index=False)
    (folder / "genes.gmt").write_text(
        "\t".join(["synthetic", "demo", *genes[:8]]) + "\n", encoding="utf-8")
    write_json(folder / "folds.json", [dict(dataset=dataset, fold=0, train=cells[:60],
                                           validation=cells[60:72], query=cells[72:])])
    keys = pd.MultiIndex.from_product([cells, drugs], names=KEY)
    data = pd.DataFrame({"LN_IC50_curvecurator": response.ravel()}, index=keys)
    data.to_csv(folder / f"{dataset}.csv")


def demo(output, dataset):
    output.mkdir(parents=True, exist_ok=False)
    source, prepared, fitted = [output / name for name in ("source", "prepared", "fit")]
    source.mkdir()
    make_inputs(source, dataset)
    prepare(dataset, source, source, source / "genes.gmt", source / "mapping.csv",
            source / "folds.json", prepared)
    expression = source / "gene_expression.csv"
    train, validation, query = panels(prepared, 0)
    if list(query.columns) != KEY:
        raise RuntimeError("Expected a label-free test panel")
    predictions = run(dataset, 0, prepared, fitted, expression=expression)
    model = Model(dataset, 0, fitted)
    features = model.prepare(input_csv(expression))
    primary = model.predict(query, features, pd.DataFrame(), stage="primary")
    # Hold labels outside the fit. Compute drug means on fitting cells only.
    means = pd.concat([train, validation]).groupby("pubchem_id").response.mean()
    labels = pd.read_csv(source / f"{dataset}.csv").rename(
        columns={"LN_IC50_curvecurator": "response"})
    panel = query.merge(labels, on=KEY, validate="1:1")
    for name, pred in [("full", predictions), ("primary", primary)]:
        panel = panel.merge(pred[KEY + ["prediction"]].rename(columns={"prediction": name}),
                            on=KEY, validate="1:1")
    if len(panel) != 300:
        raise RuntimeError("Incomplete synthetic panel")
    panel["training_drug_mean"] = panel.pubchem_id.map(means)
    panel["fold"] = 0
    panel.to_csv(output / "panel.csv", index=False)
    models = ["full", "primary"]
    write_json(output / "scores.json", table_scores(panel, models))
    summary, _, ranks = evaluate(panel, models)
    ranks.to_csv(output / "ranks.csv", index=False)
    summary.to_csv(output / "screening.csv", index=False)
    print(summary.to_string(index=False))
    print("PASS: 12 synthetic query cells, 25 drugs per cell. Outputs:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="A new directory")
    parser.add_argument("--dataset", choices=("GDSC2", "CTRPv2"), default="GDSC2",
                        help="Expression input convention for the simulated panel")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        demo(args.output, args.dataset)
