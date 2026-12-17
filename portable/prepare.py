"""Build model inputs from DrEval, DepMap, curated targets, GMT and cell partitions."""
import argparse
import csv
from pathlib import Path
import re

import numpy as np
import pandas as pd

from train import KEY, panels, read_json, write_json


def gene_union(expression, gmt):
    with expression.open(encoding="utf-8-sig", newline="") as f:
        genes = set(next(csv.reader(f))) - {"cellosaurus_id", KEY[0]}
    union = set()
    for line in gmt.read_text(encoding="utf-8-sig").splitlines():
        overlap = set(line.split("\t")[2:]) & genes
        if 5 <= len(overlap) <= 2000:
            union.update(overlap)
    if not union:
        raise ValueError("No eligible pathways in expression")
    return sorted(union)


def dependencies(source, depmap, genes):
    def normalize(value):
        return re.sub("[^a-z0-9]", "", str(value).strip().lower())

    local = pd.read_csv(source / "cell_line_names.csv", dtype=str)
    rrid = local.dropna(subset=["cellosaurus_id"]).drop_duplicates("cellosaurus_id")
    by_id = rrid.set_index("cellosaurus_id").cell_line_name.to_dict()
    local["norm"] = local.cell_line_name.map(normalize)
    by_name = local.drop_duplicates("norm").set_index("norm").cell_line_name.to_dict()
    path = depmap / "CRISPRGeneEffect.csv"
    first = pd.read_csv(path, nrows=0).columns[0]
    values = pd.read_csv(path, usecols=[first, *sorted(genes)], dtype={first: str}).set_index(first)
    if values.index.has_duplicates:
        raise ValueError("Ambiguous DepMap model identifiers")
    models = pd.read_csv(depmap / "Model.csv", dtype=str)
    models = models[models.ModelID.isin(values.index)].copy()
    models["cell"] = models.RRID.map(by_id)
    missing = models.cell.isna()
    models.loc[missing, "cell"] = models.loc[missing, "StrippedCellLineName"].map(normalize).map(by_name)
    # Historical ordering resolves repeated matches. Keep the counts for auditing.
    matched = models.dropna(subset=["cell"])
    unique = matched.drop_duplicates("cell")
    result = values.loc[unique.ModelID].copy()
    result.index = unique.cell.to_numpy(str)
    return result, len(matched) - len(unique)


def prepare(dataset, source, depmap, gmt, mapping, folds, output):
    if output.exists():
        raise FileExistsError("Choose a new data directory")
    union = gene_union(source / "gene_expression.csv", gmt)
    table = pd.read_csv(mapping, dtype=str)
    selected = table[table.dataset == dataset][["drug_id", "depmap_gene_effect_column"]]
    if selected.empty or selected.isna().any().any():
        raise ValueError("Check the dataset and curated target columns")
    targets = selected.groupby("drug_id").depmap_gene_effect_column.apply(lambda x: sorted(set(x))).to_dict()
    dep, repeated = dependencies(source, depmap, set(selected.depmap_gene_effect_column))
    measure = "LN_IC50_curvecurator"
    frame = pd.read_csv(source / f"{dataset}.csv", usecols=KEY + [measure],
                        dtype=dict.fromkeys(KEY, str)).rename(columns={measure: "response"})
    frame = frame.dropna(subset=KEY + ["response"])
    frame = frame[np.isfinite(frame.response)]
    count = len(frame)
    frame = frame.drop_duplicates()
    partitions = [p for p in read_json(folds) if p["dataset"] == dataset]
    if not partitions or len({p["fold"] for p in partitions}) != len(partitions):
        raise ValueError("Missing or repeated outer fold")
    output.mkdir(parents=True)
    write_json(output / "union_genes.json", union)
    write_json(output / "targets.json", targets)
    dep.to_csv(output / "dependencies.csv", index_label=KEY[0])
    summary = dict(dataset=dataset, genes=len(union), mapped_drugs=len(targets),
                   dependency_cells=len(dep), repeated_model_matches=repeated,
                   exact_duplicates_removed=count - len(frame), folds={})
    for part in partitions:
        fold = part["fold"]
        if fold not in range(7):
            raise ValueError("Fold index outside 0 to 6")
        for role, key in (("train", "train"), ("validation", "validation"), ("test", "query")):
            block = frame[frame.cell_line_name.isin(part[key])]
            if set(block.cell_line_name) != set(part[key]):
                raise ValueError(f"Missing responses for specified cells in fold {fold} {role}")
            if block.duplicated(KEY).any():
                raise ValueError("Different response values for the same pair")
            if role == "test":
                block = block[KEY]
            block.to_csv(output / f"cv_split_{fold}_{role}.csv", index=False)
        summary["folds"][fold] = [len(x) for x in panels(output, fold)]
    write_json(output / "preparation.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["GDSC2", "CTRPv2"], required=True)
    for name in ("source", "depmap", "gmt", "mapping", "folds", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    prepare(**vars(parser.parse_args()))
