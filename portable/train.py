"""Fit one cell-disjoint DV-TDMTL fold from harmonized tables."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import target_features as heads
from predict import KEY, Model, encode, input_csv, read_json, sha
from train_views import views

RATIOS = (.03, .1, .3)
PENALTIES = (1., 10., 100.)


def read_panel(path, labels):
    columns = KEY + (["response"] if labels else [])
    frame = input_csv(path, columns=columns, string_columns=KEY)
    if frame.empty or frame[KEY].isna().any().any():
        raise ValueError("Empty panel or missing pair identifiers")
    if labels:
        frame["response"] = frame.response.astype(float)
        if not np.isfinite(frame.response).all():
            raise ValueError("Nonfinite response")
        frame = frame.drop_duplicates(columns).reset_index(drop=True)
    if frame.duplicated(KEY).any():
        raise ValueError("Conflicting fitting rows or duplicate query keys")
    return frame


def panels(folder, fold):
    train, val, query = [read_panel(folder / f"cv_split_{fold}_{role}.csv", role != "test")
                         for role in ("train", "validation", "test")]
    t, v, q = [set(part.cell_line_name) for part in (train, val, query)]
    if t & v or (t | v) & q:
        raise ValueError("Cell overlap between partitions")
    if set(query.pubchem_id) - set(train.pubchem_id) - set(val.pubchem_id):
        raise ValueError("Test queries must involve fitted drugs")
    return train, val, query


def resources(folder, expression_path):
    raw = input_csv(expression_path).drop(columns="cellosaurus_id", errors="ignore")
    genes = [c for c in raw if c != "cell_line_name"]
    lookup = {g: i for i, g in enumerate(genes)}
    union = read_json(folder / "union_genes.json")
    if not isinstance(union, list) or not union or len(union) != len(set(union)) or set(union) - lookup.keys():
        raise ValueError("Expected an ordered list of distinct auxiliary genes present in expression")
    mapping = read_json(folder / "targets.json")
    if not isinstance(mapping, dict) or any(
        not isinstance(v, list) or len(v) != len(set(v)) or any(not isinstance(g, str) for g in v)
        for v in mapping.values()
    ):
        raise ValueError("Expected drug identifiers mapped to lists of distinct dependency columns")
    dep = input_csv(folder / "dependencies.csv").set_index("cell_line_name")
    if dep.index.has_duplicates or dep.index.hasnans:
        raise ValueError("Expected unique dependency cell identifiers")
    columns = sorted({g for targets in mapping.values() for g in targets})
    if set(columns) - set(dep.columns):
        raise ValueError("Mapped dependency columns must be supplied, with blanks for missing values")
    dep = dep[columns].astype(float)
    if np.isinf(dep.to_numpy()).any():
        raise ValueError("Infinite dependency value")
    spec = dict(expression_genes=genes, union_indices=[lookup[g] for g in union],
                targets=mapping, dependency_genes=columns)
    return spec, raw, dep


def splits(frame, fold):
    cells = np.unique(frame.cell_line_name.to_numpy(str))
    np.random.default_rng(20260927 + fold).shuffle(cells)
    for group in np.array_split(cells, 3):
        if len(group) < 2:
            raise ValueError("Too few training cells for nested three-way cross-fitting")
        held = frame.cell_line_name.isin(group)
        yield frame[~held].reset_index(drop=True), frame[held].reset_index(drop=True)


def pool(oof, dependencies, mapping):
    scores = np.full(len(oof), np.nan)
    for drug, rows in oof.groupby("pubchem_id", sort=False).indices.items():
        genes = mapping.get(drug, [])
        if genes:
            scores[rows] = dependencies.reindex(index=oof.cell_line_name.iloc[rows],
                                                columns=genes).mean(axis=1).to_numpy()
    fit = oof.assign(score=scores, error=oof.response - oof.prediction).dropna(subset=["score"])
    stats = fit.groupby("pubchem_id").score.agg(["mean", "std"])
    fit = fit.join(stats[stats["std"] > 1e-8], on="pubchem_id", how="inner")
    z = (fit.score - fit["mean"]) / fit["std"]
    shared = float((z * fit.error).sum() / ((z * z).sum() + 100.))
    slopes = {}
    for drug, part in fit.assign(z=z).groupby("pubchem_id"):
        slope = ((part.z * part.error).sum() + 100 * shared) / ((part.z**2).sum() + 100)
        slopes[drug] = [float(stats.loc[drug, "mean"]), float(stats.loc[drug, "std"]), float(slope)]
    return slopes


def scales(frame):
    fallback = max(float(frame.response.std(ddof=0)), 1e-6)
    sd = {}
    for drug, part in frame.groupby("pubchem_id"):
        value = float(np.std(part.response, ddof=0))
        sd[drug] = value if len(part) >= 3 and value >= 1e-6 else fallback
    return dict(global_scale=fallback, drugs=sd)


def scale_at(state, frame):
    return frame.pubchem_id.map(state["drugs"]).fillna(state["global_scale"]).to_numpy()


class Trainer:
    def __init__(self, dataset, fold, spec, raw, dep, device):
        self.dataset, self.fold, self.spec = dataset, fold, spec
        self.device, self.dep = device, dep
        self.expression = self.model({}, {}).prepare(raw)
        self.union = spec["union_indices"]
        self.log = []

    def model(self, meta, weights):
        return Model.from_fit(self.dataset, self.fold, self.spec, meta, weights)

    def predict(self, model, held, stage):
        # Rare drugs can be absent from an inner fit. Outer queries are checked separately.
        known = held.pubchem_id.isin(model.meta["drug_ids"]).to_numpy()
        pred = np.full(len(held), model.meta["global_mean"], dtype=float)
        if known.any():
            pred[known] = model.predict(held.loc[known, KEY], self.expression, self.dep, stage).prediction
        return pred

    def select_ratio(self, frame):
        totals = np.zeros(len(RATIOS))
        for fit, held in splits(frame, self.fold):
            cells, rows = np.unique(held.cell_line_name.to_numpy(str), return_inverse=True)
            raw = self.expression.get_feature_matrix("gene_expression", cells)
            for i, (drugs, w) in enumerate(views(fit, self.expression, self.union, RATIOS, self.device)):
                x = encode(raw, w, "primary").numpy()
                ix = pd.Index(drugs).get_indexer(held.pubchem_id)
                known = ix >= 0
                d = ix[known]
                pred = np.full(len(held), fit.response.mean(), np.float32)
                reg = (x[rows[known]] * w["primary_weight"][:, d].T).sum(1)
                pred[known] = w["primary_means"][d] + w["primary_scales"][d] * reg
                err = pred.astype(float) - held.response.to_numpy(float)
                totals[i] += err @ err
        return RATIOS[int(np.argmin(totals))], np.sqrt(totals / len(frame)).tolist()

    def raw_model(self, frame):
        ratio, scores = self.select_ratio(frame)
        drugs, primary = next(views(frame, self.expression, self.union, [ratio], self.device))
        other, aux = next(views(frame, self.expression, self.union, [.1], self.device, auxiliary=True))
        if drugs != other:
            raise ValueError("Branch drug orders differ")
        meta = dict(train_cells=sorted(set(frame.cell_line_name)), drug_ids=drugs,
                    global_mean=float(frame.response.mean()), ratio=ratio, ratio_rmse=scores)
        self.log.append(dict(cells=len(meta["train_cells"]), ratio=ratio, rmse=scores))
        return self.model(meta, primary | aux)

    def fusion(self, frame):
        parts = []
        for fit, held in splits(frame, self.fold):
            model = self.raw_model(fit)
            model.meta["alpha"] = 1.
            primary = self.predict(model, held, "expression")
            model.meta["alpha"] = 0.
            aux = self.predict(model, held, "expression")
            parts.append((primary - aux, held.response.to_numpy(float) - aux))
        delta, error = [np.concatenate(arrays) for arrays in zip(*parts)]
        den = float(delta @ delta)
        alpha = .625 if den <= 1e-20 else float(np.clip((delta @ error) / den, 0, 1))
        model = self.raw_model(frame)
        model.meta["alpha"] = alpha
        return model

    def cross_fit(self, frame, fit_fn, stage):
        parts = []
        for fit, held in splits(frame, self.fold):
            model = fit_fn(fit)
            prediction = self.predict(model, held, stage)
            parts.append(held.assign(response=held.response.astype(np.float32), prediction=prediction))
        oof = pd.concat(parts, ignore_index=True)
        if len(oof) != len(frame) or oof.duplicated(KEY).any():
            raise RuntimeError("Incomplete cross-fitting")
        return oof

    def direct(self, frame):
        oof = self.cross_fit(frame, self.fusion, "expression")
        params = pool(oof, self.dep, self.spec["targets"])
        model = self.fusion(frame)
        model.meta["target_parameters"] = params
        return model

    def with_head(self, frame, validation=None, penalty=None):
        oof = self.cross_fit(frame, self.direct, "direct")
        model = self.direct(frame)
        extractor = heads.Features(self.expression, self.spec["targets"], self.dep).fit(frame.cell_line_name)
        response_scales = scales(frame)
        target = (oof.response.to_numpy(float) - oof.prediction.to_numpy()) / scale_at(response_scales, oof)
        design, prep = heads.preprocess(extractor.transform(oof), True)
        search = []
        if validation is not None:
            base = self.predict(model, validation, "direct")
            xval, _ = heads.preprocess(extractor.transform(validation), True, prep)
            for candidate in PENALTIES:
                head = heads.solve(design, target, oof.pubchem_id, candidate)
                pred = base + scale_at(response_scales, validation) * heads.predict(head, xval, validation.pubchem_id)
                rmse = float(np.sqrt(np.mean((pred - validation.response.to_numpy(float))**2)))
                search.append(dict(penalty=candidate, rmse=rmse))
            return min(search, key=lambda row: row["rmse"])["penalty"], search
        head = heads.solve(design, target, oof.pubchem_id, penalty)
        state = extractor.state()
        model.weights.update(target_mean=state.pop("mean"), target_scale=state.pop("scale"),
                             head_shared=head["shared"], head_private=head["private"])
        model.weights.update({"head_preprocess_" + k: v for k, v in prep.items()})
        model.meta.update(target_feature_state=state, response_scales=response_scales,
                          head_drugs=head["tasks"].tolist(), penalty=penalty)
        return model

    def fit(self, train, val):
        print("Selecting residual penalty on validation cells", flush=True)
        penalty, search = self.with_head(train, validation=val)
        print(f"Refitting on training and validation cells with penalty {penalty}", flush=True)
        model = self.with_head(pd.concat([train, val], ignore_index=True), penalty=penalty)
        model.meta["validation"] = search
        return model


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8")


def export(model, folder):
    dest = folder / "weights"
    dest.mkdir(parents=True, exist_ok=False)
    stem = f"{model.ds}_fold_{model.fold}"
    write_json(dest / f"{stem}.json", model.meta)
    write_json(dest / f"{model.ds}_inputs.json", model.input)
    np.savez(dest / f"{stem}.npz", **model.weights)
    write_json(folder / "registry.json", {p.name: sha(p) for p in dest.iterdir()})


def run(dataset, fold, folder, output, device="cpu", expression=None):
    if output.exists():
        raise FileExistsError("Use a new output directory for each fit")
    train, val, query = panels(folder, fold)
    spec, raw, dep = resources(folder, expression or folder / "gene_expression.csv")
    trainer = Trainer(dataset, fold, spec, raw, dep, device)
    del raw
    for part in (train, val, query):
        if set(part.cell_line_name) - set(trainer.expression.matrix.index):
            raise ValueError("Restrict all partitions to cells with expression before fitting")
    model = trainer.fit(train, val)
    result = model.predict(query, trainer.expression, dep)
    output.mkdir(parents=True, exist_ok=False)
    export(model, output)
    reloaded = Model(dataset, fold, output)
    check = reloaded.predict(query, trainer.expression, dep)
    pd.testing.assert_frame_equal(result, check, check_exact=True)
    result.to_csv(output / "predictions.csv", index=False)
    write_json(output / "fit.json", dict(dataset=dataset, fold=fold, primary_pca=device,
               rows=[len(train), len(val), len(query)], validation=model.meta["validation"],
               alpha=model.meta["alpha"], ratio=model.meta["ratio"], penalty=model.meta["penalty"],
               ratio_grid=RATIOS, scope_searches=trainer.log, reload_verified=True))
    print(f"Verified {len(result)} predictions after model reload")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["GDSC2", "CTRPv2"], required=True)
    parser.add_argument("--fold", type=int, choices=range(7), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--expression", type=Path, help="Override the input gene_expression.csv path")
    parser.add_argument("--primary-pca", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    with threadpool_limits(4):
        run(args.dataset, args.fold, args.data, args.output, args.primary_pca, args.expression)
