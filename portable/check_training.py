"""Offline synthetic end-to-end test of both expression scales."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from train import KEY, Model, heads, input_csv, panels, run, write_json


def example(folder):
    rng = np.random.default_rng(2026)
    cells = [f"C{i}" for i in range(84)]
    genes = [f"G{i}" for i in range(9)]
    x = rng.uniform(1, 8, (len(cells), len(genes)))
    expr = pd.DataFrame(x, columns=genes, index=cells)
    pd.concat([expr, expr.iloc[:1]]).to_csv(folder / "gene_expression.csv", index_label=KEY[0])
    dep = pd.DataFrame(rng.normal(size=(len(cells), 3)), columns=genes[:3], index=cells)
    dep.iloc[::3] = np.nan
    dep.to_csv(folder / "dependencies.csv", index_label=KEY[0])
    write_json(folder / "union_genes.json", genes[1:6])
    write_json(folder / "targets.json", {"01": genes[:2], "02": ["G2"], "03": ["G0"]})
    y = x[:, :4] * .2 + rng.normal(size=(len(cells), 4))
    for role, subset in [("train", range(60)), ("validation", range(60, 72)), ("test", range(72, 84))]:
        pairs = [(cells[i], f"0{j+1}", y[i, j]) for i in subset for j in range(4) if (i+j) % 11]
        df = pd.DataFrame(pairs, columns=KEY + ["response"])
        if role == "test":
            df = df[KEY]
        else:
            df = pd.concat([df, df.iloc[:1]])
        df.to_csv(folder / f"cv_split_0_{role}.csv", index=False)


def check(folder):
    example(folder)
    heads.self_check()
    for ds in ("GDSC2", "CTRPv2"):
        dest = folder / ds
        result = run(ds, 0, folder, dest)
        model = Model(ds, 0, dest)
        expr = input_csv(folder / "gene_expression.csv")
        prepared = model.prepare(expr)
        raw = expr.iloc[0, 1:].to_numpy(float)
        expected = raw if ds == "GDSC2" else np.log2(1 + raw)
        np.testing.assert_allclose(prepared.matrix.loc["C0"], expected, atol=1e-6)
        train, val, keys = panels(folder, 0)
        assert set(model.meta["train_cells"]) == set(train.cell_line_name) | set(val.cell_line_name)
        assert model.meta["target_parameters"] and result.dependency_observed.nunique() == 2
        assert np.isfinite(result.prediction).all() and len(result) == len(keys)
        for stage in ("primary", "expression", "direct", "full"):
            missing = model.predict(keys, prepared, pd.DataFrame(), stage)
            assert np.isfinite(missing.prediction).all()
        print(f"{ds} synthetic training passed")
    path = folder / "cv_split_0_test.csv"
    keys.assign(response="ignored").to_csv(path, index=False)
    pd.testing.assert_frame_equal(panels(folder, 0)[2], keys)
    keys.iloc[0, 0] = train.iloc[0, 0]
    keys.to_csv(path, index=False)
    try:
        panels(folder, 0)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("Overlapping cells were accepted")
    print("PASS: query labels ignored and cell overlap rejected")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1), TemporaryDirectory() as tmp:
        check(Path(tmp))
