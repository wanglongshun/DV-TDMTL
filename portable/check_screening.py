"""Offline regression tests using synthetic rankings only."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from screening import evaluate


def fixture(n=25):
    rank = np.arange(n, dtype=float)
    mean = -2 * rank
    return pd.DataFrame(dict(fold=0, cell_line_name="A", pubchem_id=rank.astype(int),
                             training_drug_mean=mean, response=rank + mean,
                             exact=rank + mean, reverse=-rank + mean))


class TestScreening(unittest.TestCase):
    def test_cutoff_and_budget(self):
        data = fixture()
        data.loc[5, "exact"] = 4 + data.loc[5, "training_drug_mean"]
        summary, cells, ranks = evaluate(data, ["exact", "reverse"])
        scores = summary.set_index(["model", "budget"])
        self.assertAlmostEqual(scores.loc[("exact", "5"), "precision"], .9)
        self.assertEqual(scores.loc[("exact", "10"), "recall_of_five"], 1.)
        self.assertAlmostEqual(scores.loc[("exact", "10pct"), "recall_of_five"], .6)
        self.assertEqual(scores.loc[("reverse", "5"), "precision"], 0.)
        self.assertEqual(ranks.loc[5, "exact_rank"], 5.5)
        self.assertEqual(len(cells), 8)

    def test_weighting_and_exclusion(self):
        data = pd.concat([fixture(20), fixture(40).assign(cell_line_name="B"),
                          fixture(19).assign(cell_line_name="C")], ignore_index=True)
        data.loc[20:59, "exact"] = data.loc[20:59, "reverse"]
        summary, _, _ = evaluate(data, ["exact"])
        self.assertAlmostEqual(summary.precision.iloc[0], .5)
        self.assertEqual(summary.cell_lines.iloc[0], 2)

    def test_bad_panels(self):
        a = fixture()
        b = a.copy()
        b.loc[2, "fold"] = 1
        for panel in (b, pd.concat([a, a]), a.assign(exact=np.inf), fixture(19)):
            with self.assertRaises(ValueError):
                evaluate(panel, ["exact"])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            fixture().to_csv(path / "in.csv", index=False)
            subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("screening.py")),
                            "--panel", str(path / "in.csv"), "--models", "exact", "reverse",
                            "--output", str(path / "out")], check=True, capture_output=True)
            summary = pd.read_csv(path / "out/summary.csv")
            self.assertAlmostEqual(summary.precision.iloc[0], 1.)


if __name__ == "__main__":
    unittest.main()
