"""Check the synthetic scoring fixture, screening metrics and statistical replay."""
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory



root = Path(__file__).resolve().parent
portable = root / 'portable'

def run(folder, *args):
    subprocess.run([sys.executable, '-B', *args], cwd=folder, check=True)

def compare(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, list):
        for a, b in zip(actual, expected, strict=True):
            compare(a, b)
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-10)
    else:
        assert actual == expected

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without Python optimization to enable the checks.")
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / 'scores.json'
        run(portable, 'score_predictions.py', '--design', 'scoring_examples/design.csv',
            '--observations', 'scoring_examples/observations.csv',
            '--predictions', 'scoring_examples/predictions.csv',
            '--reference', 'scoring_examples/training_drug_means.csv',
            '--models', 'forest', 'dv', '--interaction', 'dv', 'forest', '--output', out)
        ref = portable / 'scoring_examples' / 'expected.json'
        compare(json.loads(out.read_text(encoding='utf-8')), json.loads(ref.read_text(encoding='utf-8')))
        print('Scoring example passed', flush=True)
    run(portable, 'check_screening.py')
    run(root, 'statistics/replay.py')
