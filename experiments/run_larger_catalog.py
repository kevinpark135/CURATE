"""Extend the reduced main experiment with one larger catalog."""

import argparse
import json
import os
from itertools import product
from pathlib import Path

from experiments.run_main_experiment import (
    CALIBRATION, COMMIT, FEATURES, RATES, SEEDS, completed, read_json,
    run_case, sha256, summarize, write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-size", type=int, choices=(2500, 7428), default=2500)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    size = args.catalog_size
    root = args.output or Path(f"results/local/main-experiment-{size}")
    cases = [
        {"id": f"m{size}-s{seed}-q{int(rate * 100):03}", "catalog": size,
         "rate": rate, "seed": seed, "rounds": 500}
        for seed, rate in product(SEEDS, RATES)
    ]
    if args.dry_run:
        print(json.dumps(cases, indent=2))
        return
    sources = ("experiments/run_larger_catalog.py", "experiments/run_main_experiment.py",
               "experiments/kgrec_baseline.py", "experiments/track_policies.py",
               "kgrec/track_model.py", "tests/verify_track_runs.py")
    inputs = {"features": sha256(FEATURES), "calibration": sha256(CALIBRATION), "upstream": COMMIT,
              "source": {name: sha256(Path(name)) for name in sources}}
    manifest = {"inputs": inputs, "cases": cases}
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    if path.exists():
        if read_json(path) != manifest:
            parser.error("Saved manifest differs from this design or revision. Use a new output directory.")
    else:
        write_json(path, manifest)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    for case in cases:
        run_case(root, case, inputs, env)
    summarize(root, cases, inputs)
    print(f"{sum(completed(root / case['id'], case, inputs) for case in cases)}/{len(cases)} complete in {root}")


if __name__ == "__main__":
    main()
