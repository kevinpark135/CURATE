"""Run the approved reduced Milestone 4 design sequentially."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter, time_ns

from experiments.deezer_baseline import COMMIT, POLICIES
from kgrec.track_model import CALIBRATION, FEATURES


CATALOGS = (100, 500, 1000)
RATES = (1.0, .5, .25, .1)
SEEDS = tuple(range(453, 458))
ARTIFACTS = (
    "config.json", "user_schedule.npy", "per_round.json", "summary.json",
    "cumulative_regret.json", "cumulative_regret.png", "verification.txt",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def completed(path, case, inputs):
    try:
        record = read_json(path / "COMPLETE.json")
        return (record["case"] == case and record["inputs"] == inputs
                and record["artifacts"] == {name: sha256(path / name) for name in ARTIFACTS})
    except (OSError, ValueError, KeyError):
        return False


def record_event(root, case, status, **details):
    event = {"utc": datetime.now(timezone.utc).isoformat(), "case": case["id"], "status": status, **details}
    with (root / "progress.jsonl").open("a") as log:
        print(json.dumps(event), file=log)


def run_case(root, case, inputs, env):
    target = root / case["id"]
    staging = root / f".{case['id']}.partial"
    if completed(target, case, inputs):
        print(f"skip verified {case['id']}", flush=True)
        return
    for path in (target, staging):
        if path.exists():
            path.rename(root / f"{path.name.lstrip('.')}.incomplete-{time_ns()}")
    staging.mkdir()
    run = staging / "run"
    runner = [sys.executable, "-W", "error::RuntimeWarning", "-m", "experiments.kgrec_baseline",
              "--nested-catalog", "--record-peak-rss", "--catalog-size", str(case["catalog"]), "--seed", str(case["seed"]),
              "--feedback-rate", str(case["rate"]), "--rounds", str(case["rounds"]),
              "--users-per-round", "100", "--output", str(run)]
    verifier = [sys.executable, "-W", "error::RuntimeWarning", "tests/verify_track_runs.py", str(run)]
    start = perf_counter()
    record_event(root, case, "running")
    print(f"run {case['id']}", flush=True)
    try:
        with (staging / "runner.txt").open("w") as log:
            subprocess.run(runner, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        with (run / "verification.txt").open("w") as log:
            subprocess.run(verifier, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        peak = re.search(r"^peak_rss_bytes=(\d+)$", (staging / "runner.txt").read_text(), re.MULTILINE)
        record = {"case": case, "inputs": inputs, "wall_seconds": perf_counter() - start,
                  "peak_rss_bytes": int(peak[1]) if peak else None,
                  "artifacts": {name: sha256(run / name) for name in ARTIFACTS}}
        write_json(run / "COMPLETE.json", record)
        run.rename(target)
        (staging / "runner.txt").unlink()
        staging.rmdir()
    except (Exception, KeyboardInterrupt) as error:
        record_event(root, case, "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     returncode=getattr(error, "returncode", None), wall_seconds=perf_counter() - start)
        raise
    record_event(root, case, "complete", returncode=0, wall_seconds=record["wall_seconds"])
    print(f"verified {case['id']} in {record['wall_seconds']:.1f}s", flush=True)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, cases, inputs):
    import numpy as np
    from scipy.stats import t

    rows = []
    timings = []
    groups = {}
    matched = {}
    nested = {}
    for case in cases:
        run = root / case["id"]
        if not completed(run, case, inputs):
            continue
        config = read_json(run / "config.json")
        completion = read_json(run / "COMPLETE.json")
        timing = {"catalog": case["catalog"], "q": case["rate"], "seed": case["seed"],
                  "rounds": case["rounds"], "wall_seconds": completion["wall_seconds"],
                  "peak_rss_bytes": completion["peak_rss_bytes"]}
        timings.append(timing)
        rounds = read_json(run / "per_round.json")
        curves = read_json(run / "cumulative_regret.json")
        schedule = config["user_schedule_sha256"]
        ids = config["catalog_track_ids"]
        reference = [schedule, ids, config["rng_seeds"], [row["oracle_expected_reward"] for row in rounds],
                     [row["policies"]["random"]["recommendations_sha256"] for row in rounds], curves["random"]]
        key = (case["seed"], case["catalog"])
        assert reference == matched.setdefault(key, reference)
        nested.setdefault(case["seed"], {})[case["catalog"]] = (schedule, ids)
        horizons = sorted({100, 250, case["rounds"]} & set(range(1, case["rounds"] + 1)))
        for horizon in horizons:
            metrics = {name: curves[name][horizon - 1] for name in POLICIES}
            metrics["linear_minus_segment"] = metrics["ts-lin-pessimistic"] - metrics["ts-seg-pessimistic"]
            for name, regret in metrics.items():
                row = {"catalog": case["catalog"], "q": case["rate"], "seed": case["seed"],
                       "round": horizon, "metric": name, "regret_per_session": regret / (100 * horizon)}
                rows.append(row)
                group = (case["catalog"], case["rate"], horizon, name)
                groups.setdefault(group, []).append(row["regret_per_session"])
    for catalogs in nested.values():
        largest = catalogs[max(catalogs)]
        for size, (schedule, ids) in catalogs.items():
            assert schedule == largest[0] and ids == largest[1][:size]
    if not rows:
        return
    write_csv(root / "per_seed.csv", rows)
    write_csv(root / "timings.csv", timings)
    aggregate = []
    for (size, rate, horizon, name), values in sorted(groups.items()):
        n = len(values)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1)) if n > 1 else None
        margin = float(t.ppf(.975, n - 1) * sd / np.sqrt(n)) if sd is not None else None
        aggregate.append({"catalog": size, "q": rate, "round": horizon, "metric": name,
                          "n": n, "mean": mean, "sample_sd": sd,
                          "ci_low": mean - margin if margin is not None else None,
                          "ci_high": mean + margin if margin is not None else None})
    write_csv(root / "summary.csv", aggregate)

    os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = sorted({row["catalog"] for row in aggregate})
    final_round = max(case["rounds"] for case in cases)
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.5 * len(sizes), 3.6), sharey=True,
                             squeeze=False, layout="constrained")
    for size, ax in zip(sizes, axes[0]):
        for name, label in POLICIES.items():
            values = [row for row in aggregate if row["catalog"] == size
                      and row["round"] == final_round and row["metric"] == name]
            if not values:
                continue
            ax.errorbar([row["q"] for row in values], [row["mean"] for row in values],
                        yerr=[row["ci_high"] - row["mean"] if row["n"] > 1 else 0 for row in values],
                        marker="o", capsize=3, label=label)
        ax.set(title=f"{size:,} tracks", xlabel="Feedback observation rate")
        ax.set_xticks(sorted({case["rate"] for case in cases}))
        ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("Final regret per session")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    for extension in ("png", "pdf"):
        fig.savefig(root / f"final_regret.{extension}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/local/main-experiment"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--summary-only", action="store_true")
    parser.add_argument("--core-only", action="store_true", help="Run the 100- and 500-track conditions first")
    args = parser.parse_args()
    root = args.output / "benchmark" if args.benchmark else args.output
    cases = [
        {"id": f"m{size}-s{seed}-q{int(rate * 100):03}", "catalog": size, "rate": rate,
         "seed": seed, "rounds": 100 if args.benchmark else 500}
        for size, seed, rate in product(CATALOGS, (453,) if args.benchmark else SEEDS,
                                        (1., .1) if args.benchmark else RATES)
    ]
    if args.dry_run:
        print(json.dumps(cases, indent=2))
        return
    sources = ("experiments/run_main_experiment.py", "experiments/kgrec_baseline.py", "experiments/track_policies.py",
               "kgrec/track_model.py", "tests/verify_track_runs.py")
    inputs = {"features": sha256(FEATURES), "calibration": sha256(CALIBRATION), "upstream": COMMIT,
              "source": {name: sha256(Path(name)) for name in sources}}
    manifest = {"inputs": inputs, "cases": cases}
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        if read_json(manifest_path) != manifest:
            parser.error("Saved manifest differs from this design or input/source revision. Use a new output directory.")
    else:
        write_json(manifest_path, manifest)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    if not args.summary_only:
        for case in cases:
            if not args.core_only or case["catalog"] <= 500:
                run_case(root, case, inputs, env)
    summarize(root, cases, inputs)
    print(f"{sum(completed(root / case['id'], case, inputs) for case in cases)}/{len(cases)} complete in {root}")


if __name__ == "__main__":
    main()
