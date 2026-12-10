"""Run Deezer's unmodified playlist experiment with a recorded NumPy seed."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys


COMMIT = "d98ff3b7dd1e19e102f52de147e53ae6339b9f5a"
POLICIES = {
    "random": "Random",
    "ts-seg-pessimistic": "Segment TS (Pessimistic)",
    "ts-lin-pessimistic": "Linear TS (Pessimistic)",
}
FULL_USER_MD5 = "d90db984400bca94c2b74566e4625a63"
PLAYLIST_MD5 = "5b8f1e07a91186e5d7e9546f9fd4bb66"


def file_md5(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_plot(curves, config, plot_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    for policy, label in POLICIES.items():
        values = curves[policy]
        ax.plot(range(1, len(values) + 1), values, label=label)
    fig.suptitle("Deezer playlist simulation")
    ax.set_title(f"{config['user_profiles']:,} user profiles · "
                 f"{config['upstream_args']['n_users_per_round']:,} draws per round · seed {config['seed']}",
                 loc="left", fontsize=9)
    ax.set(xlabel="Round", ylabel="Cumulative regret")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    ax.yaxis.set_major_formatter("{x:,.0f}")
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)


def run_baseline(args):
    # Limit BLAS threads before importing NumPy or SciPy.
    thread_env = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")
    for name in thread_env:
        os.environ[name] = "1"
    output = args.output.resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))

    import numpy as np

    source = args.deezer_dir.resolve()
    users_file = "user_features.csv" if args.user_pool == "full" else "user_features_small.csv"
    users = source / "data" / users_file
    playlists = source / "data" / "playlist_features.csv"
    main = source / "main.py"
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT:
        raise ValueError(f"Expected Deezer commit {COMMIT}, found {commit}")
    subprocess.run(
        ["git", "-C", str(source), "diff", "--exit-code", "HEAD", "--", "main.py",
         "environment.py", "policies.py", "online_logistic_regression.py", "data"],
        check=True,
    )
    if not users.is_file():
        raise FileNotFoundError(f"{users} is missing. See README.md for the Zenodo dataset.")
    user_md5 = file_md5(users)
    playlist_md5 = file_md5(playlists)
    if playlist_md5 != PLAYLIST_MD5 or (args.user_pool == "full" and user_md5 != FULL_USER_MD5):
        raise ValueError("Deezer input checksum differs from the Zenodo release")

    output.mkdir(parents=True, exist_ok=False)
    result_file = output / "cumulative_regret.json"
    config = {
        "upstream_commit": commit,
        "seed": args.seed,
        "user_pool": args.user_pool,
        "user_csv": {"filename": users.name, "md5": user_md5},
        "playlist_csv": {"filename": playlists.name, "md5": playlist_md5},
        "upstream_args": {
            "policies": ",".join(POLICIES), "n_recos": 12, "l_init": 3,
            "n_users_per_round": args.users_per_round, "n_rounds": args.rounds, "print_every": 10,
        },
        "runtime": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "matplotlib")},
            "threads": {name: os.environ[name] for name in thread_env},
        },
    }
    config_path = output / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    upstream_args = dict(config["upstream_args"], users_path=users, playlists_path=playlists,
                         output_path=result_file)
    sys.argv = [str(main)]
    for key, value in upstream_args.items():
        sys.argv.extend([f"--{key}", str(value)])
    sys.path.insert(0, str(source))
    sys.dont_write_bytecode = True
    np.random.seed(args.seed)
    state = runpy.run_path(str(main), run_name="__main__")

    curves = json.loads(result_file.read_text())
    if curves.keys() != POLICIES.keys():
        raise ValueError("Output policies differ from the requested policies")
    optimal = state["overall_optimal_reward"]
    observed = state["overall_rewards"]
    if not np.all((0 <= optimal) & (optimal <= args.users_per_round)):
        raise ValueError("Oracle reward is outside the carousel's per-round bounds")
    if not np.all((0 <= observed) & (observed <= args.users_per_round) & (observed == np.rint(observed))):
        raise ValueError("Observed rewards violate the at-most-one-click carousel rule")

    for i, (policy, label) in enumerate(POLICIES.items()):
        values = np.asarray(curves[policy])
        if values.shape != (args.rounds,) or not np.isfinite(values).all():
            raise ValueError(f"{policy} must have one finite cumulative regret per round")
        np.testing.assert_allclose(np.diff(values, prepend=0), optimal - observed[i], atol=1e-8)
        print(f"{label}: {values[-1]:,.3f}")

    config["user_profiles"] = state["n_users"]
    config["playlists"] = state["n_playlists"]
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    save_plot(curves, config, output / "cumulative_regret.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deezer-dir", type=Path, default=Path("vendor/carousel_bandits"))
    parser.add_argument("--user-pool", choices=("small", "full"), required=True)
    parser.add_argument("--users-per-round", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seed", type=int, default=453)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.users_per_round < 1 or not 0 <= args.seed < 2**32:
        parser.error("rounds and users-per-round must be positive; seed must be in [0, 2**32)")
    run_baseline(args)
