"""Run the three-policy KGRec track baseline at a chosen feedback rate."""

import argparse
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from scipy.special import expit

from experiments.deezer_baseline import COMMIT, POLICIES
from experiments.track_policies import ContextualEnvironment, eligible_mask, make_policy, verify_upstream
from kgrec.track_model import ALPHA, CALIBRATION, FEATURES, TARGET, load_features, track_coefficients


SLOTS = 12
VISIBLE = 3
LABEL_COUNTS = (
    "realized_reward", "eligible_positive_labels", "eligible_zero_labels", "unexposed_slots", "imputed_labels",
    "observed_positive_labels", "observed_zero_labels", "missing_positive_labels", "missing_zero_labels",
)


def sample_catalog(eligible, size, seed, nested=False):
    rng = np.random.default_rng(seed)
    if not nested:
        return rng.choice(eligible, size, replace=False)
    first = rng.choice(eligible, 100, replace=False)
    remaining = rng.permutation(np.setdiff1d(eligible, first))
    return np.concatenate((first, remaining))[:size]


@contextmanager
def legacy_rng(stream):
    """Give a pinned upstream call its own NumPy RandomState stream."""
    saved = np.random.get_state()
    np.random.set_state(stream.get_state())
    try:
        yield
    finally:
        stream.set_state(np.random.get_state())
        np.random.set_state(saved)


def validate_recommendations(recos, batch_size, catalog_size):
    if (recos.shape != (batch_size, SLOTS) or not np.issubdtype(recos.dtype, np.integer)
            or (recos < 0).any() or (recos >= catalog_size).any()
            or (np.diff(np.sort(recos, axis=1), axis=1) == 0).any()):
        raise ValueError("Every recommendation must contain 12 distinct catalog arms")


def regret(oracle_reward, realized_reward):
    return oracle_reward - realized_reward


def feedback_masks(rewards, feedback_rate, rng):
    if not 0 <= feedback_rate <= 1:
        raise ValueError("Feedback rate must be finite and in [0, 1]")
    eligible = eligible_mask(rewards, VISIBLE)
    # Draw for every slot so the stream does not depend on the eligibility prefix.
    observed = eligible & (rng.random(rewards.shape) < feedback_rate)
    return eligible, observed


def simulate(environment, policies, schedule, outcome_seeds, policy_rng, catalog_size, feedback_rate, feedback_rng):
    outcome_rng = {name: np.random.RandomState(seed) for name, seed in outcome_seeds.items()}
    rounds = []
    for round_number, users in enumerate(schedule, 1):
        oracle = float(environment.th_rewards[users].sum())
        if not 0 <= oracle <= len(users):
            raise ValueError("Oracle total outside the carousel reward bounds")
        row = {"round": round_number, "oracle_expected_reward": oracle, "policies": {}}
        for name, policy in policies.items():
            with legacy_rng(policy_rng[name]):
                recos = policy.recommend_to_users_batch(users, SLOTS, VISIBLE)
            validate_recommendations(recos, len(users), catalog_size)
            with legacy_rng(outcome_rng[name]):
                rewards = environment.simulate_batch_users_reward(users, recos)
            if not np.isin(rewards, [0, 1]).all() or (rewards.sum(axis=1) > 1).any():
                raise ValueError("Each session may realize at most one click")
            eligible, observed = feedback_masks(rewards, feedback_rate, feedback_rng[name])
            if name != "random":
                # Pass only observed outcomes. -1 marks every hidden or unseen slot.
                labels = np.where(observed, rewards, -1)
                with legacy_rng(policy_rng[name]):
                    policy.update_policy(users, recos, labels, VISIBLE, observed=observed)

            clicks = int(rewards.sum())
            eligible_total = int(eligible.sum())
            observed_positives = int(rewards[observed].sum())
            observed_zeros = int(observed.sum()) - observed_positives
            row["policies"][name] = {
                "realized_reward": clicks,
                "regret_increment": regret(oracle, clicks),
                "eligible_positive_labels": clicks,
                "eligible_zero_labels": eligible_total - clicks,
                "unexposed_slots": rewards.size - eligible_total,
                "imputed_labels": 0,
                "observed_positive_labels": observed_positives,
                "observed_zero_labels": observed_zeros,
                "missing_positive_labels": clicks - observed_positives,
                "missing_zero_labels": eligible_total - clicks - observed_zeros,
                "recommendations_sha256": hashlib.sha256(recos.tobytes()).hexdigest(),
            }
            if name == "random":
                row["random_carousel_expected_reward"] = float(environment.compute_theoretical_rewards(users, recos).sum())
        linear = policies["ts-lin-pessimistic"]
        if not np.isfinite(linear.m).all() or not np.isfinite(linear.q).all() or (linear.q <= 0).any():
            raise ValueError("Linear TS returned invalid posterior parameters")
        rounds.append(row)
    return rounds


def plot_regret(curves, config, path):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    for name, values in curves.items():
        ax.plot(np.arange(1, len(values) + 1), values, marker="o" if len(values) <= 5 else None,
                label=POLICIES[name])
    fig.suptitle("KGRec track recommendation baseline")
    ax.set_title(f"{config['catalog_size']} tracks · {config['users_per_round']} draws per round · "
                 f"seed {config['seed']} · q = {config['feedback_observation_probability']}", loc="left", fontsize=9)
    ax.set(xlabel="Round", ylabel="Cumulative regret")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_baseline(args):
    start = perf_counter()
    verify_upstream()
    features = load_features(args.features)
    calibration = json.loads(args.calibration.read_text())
    feature_sha = hashlib.sha256(args.features.read_bytes()).hexdigest()
    contexts = features["user_context"]
    segments = features["user_segment"]
    eligible = np.flatnonzero(features["usable_tracks"])
    if (feature_sha != calibration["features_sha256"] or calibration["alpha"] != float(ALPHA)
            or calibration["calibration_pairs"] != len(contexts) * len(eligible)
            or abs(calibration["achieved_mean_probability"] - TARGET) >= .001):
        raise ValueError("Calibration must match the full eligible feature pool and agreed targets")
    if not SLOTS <= args.catalog_size <= len(eligible):
        raise ValueError("Catalog size must be between 12 and the size of the eligible pool")

    stream_names = ["catalog", "users"]
    stream_names += [f"{kind}/{name}" for kind in ("policy", "outcomes") for name in POLICIES]
    # Append children to keep the eight Milestone 2 seeds in their original order.
    stream_names += [f"feedback/{name}" for name in POLICIES]
    streams = np.random.SeedSequence(args.seed).spawn(len(stream_names))
    seeds = {name: int(stream.generate_state(1)[0]) for name, stream in zip(stream_names, streams)}
    nested = getattr(args, "nested_catalog", False)
    catalog = sample_catalog(eligible, args.catalog_size, seeds["catalog"], nested)
    schedule = np.random.default_rng(seeds["users"]).integers(len(contexts), size=(args.rounds, args.users_per_round))

    coefficients = track_coefficients(features["track_features"][catalog], calibration["intercept"])
    probabilities = expit(contexts.dot(coefficients.T))
    if not np.all(np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("Invalid catalog response probabilities")
    environment = ContextualEnvironment(contexts, coefficients, segments, SLOTS)
    top = np.sort(probabilities, axis=1)[:, -SLOTS:]
    np.testing.assert_allclose(environment.th_rewards, 1 - np.prod(1 - top, axis=1), atol=1e-12, rtol=0)

    # Set each policy's legacy stream before constructing its initial state.
    policy_rng = {name: np.random.RandomState(seeds[f"policy/{name}"]) for name in POLICIES}
    policies = {}
    for name in POLICIES:
        with legacy_rng(policy_rng[name]):
            policies[name] = make_policy(name, contexts, segments, len(catalog))
    rounds = simulate(environment, policies, schedule, {name: seeds[f"outcomes/{name}"] for name in POLICIES},
                      policy_rng, len(catalog), args.feedback_rate,
                      {name: np.random.default_rng(seeds[f"feedback/{name}"]) for name in POLICIES})

    curves = {}
    summary = {}
    for name in POLICIES:
        increments = np.array([row["policies"][name]["regret_increment"] for row in rounds])
        curves[name] = np.cumsum(increments).tolist()
        np.testing.assert_allclose(curves[name][-1], increments.sum(), atol=1e-10)
        summary[name] = {"final_cumulative_regret": curves[name][-1]}
        for field in LABEL_COUNTS:
            summary[name][field] = sum(row["policies"][name][field] for row in rounds)
        stats = summary[name]
        observed = [stats[f"observed_{label}_labels"] for label in ("positive", "zero")]
        eligible = [stats[f"eligible_{label}_labels"] for label in ("positive", "zero")]
        stats["achieved_observation_rate"] = sum(observed) / sum(eligible)
        for label, count, total in zip(("positive", "zero"), observed, eligible):
            stats[f"{label}_retention_rate"] = count / total if total else None
    sessions = schedule.size
    summary["environment"] = {
        "catalog_mean_pair_probability": float(probabilities.mean()),
        "mean_oracle_expected_reward_per_session": sum(r["oracle_expected_reward"] for r in rounds) / sessions,
        "mean_random_carousel_expected_reward_per_session": sum(r["random_carousel_expected_reward"] for r in rounds) / sessions,
        "repeated_draws_beyond_first_per_round_total": sum(len(users) - len(np.unique(users)) for users in schedule),
        "elapsed_seconds_before_writing": perf_counter() - start,
    }

    args.output.mkdir(parents=True, exist_ok=False)
    schedule_path = args.output / "user_schedule.npy"
    np.save(schedule_path, schedule)
    config = {
        "upstream_commit": COMMIT,
        "features_sha256": feature_sha,
        "calibration": str(args.calibration),
        "calibration_sha256": hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
        "seed": args.seed,
        "rng_seeds": seeds,
        "catalog_size": args.catalog_size,
        "catalog_sampling": "nested-legacy100-v1" if nested else "direct",
        "catalog_track_ids": features["track_ids"][catalog].tolist(),
        "catalog_feature_rows": catalog.tolist(),
        "user_pool_size": len(contexts),
        "users_per_round": args.users_per_round,
        "rounds": args.rounds,
        "user_sampling": "uniform, with replacement, feature row indices",
        "user_schedule_sha256": hashlib.sha256(schedule_path.read_bytes()).hexdigest(),
        "carousel_slots": SLOTS,
        "initially_visible_slots": VISIBLE,
        "feedback_observation_probability": args.feedback_rate,
        "feedback_observation": "independent session-slot uniform draws intersected with eligibility",
        "feedback_eligibility": "through first success, or first three slots on no click",
        "policies": {"random": {}, "ts-seg-pessimistic": {"alpha_zero": 1, "beta_zero": 99, "cascade": True},
                     "ts-lin-pessimistic": {"bias": -5.0, "lambda": 1, "alpha": 1, "maxiter": 15, "cascade": True}},
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "packages": {name: version(name) for name in ("numpy", "scipy", "matplotlib")},
                    "threads": {key: os.environ.get(key) for key in
                                ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")}},
    }
    for filename, data in (("config.json", config), ("per_round.json", rounds),
                           ("cumulative_regret.json", curves), ("summary.json", summary)):
        (args.output / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    plot_regret(curves, config, args.output / "cumulative_regret.png")
    for name in POLICIES:
        print(f"{POLICIES[name]}: {summary[name]['final_cumulative_regret']:.6f}")
    print(f"Saved {args.rounds} rounds to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--calibration", type=Path, default=CALIBRATION)
    parser.add_argument("--catalog-size", type=int, default=100)
    parser.add_argument("--nested-catalog", action="store_true")
    parser.add_argument("--record-peak-rss", action="store_true")
    parser.add_argument("--users-per-round", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seed", type=int, default=453)
    parser.add_argument("--feedback-rate", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.users_per_round < 1 or args.rounds < 1 or args.seed < 0:
        parser.error("Require positive batch size and rounds, and a nonnegative seed")
    if not 0 <= args.feedback_rate <= 1:
        parser.error("--feedback-rate must be finite and in [0, 1]")
    if args.output.exists():
        parser.error(f"Run directory already exists at {args.output}")
    run_baseline(args)
    if args.record_peak_rss and platform.system() in ("Darwin", "Linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"peak_rss_bytes={peak if platform.system() == 'Darwin' else peak * 1024}")
