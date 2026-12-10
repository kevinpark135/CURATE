"""Independently check saved KGRec run artifacts and optional smoke repeat."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit


POLICIES = ("random", "ts-seg-pessimistic", "ts-lin-pessimistic")
LABELS = ("positive", "zero")
LEGACY_COUNTS = ("realized_reward", "eligible_positive_labels", "eligible_zero_labels", "unexposed_slots", "imputed_labels")


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_run(path, feature_path):
    config = read_json(path / "config.json")
    summary = read_json(path / "summary.json")
    diagnostics = read_json(path / "per_round.json")
    curves = read_json(path / "cumulative_regret.json")
    schedule = np.load(path / "user_schedule.npy", allow_pickle=False)
    calibration_path = Path(config["calibration"])
    calibration = read_json(calibration_path)
    assert config["calibration_sha256"] == sha256(calibration_path)
    assert config["features_sha256"] == sha256(feature_path)
    assert config["user_schedule_sha256"] == sha256(path / "user_schedule.npy")
    assert set(curves) == set(POLICIES)
    horizon, batch = config["rounds"], config["users_per_round"]
    assert schedule.shape == (horizon, batch)
    assert [row["round"] for row in diagnostics] == list(range(1, horizon + 1))
    assert (config["carousel_slots"], config["initially_visible_slots"]) == (12, 3)
    rate = config["feedback_observation_probability"]
    assert 0 <= rate <= 1
    has_mask = "feedback_observation" in config
    assert has_mask or rate == 1
    count_fields = LEGACY_COUNTS
    if has_mask:
        count_fields += tuple(f"{kind}_{label}_labels" for kind in ("observed", "missing") for label in LABELS)

    with np.load(feature_path, allow_pickle=False) as features:
        eligible = np.flatnonzero(features["usable_tracks"])
        catalog = np.array(config["catalog_feature_rows"])
        assert len(np.unique(catalog)) == config["catalog_size"]
        assert np.isin(catalog, eligible).all()
        seeds = config["rng_seeds"]
        kinds = ("policy", "outcomes", "feedback") if has_mask else ("policy", "outcomes")
        names = ["catalog", "users"] + [f"{kind}/{name}" for kind in kinds for name in POLICIES]
        children = np.random.SeedSequence(config["seed"]).spawn(len(names))
        assert seeds == {name: int(child.generate_state(1)[0]) for name, child in zip(names, children)}
        assert len(set(seeds.values())) == len(names)
        rng = np.random.default_rng(seeds["catalog"])
        method = config.get("catalog_sampling", "direct")
        if method == "nested-legacy100-v1":
            first = rng.choice(eligible, 100, replace=False)
            expected = np.concatenate((first, rng.permutation(np.setdiff1d(eligible, first))))[:len(catalog)]
        else:
            assert method == "direct"
            expected = rng.choice(eligible, len(catalog), replace=False)
        assert_array_equal(catalog, expected)
        assert_array_equal(features["track_ids"][catalog], config["catalog_track_ids"])
        x = features["user_context"][:, :-1]
        assert_array_equal(schedule, np.random.default_rng(seeds["users"]).integers(len(x), size=(horizon, batch)))
        logits = calibration["alpha"] * x.dot(features["track_features"][catalog].T) + calibration["intercept"]
        probabilities = expit(logits)

    oracle = np.array([row["oracle_expected_reward"] for row in diagnostics])
    max_expected = 1 - np.prod(1 - np.sort(probabilities, axis=1)[:, -12:], axis=1)
    assert_allclose(oracle, max_expected[schedule].sum(axis=1), rtol=0, atol=1e-12)
    random_expected = np.array([row["random_carousel_expected_reward"] for row in diagnostics])
    assert ((0 <= random_expected) & (random_expected <= oracle + 1e-12)).all()
    environment = summary["environment"]
    assert_allclose(environment["catalog_mean_pair_probability"], probabilities.mean(), rtol=0, atol=1e-12)
    assert_allclose(environment["mean_oracle_expected_reward_per_session"], oracle.sum() / schedule.size)
    assert_allclose(environment["mean_random_carousel_expected_reward_per_session"], random_expected.sum() / schedule.size)
    repeats = sum(batch - len(np.unique(row)) for row in schedule)
    assert environment["repeated_draws_beyond_first_per_round_total"] == repeats

    for name, curve in curves.items():
        rows = [row["policies"][name] for row in diagnostics]
        increments = np.array([row["regret_increment"] for row in rows])
        rewards = np.array([row["realized_reward"] for row in rows])
        assert np.issubdtype(rewards.dtype, np.integer) and ((0 <= rewards) & (rewards <= batch)).all()
        assert np.isfinite(curve).all()
        assert_allclose(increments, oracle - rewards, rtol=0, atol=1e-12)
        assert_allclose(curve, (oracle - rewards).cumsum(), rtol=0, atol=1e-12)
        assert_allclose(summary[name]["final_cumulative_regret"], curve[-1])
        for row in rows:
            assert all(type(row[key]) is int and row[key] >= 0 for key in count_fields)
            assert row["eligible_positive_labels"] == row["realized_reward"]
            assert row["imputed_labels"] == 0
            assert row["eligible_zero_labels"] >= 0 and row["unexposed_slots"] >= 0
            assert sum(row[key] for key in ("eligible_positive_labels", "eligible_zero_labels", "unexposed_slots")) == 12 * batch
            if has_mask:
                digest = row["recommendations_sha256"]
                assert len(digest) == 64 and int(digest, 16) >= 0
                for label in LABELS:
                    observed, missing, eligible = (row[f"{kind}_{label}_labels"] for kind in ("observed", "missing", "eligible"))
                    assert observed + missing == eligible
                    assert rate != 0 or observed == 0
                    assert rate != 1 or missing == 0
        for field in count_fields:
            assert summary[name][field] == sum(row[field] for row in rows)
        if has_mask:
            counts = summary[name]
            totals = [counts[f"eligible_{label}_labels"] for label in LABELS]
            observed = [counts[f"observed_{label}_labels"] for label in LABELS]
            assert counts["achieved_observation_rate"] == sum(observed) / sum(totals)
            for label, kept, total in zip(LABELS, observed, totals):
                assert counts[f"{label}_retention_rate"] == (kept / total if total else None)
        print(f"PASS {path.name} {name}: {horizon} rounds, {np.count_nonzero(increments < 0)} negative increments, "
              f"final regret {curve[-1]:.6f}")
    assert (path / "cumulative_regret.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    print(f"PASS {path.name} catalog, schedule, limited-catalog oracle and label totals; {repeats} repeated draws")


def compare_runs(path, reference, complete=False):
    config, other = (read_json(folder / "config.json") for folder in (path, reference))
    common_keys = ("seed", "catalog_track_ids", "catalog_feature_rows", "user_schedule_sha256", "calibration_sha256",
                   "features_sha256", "upstream_commit", "carousel_slots", "initially_visible_slots", "policies")
    assert all(config[key] == other[key] for key in common_keys)
    assert all(config["rng_seeds"][key] == value for key, value in other["rng_seeds"].items())
    assert (path / "user_schedule.npy").read_bytes() == (reference / "user_schedule.npy").read_bytes()
    rows, other_rows = (read_json(folder / "per_round.json") for folder in (path, reference))
    curves, other_curves = (read_json(folder / "cumulative_regret.json") for folder in (path, reference))
    assert len(rows) == len(other_rows)
    names = POLICIES if complete else ("random",)
    if complete:
        assert config["feedback_observation_probability"] == other["feedback_observation_probability"] == 1
    for name in names:
        assert curves[name] == other_curves[name]
    for row, previous in zip(rows, other_rows):
        for key in ("round", "oracle_expected_reward", "random_carousel_expected_reward"):
            assert row[key] == previous[key]
        for name in names:
            current, saved = row["policies"][name], previous["policies"][name]
            fields = LEGACY_COUNTS + ("regret_increment",)
            if "recommendations_sha256" in saved:
                fields += ("recommendations_sha256",)
            assert all(current[field] == saved[field] for field in fields)
    comparison = "all three policies match saved q=1 exactly" if complete else "Random recommendations, rewards and regret match exactly"
    print(f"PASS {path.name} vs {reference.name}: shared catalog, schedule, oracle and seeds; {comparison}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--repeat", type=Path)
    parser.add_argument("--reference", type=Path, help="Previously saved complete-feedback run to match exactly")
    parser.add_argument("--compare", type=Path, action="append", default=[], help="Run with the same catalog and schedule")
    parser.add_argument("--features", type=Path, default=Path("results/kgrec/prepared/features.npz"))
    args = parser.parse_args()
    verify_run(args.run, args.features)
    if args.reference:
        verify_run(args.reference, args.features)
        compare_runs(args.run, args.reference, complete=True)
    for comparison in args.compare:
        verify_run(comparison, args.features)
        compare_runs(args.run, comparison)
    if args.repeat:
        verify_run(args.repeat, args.features)
        config, repeated_config = (read_json(folder / "config.json") for folder in (args.run, args.repeat))
        assert {key: value for key, value in config.items() if key not in ("runtime", "calibration")} == {
            key: value for key, value in repeated_config.items() if key not in ("runtime", "calibration")}
        summary, repeated_summary = (read_json(folder / "summary.json") for folder in (args.run, args.repeat))
        for record in (summary, repeated_summary):
            record["environment"].pop("elapsed_seconds_before_writing")
        assert summary == repeated_summary
        for name in ("user_schedule.npy", "per_round.json", "cumulative_regret.json", "cumulative_regret.png"):
            assert (args.run / name).read_bytes() == (args.repeat / name).read_bytes(), name
        print("PASS smoke repeat: seeds, settings, numeric outputs, schedule and plot match exactly")
