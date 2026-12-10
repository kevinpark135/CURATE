"""Independently check saved KGRec run artifacts and optional smoke repeat."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit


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
    assert set(curves) == {"random", "ts-seg-pessimistic", "ts-lin-pessimistic"}
    horizon, batch = config["rounds"], config["users_per_round"]
    assert schedule.shape == (horizon, batch)
    assert [row["round"] for row in diagnostics] == list(range(1, horizon + 1))
    assert (config["carousel_slots"], config["initially_visible_slots"],
            config["feedback_observation_probability"]) == (12, 3, 1)

    with np.load(feature_path, allow_pickle=False) as features:
        eligible = np.flatnonzero(features["usable_tracks"])
        catalog = np.array(config["catalog_feature_rows"])
        assert len(np.unique(catalog)) == config["catalog_size"]
        assert np.isin(catalog, eligible).all()
        seeds = config["rng_seeds"]
        assert len(seeds) == len(set(seeds.values())) == 8
        assert_array_equal(catalog, np.random.default_rng(seeds["catalog"]).choice(eligible, len(catalog), replace=False))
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
            assert row["eligible_positive_labels"] == row["realized_reward"]
            assert row["imputed_labels"] == 0
            assert row["eligible_zero_labels"] >= 0 and row["unexposed_slots"] >= 0
            assert sum(row[key] for key in ("eligible_positive_labels", "eligible_zero_labels", "unexposed_slots")) == 12 * batch
        for field in ("realized_reward", "eligible_positive_labels", "eligible_zero_labels", "unexposed_slots", "imputed_labels"):
            assert summary[name][field] == sum(row[field] for row in rows)
        print(f"PASS {path.name} {name}: {horizon} rounds, {np.count_nonzero(increments < 0)} negative increments, "
              f"final regret {curve[-1]:.6f}")
    assert (path / "cumulative_regret.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    print(f"PASS {path.name} catalog, schedule, limited-catalog oracle and label totals; {repeats} repeated draws")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--repeat", type=Path)
    parser.add_argument("--features", type=Path, default=Path("results/kgrec/prepared/features.npz"))
    args = parser.parse_args()
    verify_run(args.run, args.features)
    if args.repeat:
        verify_run(args.repeat, args.features)
        for name in ("config.json", "user_schedule.npy", "per_round.json", "cumulative_regret.json", "cumulative_regret.png"):
            assert (args.run / name).read_bytes() == (args.repeat / name).read_bytes(), name
        print("PASS smoke repeat: settings, schedule, diagnostics, curves and plot are byte-identical")
