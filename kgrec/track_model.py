"""Calibrate the synthetic KGRec track environment on the full eligible pool."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit


FEATURES = Path("results/kgrec/prepared/features.npz")
CALIBRATION = Path("results/kgrec/track-calibration.json")
TARGET = 0.10
ALPHA = np.log(4) / 0.5
CHUNK_ROWS = 128
HOLDOUT_SEED = 453


def load_features(path):
    with np.load(path, allow_pickle=False) as data:
        features = dict(data)
    x = features["user_context"]
    v = features["track_features"]
    segments = features["user_segment"]
    eligible = features["usable_tracks"]
    if x.ndim != 2 or v.ndim != 2 or x.shape[1] != v.shape[1] + 1:
        raise ValueError("User contexts must have one more column than track vectors")
    if not np.isfinite(x).all() or not np.isfinite(v).all() or not np.all(x[:, -1] == 1):
        raise ValueError("Features must be finite and user intercepts must be one")

    user_norms = np.linalg.norm(x[:, :-1], axis=1)
    track_norms = np.linalg.norm(v, axis=1)
    if not np.all((user_norms == 0) | np.isclose(user_norms, 1, rtol=0, atol=1e-12)):
        raise ValueError("User taste vectors must be zero or unit norm")
    if (eligible.dtype != bool or not np.array_equal(eligible, track_norms > 0)
            or not np.allclose(track_norms[eligible], 1, rtol=0, atol=1e-12)):
        raise ValueError("Eligible track rows must be precisely the unit-norm rows")
    if (segments.shape != (len(x),) or not np.issubdtype(segments.dtype, np.integer)
            or not np.array_equal(np.unique(segments), np.arange(len(np.unique(segments))))):
        raise ValueError("Segments must be contiguous zero-based integer labels")
    for name, size in (("user_ids", len(x)), ("track_ids", len(v))):
        ids = features[name]
        if ids.shape != (size,) or np.unique(ids).size != size or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"Invalid or duplicate {name}")
    return features


def track_coefficients(v, intercept):
    return np.column_stack((ALPHA * v, np.full(len(v), intercept)))


def fit_intercept(similarity):
    lo, hi = -20.0, 20.0
    # Evaluate the whole pool at every step with a bounded sigmoid workspace.
    for _ in range(50):
        intercept = (lo + hi) / 2
        total = 0.0
        for start in range(0, len(similarity), CHUNK_ROWS):
            chunk = similarity[start:start + CHUNK_ROWS]
            total += expit(ALPHA * chunk + intercept).sum()
        mean = float(total / similarity.size)
        if abs(mean - TARGET) < 1e-10:
            return intercept, mean
        if mean < TARGET:
            lo = intercept
        else:
            hi = intercept
    raise RuntimeError("Bisection did not reach the synthetic calibration target")


def holdout_check(features):
    x = features["user_context"][:, :-1]
    v = features["track_features"]
    eligible = np.flatnonzero(features["usable_tracks"])
    profile, heldout = features["profile_pairs"], features["heldout_pairs"]
    splits_by_user = []
    for pairs in (profile, heldout):
        if (pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer)
                or (pairs < 0).any() or (pairs[:, 0] >= len(x)).any() or (pairs[:, 1] >= len(v)).any()):
            raise ValueError("Invalid positive interaction indices")
        counts = np.bincount(pairs[:, 0], minlength=len(x))
        tracks = pairs[np.argsort(pairs[:, 0], kind="stable"), 1]
        splits_by_user.append(np.split(tracks, np.cumsum(counts)[:-1]))
    rng = np.random.default_rng(HOLDOUT_SEED)
    comparisons = wins = ties = eligible_positives = compared_users = 0
    for taste, user_profile, user_holdout in zip(x, *splits_by_user):
        positive = user_holdout[features["usable_tracks"][user_holdout]]
        eligible_positives += len(positive)
        if not len(positive):
            continue
        known = np.concatenate((user_profile, user_holdout))
        unlabeled = np.setdiff1d(eligible, known)
        if not len(unlabeled):
            continue
        sampled = rng.choice(unlabeled, size=len(positive), replace=True)
        assert not np.isin(sampled, known).any()
        # Logistic scores preserve the ordering of cosine similarities.
        difference = np.sum((v[positive] - v[sampled]) * taste, axis=1)
        wins += int(np.count_nonzero(difference > 1e-12))
        ties += int(np.count_nonzero(np.abs(difference) <= 1e-12))
        comparisons += len(positive)
        compared_users += 1
    if not comparisons:
        raise ValueError("No held-out positives could be paired with eligible unlabeled tracks")
    return {
        "seed": HOLDOUT_SEED,
        "heldout_positives": len(heldout),
        "eligible_heldout_positives": eligible_positives,
        "compared_users": compared_users,
        "pairs": comparisons,
        "coverage": comparisons / len(heldout),
        "wins": wins,
        "ties": ties,
        "losses": comparisons - wins - ties,
        "win_rate_half_credit_for_ties": (wins + ties / 2) / comparisons,
    }


def calibrate(path):
    start_time = perf_counter()
    features = load_features(path)
    x = features["user_context"][:, :-1]
    eligible_tracks = features["track_features"][features["usable_tracks"]]
    # Keep one float64 buffer for exact quantiles, filled in user chunks.
    similarity = np.empty((len(x), len(eligible_tracks)))
    for start in range(0, len(x), CHUNK_ROWS):
        similarity[start:start + CHUNK_ROWS] = x[start:start + CHUNK_ROWS].dot(eligible_tracks.T)
    if not np.isfinite(similarity).all():
        raise ValueError("Non-finite user-track similarity")
    intercept, mean = fit_intercept(similarity)
    zero_count = int(similarity.size - np.count_nonzero(similarity))
    names = ("min", "p10", "median", "p90", "max")
    quantiles = np.quantile(similarity.ravel(), [0, .1, .5, .9, 1],
                            method="nearest", overwrite_input=True)
    probabilities = expit(ALPHA * quantiles + intercept)
    if not np.all(np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("Calibrated probabilities must be finite and in [0, 1]")
    report = {
        "method": "exact full eligible pool, chunked bisection",
        "features_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "chunk_users": CHUNK_ROWS,
        "quantile_method": "nearest observation",
        "users": len(x),
        "zero_taste_users": int((~x.any(axis=1)).sum()),
        "eligible_tracks": len(eligible_tracks),
        "excluded_zero_feature_tracks": len(features["track_ids"]) - len(eligible_tracks),
        "calibration_pairs": similarity.size,
        "alpha": float(ALPHA),
        "intercept": intercept,
        "odds_ratio_for_half_point": float(np.exp(ALPHA * .5)),
        "target_mean_probability": TARGET,
        "achieved_mean_probability": mean,
        "absolute_calibration_error": abs(mean - TARGET),
        "similarity_quantiles": dict(zip(names, quantiles.tolist())),
        "fraction_zero_similarity": zero_count / similarity.size,
        "probability_quantiles": dict(zip(names, probabilities.tolist())),
        "heldout_ranking": holdout_check(features),
        "elapsed_seconds": perf_counter() - start_time,
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--output", type=Path, default=CALIBRATION)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Calibration already exists at {args.output}")
    report = calibrate(args.features)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
    print(f"Calibrated {report['calibration_pairs']:,} pairs: mean {report['achieved_mean_probability']:.10f}, "
          f"intercept {report['intercept']:.10f}")
