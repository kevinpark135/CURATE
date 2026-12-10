"""Minimal track-only fixes to the pinned Deezer TS policies."""

from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.deezer_baseline import COMMIT


SOURCE = Path(__file__).resolve().parents[1] / "vendor/carousel_bandits"
sys.path.insert(0, str(SOURCE))
from environment import ContextualEnvironment
from policies import LinearTSPolicy, RandomPolicy, TSSegmentPolicy


def verify_upstream():
    commit = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT:
        raise ValueError(f"Expected Deezer commit {COMMIT}, found {commit}")
    subprocess.run(["git", "-C", str(SOURCE), "diff", "--exit-code", "HEAD", "--",
                    "environment.py", "policies.py", "online_logistic_regression.py", "main.py"], check=True)


def eligible_counts(rewards, l_init):
    # Rewards are binary. A no-click row supplies the initial slots only.
    return np.where(rewards.any(axis=1), rewards.argmax(axis=1) + 1, l_init)


def eligible_mask(rewards, l_init):
    return np.arange(rewards.shape[1]) < eligible_counts(rewards, l_init)[:, None]


def shuffle_initial_slots(recommendations, l_init):
    for row in recommendations:
        np.random.shuffle(row[:l_init])
    return recommendations


class TrackSegmentTS(TSSegmentPolicy):
    def recommend_to_users_batch(self, batch_users, n_recos=12, l_init=3):
        # Keep upstream sampling and top-k ranking. Zero disables its row shuffle.
        ranked = super().recommend_to_users_batch(batch_users, n_recos, l_init=0)
        return shuffle_initial_slots(ranked, l_init)

    def update_policy(self, user_ids, recos, rewards, l_init=3, *, observed=None):
        if observed is None:
            observed = eligible_mask(rewards, l_init) if self.cascade_model else np.ones_like(rewards, dtype=bool)
        for user, arms, labels, keep in zip(user_ids, recos, rewards, observed):
            segment = self.user_segment[user]
            self.playlist_display[segment, arms[keep]] += 1
            self.playlist_success[segment, arms[keep]] += labels[keep]


class TrackLinearTS(LinearTSPolicy):
    def recommend_to_users_batch(self, batch_users, n_recos=12, l_init=3):
        ranked = super().recommend_to_users_batch(batch_users, n_recos, l_init=0)
        return shuffle_initial_slots(ranked, l_init)

    def update_policy(self, user_ids, recos, rewards, l_init=3, *, observed=None):
        if observed is None:
            observed = eligible_mask(rewards, l_init) if self.cascade_model else np.ones_like(rewards, dtype=bool)
        # Preserve upstream per-arm batch fits and the original row/slot order.
        by_arm = {}
        for user, arms, labels, keep in zip(user_ids, recos, rewards, observed):
            for arm, label in zip(arms[keep], labels[keep]):
                contexts, signed_labels = by_arm.setdefault(arm, ([], []))
                contexts.append(self.user_features[user])
                signed_labels.append(2 * int(label) - 1)
        for arm, (contexts, signed_labels) in by_arm.items():
            self.models[arm].fit(np.array(contexts), np.array(signed_labels))
            self.m[arm] = self.models[arm].m
            self.q[arm] = self.models[arm].q


def make_policy(name, user_context, user_segment, n_tracks):
    if name == "random":
        return RandomPolicy(n_tracks)
    if name == "ts-seg-pessimistic":
        return TrackSegmentTS(user_segment, n_tracks, alpha_zero=1, beta_zero=99, cascade_model=True)
    if name == "ts-lin-pessimistic":
        return TrackLinearTS(user_context, n_tracks, bias=-5.0, cascade_model=True)
    raise ValueError(f"Unknown policy {name}")
