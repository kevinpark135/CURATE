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


def shuffle_initial_slots(recommendations, l_init):
    for row in recommendations:
        np.random.shuffle(row[:l_init])
    return recommendations


class TrackSegmentTS(TSSegmentPolicy):
    def recommend_to_users_batch(self, batch_users, n_recos=12, l_init=3):
        # Keep upstream sampling and top-k ranking. Zero disables its row shuffle.
        ranked = super().recommend_to_users_batch(batch_users, n_recos, l_init=0)
        return shuffle_initial_slots(ranked, l_init)

    def update_policy(self, user_ids, recos, rewards, l_init=3):
        counts = eligible_counts(rewards, l_init) if self.cascade_model else np.full(len(user_ids), recos.shape[1])
        for user, arms, labels, count in zip(user_ids, recos, rewards, counts):
            segment = self.user_segment[user]
            self.playlist_display[segment, arms[:count]] += 1
            self.playlist_success[segment, arms[:count]] += labels[:count]


class TrackLinearTS(LinearTSPolicy):
    def recommend_to_users_batch(self, batch_users, n_recos=12, l_init=3):
        ranked = super().recommend_to_users_batch(batch_users, n_recos, l_init=0)
        return shuffle_initial_slots(ranked, l_init)

    def update_policy(self, user_ids, recos, rewards, l_init=3):
        counts = eligible_counts(rewards, l_init) if self.cascade_model else np.full(len(user_ids), recos.shape[1])
        # Preserve upstream per-arm batch fits. Convert only the eligible labels.
        by_arm = {}
        for user, arms, labels, count in zip(user_ids, recos, rewards, counts):
            for arm, label in zip(arms[:count], labels[:count]):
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
