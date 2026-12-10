import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from numpy.testing import assert_array_equal

from experiments.kgrec_baseline import feedback_masks, simulate
from experiments.track_policies import ContextualEnvironment, make_policy
from test_track_baseline import spy_on_fits


NAMES = ("random", "ts-seg-pessimistic", "ts-lin-pessimistic")


def streams(policies):
    return ({name: seed for seed, name in enumerate(policies, 1)},
            {name: np.random.RandomState(seed) for seed, name in enumerate(policies, 4)},
            {name: np.random.default_rng(seed) for seed, name in enumerate(policies, 7)})


class SparseFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.contexts = np.array([[.2, 1.], [.8, 1.]])
        self.segments = np.array([0, 1])
        self.policies = {name: make_policy(name, self.contexts, self.segments, 12) for name in NAMES}

    def test_feedback_rate_cli_rejects_nonfinite_and_out_of_range(self):
        for rate in ("-0.1", "1.1", "nan", "inf", "-inf"):
            with self.subTest(rate=rate):
                result = subprocess.run([sys.executable, "-m", "experiments.kgrec_baseline",
                                         f"--feedback-rate={rate}", "--output", "unused"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn("--feedback-rate must be finite and in [0, 1]", result.stderr)

    def test_six_prefixes_and_exact_boundaries(self):
        rewards = np.zeros((6, 12), dtype=int)
        rewards[np.arange(1, 6), [0, 1, 2, 4, 11]] = 1
        expected = np.arange(12) < np.array([3, 1, 2, 3, 5, 12])[:, None]
        for rate in (0., 1.):
            eligible, observed = feedback_masks(rewards, rate, np.random.default_rng(453))
            assert_array_equal(eligible, expected)
            assert_array_equal(observed, expected if rate == 1 else np.zeros_like(expected))
        # Hide every click while retaining each zero, even beyond the eligible prefix.
        rng = Mock()
        rng.random.return_value = np.where(rewards == 1, .7, .3)
        eligible, observed = feedback_masks(rewards, .5, rng)
        assert_array_equal(eligible, expected)
        assert_array_equal(observed, expected & (rewards == 0))
        rng.random.assert_called_once_with((6, 12))

    def test_sparse_update_inputs_and_hidden_click_regret_through_runner(self):
        rewards = np.zeros((3, 12), dtype=int)
        rewards[[0, 1], 4] = 1
        recos = np.tile(np.arange(12), (3, 1))
        draws = np.full(rewards.shape, .9)
        draws[0, [1, 3, 5]] = .1  # Hide slot-5 click. Raw draw for slot 6 is ineligible.
        draws[1, 4] = .1          # Retain slot-5 click and hide all four preceding zeros.
        draws[2, [1, 4]] = .1     # No click. Slot 5 is again ineligible.
        observed = np.zeros_like(rewards, dtype=bool)
        observed[0, [1, 3]] = observed[1, 4] = observed[2, 1] = True
        environment = SimpleNamespace(th_rewards=np.array([.8, .6]),
                                      simulate_batch_users_reward=Mock(return_value=rewards),
                                      compute_theoretical_rewards=Mock(return_value=np.full(3, .5)))
        segment, linear = (self.policies[name] for name in NAMES[1:])
        fits = spy_on_fits(linear)
        for policy in self.policies.values():
            policy.recommend_to_users_batch = Mock(return_value=recos)
            policy.update_policy = Mock(wraps=policy.update_policy)
        outcomes, sampling, feedback = streams(self.policies)
        feedback = {name: Mock() for name in feedback}
        for rng in feedback.values():
            rng.random.return_value = draws
        schedule = np.array([[0, 0, 1]])
        rows = simulate(environment, self.policies, schedule, outcomes, sampling, 12, .5, feedback)
        self.policies["random"].update_policy.assert_not_called()
        for policy in (segment, linear):
            args, kwargs = policy.update_policy.call_args
            self.assertEqual(len(args), 4)
            self.assertEqual(set(kwargs), {"observed"})
            assert_array_equal(args[0], schedule[0])
            assert_array_equal(args[1], recos)
            assert_array_equal(args[2], np.where(observed, rewards, -1))
            assert_array_equal(kwargs["observed"], observed)
        expected_displays = np.zeros((2, 12))
        expected_displays[0, [1, 3, 4]] = expected_displays[1, 1] = 1
        expected_success = np.zeros((2, 12))
        expected_success[0, 4] = 1
        assert_array_equal(segment.playlist_display, expected_displays)
        assert_array_equal(segment.playlist_success, expected_success)
        self.assertEqual(list(fits), [1, 3, 4])
        assert_array_equal(fits[1][0], self.contexts[[0, 1]])
        assert_array_equal(fits[1][1], [-1, -1])
        assert_array_equal(fits[3][1], [-1])
        assert_array_equal(fits[4][0], self.contexts[[0]])
        assert_array_equal(fits[4][1], [1])
        np.testing.assert_array_equal(linear.q[[0, 2, 5]], 1.)
        for stats in rows[0]["policies"].values():
            self.assertEqual(stats["realized_reward"], 2)
            self.assertEqual(stats["eligible_zero_labels"], 11)
            self.assertEqual(stats["observed_positive_labels"], 1)
            self.assertEqual(stats["observed_zero_labels"], 3)
            self.assertEqual(stats["missing_positive_labels"], 1)
            self.assertAlmostEqual(stats["regret_increment"], .2)

    def test_zero_rate_keeps_real_rewards_but_never_fits(self):
        segment, linear = (self.policies[name] for name in NAMES[1:])
        original_m, original_q = linear.m.copy(), linear.q.copy()
        for model in linear.models:
            model.fit = Mock(side_effect=AssertionError("No fit is allowed at q=0"))
        environment = ContextualEnvironment(self.contexts, np.zeros((12, 2)), self.segments, 12)
        outcomes, sampling, feedback = streams(self.policies)
        rows = simulate(environment, self.policies, np.array([[0, 0, 1], [0, 1, 1]]),
                        outcomes, sampling, 12, 0., feedback)
        assert_array_equal(segment.playlist_display, np.zeros_like(segment.playlist_display))
        assert_array_equal(segment.playlist_success, np.zeros_like(segment.playlist_success))
        assert_array_equal(linear.m, original_m)
        assert_array_equal(linear.q, original_q)
        for model in linear.models:
            model.fit.assert_not_called()
        for name in NAMES:
            self.assertGreater(sum(row["policies"][name]["realized_reward"] for row in rows), 0)
            for row in rows:
                stats = row["policies"][name]
                self.assertEqual(stats["observed_positive_labels"] + stats["observed_zero_labels"], 0)
                self.assertEqual(stats["missing_positive_labels"], stats["realized_reward"])
                self.assertEqual(stats["regret_increment"], row["oracle_expected_reward"] - stats["realized_reward"])

    def test_observation_frequency_by_label_and_independent_session_draws(self):
        rewards = np.zeros((20_000, 12), dtype=int)
        rewards[:10_000, -1] = 1
        for rate in (.1, .25, .5, 1.):
            eligible, observed = feedback_masks(rewards, rate, np.random.default_rng(453))
            counts = []
            for label in (1, 0):
                subset = eligible & (rewards == label)
                total = np.count_nonzero(subset)
                kept = np.count_nonzero(observed & subset)
                # Binomial tolerance: five standard deviations plus one count.
                self.assertLessEqual(abs(kept - total * rate), 5 * np.sqrt(total * rate * (1 - rate)) + 1)
                counts.append(f"{kept}/{total}")
            if rate < 1:
                self.assertGreater(len(np.unique(observed[10_000:], axis=0)), 1)
            print(f"q={rate}: observed positives {counts[0]}, zeros {counts[1]}")
