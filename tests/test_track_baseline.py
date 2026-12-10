import json
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit, logit

from experiments.kgrec_baseline import legacy_rng, regret, validate_recommendations
from experiments.track_policies import (ContextualEnvironment, LinearTSPolicy, RandomPolicy,
                                        TrackLinearTS, TrackSegmentTS, TSSegmentPolicy,
                                        make_policy, verify_upstream)
from kgrec.track_model import ALPHA, CALIBRATION, FEATURES, load_features, holdout_check, track_coefficients


def spy_on_fits(policy):
    calls = {}

    def capture(arm):
        def fit(contexts, labels):
            # Each arm is fitted once per batch, even when a user is drawn twice.
            if arm in calls:
                raise AssertionError("Expected a single fit per arm per batch")
            calls[arm] = (contexts.copy(), labels.copy())
        return fit

    for arm, model in enumerate(policy.models):
        model.fit = capture(arm)
    return calls


class TrackBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify_upstream()

    def setUp(self):
        self.contexts = np.column_stack((np.arange(4), np.ones(4)))
        self.segments = np.arange(4)
        self.arms = np.arange(12)[None, :]

    def test_feature_shapes_and_full_pool_calibration(self):
        data = load_features(FEATURES)
        x = data["user_context"]
        v = data["track_features"]
        eligible = data["usable_tracks"]
        self.assertEqual(x.shape, (5199, 65))
        self.assertEqual(v.shape, (8640, 64))
        self.assertEqual(int(eligible.sum()), 7428)
        assert_array_equal(np.unique(data["user_segment"]), np.arange(20))
        assert_array_equal(x[:, -1], np.ones(len(x)))
        assert_allclose(np.linalg.norm(x[:, :-1], axis=1), 1, atol=1e-12)
        assert_allclose(np.linalg.norm(v, axis=1), eligible.astype(float), atol=1e-12)

        calibration = json.loads(CALIBRATION.read_text())
        coefficients = track_coefficients(v[eligible], calibration["intercept"])
        total = 0.0
        for users in np.array_split(x, 27):
            p = expit(users.dot(coefficients.T))
            self.assertTrue(np.all(np.isfinite(p) & (0 <= p) & (p <= 1)))
            total += p.sum()
        pairs = len(x) * len(coefficients)
        self.assertEqual(pairs, 38618172)
        self.assertEqual(pairs, calibration["calibration_pairs"])
        self.assertLess(abs(total / pairs - .1), .001)
        self.assertAlmostEqual(total / pairs, calibration["achieved_mean_probability"], places=12)

    def test_manual_logistic_odds_ratio_and_intercept_only_user(self):
        x = np.array([[0., 0., 1.], [.5, np.sqrt(.75), 1.], [1., 0., 1.]])
        theta = track_coefficients(np.array([[1., 0.]]), -np.log(9))
        assert_allclose(theta[0], [ALPHA, 0, -np.log(9)])
        # Baseline odds are 1/9 and each 0.5 change multiplies them by four.
        values = expit(x.dot(theta.T)).ravel()
        assert_allclose(values, [1 / 10, 4 / 13, 16 / 25])
        odds = values / (1 - values)
        assert_allclose(odds[1:] / odds[:-1], [4, 4])

    def test_holdout_excludes_known_positives_and_counts_ties(self):
        features = {
            "user_context": np.array([[1., 0., 1.], [1., 0., 1.], [1., 0., 1.]]),
            "track_features": np.array([[1., 0.], [0., 1.], [1., 0.], [0., 0.]]),
            "usable_tracks": np.array([True, True, True, False]),
            "profile_pairs": np.array([[0, 2], [1, 1], [2, 1], [2, 2]]),
            "heldout_pairs": np.array([[0, 0], [0, 3], [1, 0], [2, 0]]),
        }
        stats = holdout_check(features)
        self.assertEqual((stats["eligible_heldout_positives"], stats["pairs"], stats["wins"], stats["ties"]), (3, 2, 1, 1))
        self.assertEqual(stats["win_rate_half_credit_for_ties"], .75)

    def test_pinned_reward_detection_reproduces_both_defects(self):
        for first_positive, upstream_count in ((None, 12), (4, 5)):
            binary = np.zeros((1, 12), dtype=int)
            if first_positive is not None:
                binary[0, first_positive] = 1
            self.assertEqual(len(binary[0].nonzero()), 1)
            self.assertEqual(np.count_nonzero(2 * binary[0] - 1), 12)
            segment = TSSegmentPolicy(self.segments, 12)
            linear = LinearTSPolicy(self.contexts, 12, bias=-5)
            fits = spy_on_fits(linear)
            segment.update_policy([0], self.arms, binary, 3)
            linear.update_policy([0], self.arms, binary, 3)
            self.assertEqual(segment.playlist_display.sum(), upstream_count)
            self.assertEqual(len(fits), upstream_count)
            assert_array_equal(np.concatenate([labels for _, labels in fits.values()]), 2 * binary[0, :upstream_count] - 1)

    def test_controlled_feedback_through_real_update_paths(self):
        for first_positive, count in ((None, 3), (0, 1), (1, 2), (2, 3), (4, 5), (11, 12)):
            with self.subTest(first_positive=first_positive, count=count):
                binary = np.zeros((1, 12), dtype=int)
                if first_positive is not None:
                    binary[0, first_positive] = 1
                original = binary.copy()
                segment = TrackSegmentTS(self.segments, 13)
                linear = TrackLinearTS(self.contexts, 13, bias=-5)
                fits = spy_on_fits(linear)
                segment.update_policy([0], self.arms, binary, 3)
                linear.update_policy([0], self.arms, binary, 3)
                assert_array_equal(binary, original)
                assert_array_equal(segment.playlist_display[0], np.arange(13) < count)
                assert_array_equal(segment.playlist_success[0], np.r_[binary[0], 0])
                self.assertFalse(segment.playlist_display[1:].any())
                self.assertEqual(set(fits), set(range(count)))
                for arm, (contexts, labels) in fits.items():
                    assert_array_equal(contexts, self.contexts[[0]])
                    assert_array_equal(labels, [2 * binary[0, arm] - 1])

    def test_repeated_draws_aggregate_and_separate_policy_state(self):
        segment = TrackSegmentTS(self.segments, 13)
        untouched_segment = TrackSegmentTS(self.segments, 13)
        linear = TrackLinearTS(self.contexts, 13, bias=-5)
        other_linear = TrackLinearTS(self.contexts, 13, bias=-5)
        fits = spy_on_fits(linear)
        before = linear.q.copy()
        users = [0, 0, 1]
        recos = np.tile(self.arms, (3, 1))
        rewards = np.zeros((3, 12), dtype=int)
        rewards[1, 0] = 1
        segment.update_policy(users, recos, rewards, 3)
        linear.update_policy(users, recos, rewards, 3)
        assert_array_equal(segment.playlist_display[0, :4], [2, 1, 1, 0])
        assert_array_equal(segment.playlist_success[0, :4], [1, 0, 0, 0])
        assert_array_equal(fits[0][0], self.contexts[users])
        assert_array_equal(fits[0][1], [-1, 1, -1])
        self.assertFalse(untouched_segment.playlist_display.any())
        self.assertIsNot(linear.models[0], other_linear.models[0])
        self.assertFalse(np.shares_memory(linear.m, other_linear.m))
        assert_array_equal(linear.q[3:], before[3:])

    def test_initial_slot_shuffle_through_both_recommendation_paths(self):
        for original, corrected, context in ((TSSegmentPolicy, TrackSegmentTS, self.segments),
                                             (LinearTSPolicy, TrackLinearTS, self.contexts)):
            with self.subTest(policy=original.__name__):
                original = original(context, 48)
                corrected = corrected(context, 48)
                users = np.arange(4)
                with legacy_rng(np.random.RandomState(453)):
                    ranked = original.recommend_to_users_batch(users, 12, 0)
                self.assertEqual(np.unique(ranked, axis=0).shape, (4, 12))
                def reverse(view):
                    view[:] = view[::-1].copy()

                with patch("numpy.random.shuffle", side_effect=reverse):
                    with legacy_rng(np.random.RandomState(453)):
                        wrong = original.recommend_to_users_batch(users, 12, 3)
                with patch("numpy.random.shuffle", side_effect=reverse) as shuffle:
                    with legacy_rng(np.random.RandomState(453)):
                        fixed = corrected.recommend_to_users_batch(users, 12, 3)
                self.assertEqual([call.args[0].shape for call in shuffle.call_args_list],
                                 [(0, 12), (3,), (3,), (3,), (3,)])
                assert_array_equal(wrong, ranked[[2, 1, 0, 3]])
                assert_array_equal(fixed[:, :3], ranked[:, :3][:, ::-1])
                assert_array_equal(fixed[:, 3:], ranked[:, 3:])
                assert_array_equal(np.sort(fixed, axis=1), np.sort(ranked, axis=1))
                validate_recommendations(fixed, 4, 48)

    def test_invalid_carousels_are_rejected(self):
        validate_recommendations(self.arms, 1, 12)
        for recos in (self.arms[:, :11], np.zeros((1, 12), dtype=int), self.arms + 1):
            with self.subTest(recommendations=recos):
                with self.assertRaises(ValueError):
                    validate_recommendations(recos, 1, 12)

    def test_upstream_cascade_keeps_first_latent_positive_per_draw(self):
        environment = ContextualEnvironment(np.ones((1, 1)), np.zeros((12, 1)), np.zeros(1, dtype=int), 12)
        latent = np.zeros((2, 12), dtype=int)
        latent[0, [1, 3, 8]] = 1
        latent[1, [4, 6]] = 1
        with patch("numpy.random.binomial", return_value=latent) as draw:
            rewards = environment.simulate_batch_users_reward([0, 0], np.tile(self.arms, (2, 1)))
        self.assertEqual(draw.call_args.args[0], 1)
        assert_allclose(draw.call_args.args[1], np.full((2, 12), .5))
        self.assertEqual(rewards.nonzero()[1].tolist(), [1, 4])
        assert_array_equal(rewards.sum(axis=1), [1, 1])

    def test_oracle_and_signed_regret_in_selected_catalog(self):
        full_pool = np.array([.99, .2, .5, .1])
        catalog = full_pool[[1, 2, 3]]
        environment = ContextualEnvironment(np.ones((1, 1)), logit(catalog)[:, None], np.zeros(1, dtype=int), 2)
        assert_array_equal(environment.compute_optimal_recos([0], 2), [[1, 0]])
        assert_allclose(environment.th_rewards, [.6])
        assert_allclose(regret(environment.th_rewards[0], np.array([1, 0])), [-.4, .6])
        assert_allclose(environment.compute_theoretical_rewards([0], [[0, 2]]), [.28])

    def test_learner_inputs_and_upstream_priors(self):
        with patch("experiments.track_policies.RandomPolicy") as random:
            make_policy("random", self.contexts, self.segments, 12)
            random.assert_called_once_with(12)
        with patch("experiments.track_policies.TrackSegmentTS") as segment:
            make_policy("ts-seg-pessimistic", self.contexts, self.segments, 12)
            self.assertIs(segment.call_args.args[0], self.segments)
            self.assertEqual(segment.call_args.args[1:], (12,))
            self.assertEqual(segment.call_args.kwargs, {"alpha_zero": 1, "beta_zero": 99, "cascade_model": True})
        with patch("experiments.track_policies.TrackLinearTS") as linear:
            make_policy("ts-lin-pessimistic", self.contexts, self.segments, 12)
            self.assertIs(linear.call_args.args[0], self.contexts)
            self.assertEqual(linear.call_args.args[1:], (12,))
            self.assertEqual(linear.call_args.kwargs, {"bias": -5, "cascade_model": True})
        linear = make_policy("ts-lin-pessimistic", self.contexts, self.segments, 12)
        model = linear.models[0]
        self.assertEqual((model.lambda_, model.alpha, model.maxiter), (1, 1, 15))
        assert_array_equal(linear.m[:, -1], np.full(12, -5))
        assert_array_equal(linear.q, np.ones_like(linear.q))

    def test_random_update_is_no_op(self):
        random = RandomPolicy(12)
        before = vars(random).copy()
        with legacy_rng(np.random.RandomState(7)):
            expected = random.recommend_to_users_batch([0, 0], 12, 3)
        random.update_policy([0, 0], np.tile(self.arms, (2, 1)), np.ones((2, 12)), 3)
        self.assertEqual(vars(random), before)
        with legacy_rng(np.random.RandomState(7)):
            assert_array_equal(random.recommend_to_users_batch([0, 0], 12, 3), expected)


if __name__ == "__main__":
    unittest.main()
