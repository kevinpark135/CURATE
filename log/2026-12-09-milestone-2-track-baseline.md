# EECS 453 Milestone 2 · KGRec track baseline

**December 9, 2026**

The calibrated track simulator passed 12 regression tests, two identical smoke runs, and the requested 100-track, 100-round pilot. The pilot used 100 user draws per round, seed 453, a 12-slot carousel with three initially visible slots, and complete observation of eligible feedback (`q = 1.0`). Pessimistic Linear TS had the lowest final cumulative regret in this pilot. This is a single-seed result from a synthetic environment. [Agreed design](../prompt_md/EECS453_Milestone2_Track_Baseline_v2.md) · [Earlier progress](2026-12-09-deezer-baseline-and-kgrec-preprocessing.md)

## Implementation

- [Track calibration](../kgrec/track_model.py) validates the prepared inputs and fits a shared intercept once for the entire eligible pool. It records probability diagnostics and a separate held-out ranking check.
- [Track policy adapter](../experiments/track_policies.py) inherits the original Thompson Sampling recommendation code and applies the three corrections documented below. It uses the original Random policy, Beta sampling and prior `Beta(1, 99)` for Segment TS, and per-arm Gaussian sampling with bias −5, initial precision 1, and the original logistic optimizer (`lambda = 1`, TS `alpha = 1`, L-BFGS-B with up to 15 iterations) for Linear TS. Both TS policies use cascade updates. These values match the pinned checkout's `main.py` lines 20–23 and `policies.py` lines 245–254. The synthetic slope `alpha` is separate from Linear TS's fit and sampling parameters.
- [Track runner](../experiments/kgrec_baseline.py) passes KGRec contexts, catalog coefficients, and segment labels to the original `ContextualEnvironment`. Only the environment and evaluation code use the synthetic coefficients and oracle. Policies get their relevant inputs at construction and batch user rows, recommendations, and realized cascade outcomes at update. The two TS adapters take the eligible prefix before changing policy state. Random's update is a no-op. All updates occur after the round's batch of recommendations and outcomes is generated for that policy.
- [Regression tests](../tests/test_track_baseline.py), an [artifact verifier](../tests/verify_track_runs.py), and the [README](../README.md) document reproducibility. The workspace root has no Git metadata. The vendor checkout was verified at `d98ff3b7dd1e19e102f52de147e53ae6339b9f5a` with an empty tracked diff. SHA-256 comparison verified the existing playlist runner, preprocessing code and artifacts, playlist outputs, proposal, and guideline. [Pinned Deezer source](https://github.com/deezer/carousel_bandits/tree/d98ff3b7dd1e19e102f52de147e53ae6339b9f5a)

## Calibration and holdout diagnostics

The stored data contain 5,199 users, 8,640 tracks, and 20 populated segments. The track vectors have 64 coordinates. The user contexts have those 64 taste coordinates and a final intercept fixed at one. All eligible track vectors and all observed user taste vectors passed the unit-norm check. The implementation permits an all-zero user taste vector and gives that user an intercept-only response probability. The observed zero-user count was 0. The eligible track pool has 7,428 tracks, with 1,212 zero-feature tracks excluded.

For user taste vector \(x_u\) and normalized track vector \(v_i\), the environment uses \(p_{ui}=\sigma(\alpha x_u^\top v_i+b)\), with the coefficient coordinates `[alpha * v_i, b]`. The agreed synthetic assumptions are a 10% mean probability for a uniformly drawn user–track pair and a fourfold odds increase for a 0.5 increase in similarity. Bisection evaluated all **38,618,172** pairs in blocks of 128 users. Exact nearest-observation quantiles were computed using a single float64 similarity buffer. The resulting slope was **2.7725887222**, the intercept **−3.3768940950**, and the achieved mean **0.0999999999261**, with absolute error **7.39 × 10⁻¹¹**. Calibration and holdout scoring took **4.389 s**. Both saved runs reference this same calibration. [Calibration diagnostics](../results/kgrec/track-calibration.json)

| Quantity | Min | P10 | Median | P90 | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Similarity | 0.000000 | 0.123493 | 0.396535 | 0.632529 | 0.950943 |
| Latent response probability | 0.033025 | 0.045891 | 0.093007 | 0.164771 | 0.322934 |

The zero-similarity fraction was 0.0029601. Pairwise probabilities span 3.30% to 32.29%, with no near-zero or near-one saturation. The P10–P90 spread is about 11.89 percentage points. The higher session-level oracle reward below reflects 12 chances to produce a first success.

Of 148,218 held-out positives, 138,932 had eligible track features and could be compared, covering 93.73% of the held-out rows and all 5,199 users. For each eligible positive, the check drew one eligible unlabeled track for the same user, uniformly with replacement, excluding all that user's profile and held-out positives. Seed 453 produced 110,728 wins, 33 ties, and 28,171 losses. Similarities within `1e-12` counted as ties with half credit, yielding **79.71%**. The holdout was used after calibration for a ranking plausibility check. KGRec's unlabeled interactions lack exposure and outcome labels, so this number measures separation from the sampled comparison tracks within this dataset. [KGRec release](https://doi.org/10.34810/DATA444)

## Carousel, oracle, and upstream findings

The pinned `environment.py` lines 19–47 and 77–102 use independent latent Bernoulli draws and keep the first success within each recommendation row. Repeated users in the same round retain separate rows. The oracle selects the 12 highest probabilities in that run's sampled catalog. Its expected session reward is \(1-\prod_{i=1}^{12}(1-p_{ui})\). Per-round increments use this oracle expected total minus the policy's realized click total. The cumulative curve sums the signed increments.

The paper's Section 2.4 counts through `max(3, first_success_slot)` after a success. The pinned source comments and positive-path updates stop immediately at the first success. Milestone 2 explicitly adopts the latter convention even when the positive occurs in slot 1 or 2. A no-click row supplies only the three initial zeros, and both TS policies skip the remaining slots. The pinned pessimistic variants select conservative priors, with no intentional failure imputation for unseen slots. Observed and imputed label counts are recorded separately. [Paper, Sections 2.4 and 3.2](https://arxiv.org/pdf/2009.06546) · [Pinned environment](https://github.com/deezer/carousel_bandits/blob/d98ff3b7dd1e19e102f52de147e53ae6339b9f5a/environment.py)

| Confirmed issue in pinned `policies.py` | Controlled reproduction and expected behavior | Original path | Track path |
| --- | --- | --- | --- |
| `len(nonzero())`, lines 232 and 278 | One 12-slot all-zero row and one row with its first positive in slot 5. Expected update counts are 3 and 5. | `len(nonzero())` was 1 for both rows. Segment TS counted 12 displays for the no-click row and 5 for the slot-5 row. | PASS. Segment TS counts 3 and 5, with the expected success counts. |
| Signed labels detected after conversion, lines 274–286 | The same binary rows should train Linear TS on `[-1,-1,-1]` and `[-1,-1,-1,-1,+1]`. | After conversion, both rows contained 12 nonzero values. Fit spies captured 12 negative labels for the first row, and the expected 5 labels for the slot-5 row. A switch to `count_nonzero()` on signed labels would still misclassify the no-click row. | PASS. Eligibility is derived from the original binary row. The fit calls receive the exact signed labels above and the correct contexts. The input rewards stay intact. |
| Batch-row shuffle, lines 225 and 270 | Four distinct recommendation rows, 12 slots each, and a deterministic reversing shuffle. Expected behavior reverses the first three slots within each row only. | For both TS policies, the rows became `[2, 1, 0, 3]` by source-user index. | PASS. Both actual recommendation paths reverse only columns 1–3 in the test. Every row retains its arm set and positions 4–12. The experiment uses random permutations. |

The three reproductions run as part of the regression suite against the original and track paths. The track adapter preserves the pinned optimizer and its diagonal precision approximation, including the unpenalized bias and the shifted sigmoid used in the precision update. Neither needed a numerical workaround in the executed runs. [Pinned policy lines](https://github.com/deezer/carousel_bandits/blob/d98ff3b7dd1e19e102f52de147e53ae6339b9f5a/policies.py#L218-L294) · [Pinned logistic update](https://github.com/deezer/carousel_bandits/blob/d98ff3b7dd1e19e102f52de147e53ae6339b9f5a/online_logistic_regression.py#L28-L48)

## Executed experiments

| Run | Tracks | User draws per round | Rounds | Seed | Measured time before writing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smoke | 24 | 8 | 5 | 453 | 0.104 s |
| Main pilot | 100 | 100 | 100 | 453 | 3.517 s |

Tracks were drawn uniformly without replacement, and user rows were drawn uniformly with replacement. Each run used one common catalog and precomputed schedule for all three policies. NumPy `SeedSequence` spawned independent seeds for catalog selection, user draws, each policy, and each policy's simulated outcomes. Calls to legacy upstream NumPy functions save and restore global RNG state while advancing the designated `RandomState`. The main schedule contains 102 draws beyond the first occurrence of a user within the same round. The exact sampled track IDs are stored in order in each configuration, so each arm index maps to the matching feature row and raw track ID. The saved pilot schedule SHA-256 is `f1bec0f28273ea905178a0d1c38101386de94faec747b27fd52ea59c7b12550c`.

| Policy | Smoke final regret | Pilot final regret | Pilot clicks | Pilot eligible zeros | Pilot unexposed slots | Imputed labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 8.179267 | 1817.891036 | 7,181 | 39,225 | 73,594 | 0 |
| Segment TS (Pessimistic) | 3.179267 | 1024.891036 | 7,974 | 33,918 | 78,108 | 0 |
| Linear TS (Pessimistic) | 6.179267 | 625.891036 | 8,373 | 34,923 | 76,704 | 0 |

The pilot catalog's mean pair probability was **0.09920820** across all user profiles and its 100 tracks with the shared intercept. The mean oracle expected reward was **0.89988910 per session** on the common schedule. The mean random-carousel expected reward was **0.71415218 per session**, averaged over the lists actually selected by Random on that schedule. The oracle total was **8,998.891036** for 10,000 sessions. Segment and Linear TS had two and four negative realized-regret increments, respectively, and those increments were retained.

- **Main pilot artifacts** — [configuration and catalog](../results/kgrec/track-baseline/config.json) · [user schedule](../results/kgrec/track-baseline/user_schedule.npy) · [summary](../results/kgrec/track-baseline/summary.json) · [per-round diagnostics](../results/kgrec/track-baseline/per_round.json) · [regret curves](../results/kgrec/track-baseline/cumulative_regret.json) · [plot](../results/kgrec/track-baseline/cumulative_regret.png)
- **Smoke artifacts** — [configuration](../results/kgrec/track-baseline-smoke/config.json) · [schedule](../results/kgrec/track-baseline-smoke/user_schedule.npy) · [per-round diagnostics](../results/kgrec/track-baseline-smoke/per_round.json) · [regret curves](../results/kgrec/track-baseline-smoke/cumulative_regret.json) · [plot](../results/kgrec/track-baseline-smoke/cumulative_regret.png) · [repeat configuration](../results/kgrec/track-baseline-smoke-repeat/config.json)

## Commands and verification checklist

The following commands were executed from the project root with Python 3.9.6, NumPy 2.0.2, and SciPy 1.13.1. The commands write new locations and refuse to overwrite an existing run or calibration. Use the [README](../README.md) for fresh reruns.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -W error::RuntimeWarning -m kgrec.track_model
.venv/bin/python -W error::RuntimeWarning -m unittest discover -s tests -v
.venv/bin/python -W error::RuntimeWarning -m experiments.kgrec_baseline --catalog-size 24 --users-per-round 8 --rounds 5 --seed 453 --output results/kgrec/track-baseline-smoke
.venv/bin/python -W error::RuntimeWarning -m experiments.kgrec_baseline --catalog-size 24 --users-per-round 8 --rounds 5 --seed 453 --output results/kgrec/track-baseline-smoke-repeat
.venv/bin/python -W error::RuntimeWarning tests/verify_track_runs.py results/kgrec/track-baseline-smoke --repeat results/kgrec/track-baseline-smoke-repeat
.venv/bin/python -W error::RuntimeWarning -m experiments.kgrec_baseline --catalog-size 100 --users-per-round 100 --rounds 100 --seed 453 --output results/kgrec/track-baseline
.venv/bin/python -W error::RuntimeWarning tests/verify_track_runs.py results/kgrec/track-baseline
```

| Required check | Status | Evidence |
| --- | --- | --- |
| Features, intercept, norms, segments, finite probabilities | PASS | Unit suite verified `5199 × 65`, `8640 × 64`, 7,428 eligible rows, all-one intercepts, zero or unit norms, contiguous segments, and finite probabilities across the full calibration pool. The runner loaded the existing clusters and emitted no runtime warnings under `-W error::RuntimeWarning`. |
| Manual sigmoid and odds ratio | PASS | Unit example with intercept `−log(9)` gave `1/10`, `4/13`, and `16/25` at similarities 0, 0.5, and 1. The odds ratios were 4 and 4. |
| Full-pool calibration versus sampled catalog | PASS | Unit suite independently recomputed the 38,618,172-pair mean with appended-intercept coefficients. The verifier separately recomputed the 100-track mean of 0.09920820. |
| Held-out ranking and exclusion of known positives | PASS | Controlled test exercised one win, one tie, a zero-feature exclusion, and an exhausted comparison pool. The real check completed 138,932 comparisons. |
| Valid and unique arm IDs, slot count, first-slot shuffle | PASS | Unit suite rejected wrong-length, duplicate, and out-of-bounds carousels, and tested a controlled per-row reversal for both TS paths. All live batches passed the 12-slot distinct-arm check. The verifier regenerated both sampled catalogs and checked exact raw track ID mappings. |
| Cascade eligibility, zero labels, and no imputation | PASS | Update-path tests inspected Segment counts and Linear fit inputs for the six event patterns. Eligible lengths were `3, 1, 2, 3, 5, 12`. A controlled upstream draw with three and two latent positives retained one success in each row. Pilot label counts and 0 imputations per policy reconciled with all 120,000 slots. |
| Repeated draws, untouched arms, independent state, Random no-op | PASS | A three-row batch with user IDs `[0, 0, 1]` delivered signed labels `[-1, +1, -1]` to one fit for an arm. Untouched arms retained their state, the two policy instances had separate state, and Random's seeded recommendations stayed identical after its update. The pilot verifier counted 102 repeated draws. |
| Catalog-limited oracle, signed regret and bounded totals | PASS | Tiny oracle test selected probabilities 0.5 and 0.2 from the selected catalog and returned 0.6, with signed regrets −0.4 and 0.6. The verifier rebuilt all round oracle totals independently, checked integer rewards within batch bounds, and reconstructed all saved cumulative curves. The runner checked at most one click per row. |
| Learner inputs and priors | PASS | Constructor spies confirmed Random received only arm count, Segment TS received segment labels, and Linear TS received user contexts. Runtime update calls pass user rows, recommended arms, and simulated rewards. The unit suite checked the pinned priors and optimizer settings. |
| Smoke, determinism, main pilot and plot | PASS | Two real smoke runs produced byte-identical settings, schedules, per-round diagnostics, curves, and PNGs. The 100-round pilot ran all three policies with finite outputs and no runtime warnings. Both plot layouts were visually checked. |

## Limitations and remaining work

- The 10% target and the odds ratio of 4 are synthetic assumptions. KGRec has no exposure denominator to estimate a real response probability. The 1,212 excluded tracks may affect catalog representativeness.
- The reward model has the same logistic functional form as the per-arm Linear TS learner, which may favor Linear TS when it receives sufficient data. The pilot evaluates one sampled catalog, one seed, and one finite horizon. It measures simulated regret under those settings.
- The first-success eligibility rule differs from the paper's early-click visibility rule and should be stated in later reports. The current implementation uses the rule specified in the milestone. The previous K-means warnings arose during preprocessing. Loading its frozen outputs, rechecking their norms and labels, and using them in this milestone did not produce those warnings.
- The milestone ends at `q = 1.0`. Sparse feedback, catalog and seed sweeps, reward sensitivity experiments, and report or presentation preparation are later work. Review the calibration and the carousel convention against the research question before starting the next milestone. [Agreed stopping point](../prompt_md/EECS453_Milestone2_Track_Baseline_v2.md)
