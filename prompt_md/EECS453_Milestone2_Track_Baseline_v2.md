# EECS 453 Final Project — Milestone 2: Track Recommendation Baseline

## Objective

Implement and validate the first KGRec-music track recommendation baseline using the existing Deezer carousel bandit simulator. Run Random, pessimistic Segment Thompson Sampling (TS), and pessimistic per-arm Linear TS with complete observation of eligible feedback (`q = 1.0`). Finish with reproducible results and a concise progress report. Do not implement sparse feedback or run the full experiment grid in this milestone.

## 1. Read the existing project before editing

Locate and read the December 9 status report (`2026-12-09-deezer-baseline-and-kgrec-preprocessing.md`), final proposal, README, earlier handoff, `requirements.txt`, `experiments/deezer_baseline.py`, `kgrec/preprocess.py`, and the configuration and feature artifacts under `results/kgrec/prepared/`. Inspect the upstream Deezer source pinned at commit `d98ff3b7dd1e19e102f52de147e53ae6339b9f5a`, especially the environment, oracle, and policy update code. Resolve paths from the actual repository layout. Check the working tree and preserve existing user changes, original Deezer baseline, and previously generated results. Reuse the existing Python environment and dependencies wherever possible. Do not invent missing files or overwrite prior artifacts.

The status report records 5,199 users, 8,640 tracks, 7,428 tracks with retained tag features, 64-dimensional track vectors, 65-dimensional user contexts (including intercept), and 20 K-means segments. Treat these as expected values to verify against the local artifacts, not as a substitute for inspection. If files are missing or shapes differ, document the discrepancy before proceeding.

## 2. Implement the agreed synthetic track reward model

Use the existing Deezer-style logistic formulation:

$$p_{ui}=\sigma(\alpha x_u^\top v_i+b),\qquad \sigma(z)=\frac{1}{1+e^{-z}}.$$

Here `x_u` is the 64-dimensional user vector without its intercept and `v_i` is the normalized 64-dimensional track vector. With an appended intercept, the equivalent per-track true coefficient is `[alpha * v_i, b]`; verify that the actual coordinate ordering agrees with the stored context and upstream code. The simulator knows the true coefficients; the learning policies must not receive them or the oracle probabilities as model parameters, initialization, or feedback. Reuse existing segment labels for Segment TS.

### Why this remains a contextual bandit

The logistic function defines the simulator's unknown conditional reward distribution, not the recommendation policy. At each round, the policy observes user contexts, selects a carousel of tracks (arms), receives eligible simulated feedback, and updates its own parameters. Segment TS learns from segment-level observations and per-arm Linear TS learns from user contexts. Random is the non-learning control. The environment alone uses the true track coefficients and oracle probabilities. The policies must not use the true coefficients or track tag vectors to initialize their learned reward parameters or select arms. Retain the upstream exploration, sampling and batch update mechanisms; do not replace them with supervised learning or deterministic cosine-similarity ranking. This is a synthetic contextual carousel bandit, not offline replay of actual listening outcomes.

### Agreed primary calibration

Use the following **agreed synthetic calibration assumptions**, not empirical estimates of user listening behavior:

- Primary pool: tracks with nonzero retained tag features (expected 7,428). Exclude zero-feature tracks from the catalog, but retain users with zero taste vectors if present; their modeled probability is the intercept-only probability. Report their count. Verify context intercepts and feature norms.
- Set the odds ratio to 4 for a similarity increase of 0.5, i.e. `alpha = log(4)/0.5` (approximately 2.773). This is a transparent starting assumption, not a fitted parameter.
- Set the mean response probability for uniformly sampled user-track pairs from the entire eligible pool to 0.10 (conditional on an eligible exposure/trial, not a per-carousel or observed-feedback rate). Solve for the common intercept `b` by monotone bisection over the entire eligible user-track pool (expected 5,199 × 7,428 = 38,618,172 pairs), evaluating in chunks to bound memory. If exact evaluation is impractical, use at least 100,000 uniformly sampled pairs with calibration seed 453 and explicitly report the deviation from the primary approach. Save the achieved mean, number of evaluated pairs, method, seed if sampled, and calibrated intercept. Require absolute calibration error below 0.001 on the calibration pairs. Do not use the illustrative `b = -3` from the discussion as a fixed value. The mean 0.10 refers to the latent Bernoulli probability of a uniformly drawn pair, before cascade selection or feedback eligibility; it is not a claim about actual exposure or listening rates. Do not recalibrate for each catalog, policy, or run seed.
- Report similarity and probability quantiles (min, 10th, median, 90th, max), fraction of zero similarities, and actual probability range. Flag unexpectedly weak separation or saturation rather than silently changing parameters.
- Using the existing holdout split, report a lightweight ranking sanity check: compare held-out positive scores to randomly drawn eligible unlabeled tracks for the same users (exclude known positives from the random comparison pool). Report coverage, pair counts and a simple pairwise win rate with ties counted as 0.5. Unlabeled tracks are not true negatives; this is not an estimate of real-world accuracy or calibration. Never tune the primary assumptions using held-out positives. If inputs are missing or the check cannot run, report the blocker and mark the check as not completed. Also report the mean probability for the selected pilot catalog and the mean oracle and random-carousel expected rewards; do not recalibrate or tune to obtain a desired policy ordering.

Do not fit a supervised binary classifier by labeling missing KGRec interactions as negatives. Do not add popularity intercepts, neural networks, matrix factorization, or new recommendation methods. KGRec has positives but no exposure denominator; this is a synthetic environment informed by real features, not a validated real-world response model.

## 3. Adapt the Deezer simulator

- Reuse the existing simulator and policy implementations as far as possible; isolate adaptations in the track experiment code rather than modifying the pinned upstream checkout in place. Preserve the original playlist reproduction path.
- Replace playlist profiles/coefficients with the KGRec user contexts, track coefficients, and user segments. Retain Deezer's 12-slot carousel and 3 initially visible slots. Confirm the exact exposure, reward, and oracle semantics in the pinned source; document them in the README or a short method note.
- Keep the verified upstream pessimistic priors and other policy hyperparameters unchanged (expected Segment TS Beta(1, 99), Linear TS initial bias −5, cascade enabled). Report actual settings from the pinned commit and flag discrepancies. The synthetic environment coefficient alpha is distinct from any Thompson Sampling exploration hyperparameter named alpha. Do not retune the priors to the 10% environment.
- Generate Bernoulli outcomes from the synthetic probabilities following the upstream exposure and carousel logic. For `q = 1.0`, supply all feedback eligible under those rules, including observed zero rewards. Unexposed items must not be treated as observed failures unless the verified upstream pessimistic policy explicitly uses an intentional pessimistic imputation; if it does, distinguish that policy convention from actual exposure and feedback and preserve/document it consistently. Do not implement additional feedback masking in this milestone.
- Compute the upstream cumulative regret metric consistently: round oracle expected reward minus round realized simulated reward, with the same reward unit and carousel constraints for all policies. A realized-regret increment may be negative; do not clip it. Check the cumulative sum against saved increments. Do not expose oracle values to the learners.
- Use a common catalog, user-draw schedule, true reward model, horizon, and exposure rules for each compared policy. Precompute the schedule with a dedicated seeded RNG and save it (or its reproducible identifier and checksum). Use separate deterministic RNG streams for catalog/user sampling, policy sampling, and simulated outcomes where feasible; document how legacy NumPy global RNG is handled. Keep policy state independent and update only after the batch is recommended and rewards are generated. Avoid forcing identical outcomes for different recommendations. Preserve repeated user draws within a batch.

## 4. Verify the three suspected upstream defects before trusting results

Inspect the exact local pinned commit, not the public master branch alone. These are suspected defects, not findings already verified for the local revision. For each, record the source file and line, the smallest reproducing input, expected behavior, actual behavior, and test result before and after any correction. Keep the upstream checkout and original playlist baseline untouched. Do not change a policy merely because its result is worse than expected.

1. **Positive reward detection (`len(nonzero())`).** Check both Segment TS and Linear TS for `len(rewards[i].nonzero())` or equivalent tuple-length checks. For a one-dimensional NumPy array, the length of the tuple returned by `nonzero()` is one even if the array has no nonzero entries. Reproduce with an all-zero reward row and a row containing one positive. If confirmed, detect the positive reward explicitly rather than counting tuple elements.
2. **Linear TS signed labels.** Check whether the policy detects a positive stream after mapping 0/1 to −1/+1. A negative label of −1 is nonzero. Verify no-positive and positive rows through the actual policy update path. If confirmed, derive feedback eligibility from the original binary rewards before converting eligible labels for logistic fitting, or test explicitly for +1. Avoid mutating the shared input rewards.
3. **Initial-slot shuffle.** Check whether slicing targets batch rows instead of slot columns. Use a labeled recommendation matrix with at least four distinct user rows and twelve slots. If confirmed, shuffle the first three slots within each row independently, without moving tracks across users or changing any later slot. Test the real recommendation path for both TS policies; do not rely solely on a test of a new standalone helper. Check that every row retains its original set of tracks, and test a controlled permutation or several seeded draws so an accidental identity shuffle cannot pass the test.

Implement only minimal, justified fixes in the track adapter or track-specific policy version. Add regression tests that reproduce the defect on the original implementation and pass on the corrected track path (a documented expected failure on the unmodified upstream path is acceptable). If a suspected defect is absent, record the evidence and do not patch it. If intended semantics are ambiguous, compare against the paper, project proposal and pinned code; explain the chosen convention and mark unresolved issues rather than silently changing the algorithm. Do not redesign the upstream optimizer or posterior approximation; document other issues if discovered and treat blocking failures explicitly.

### Controlled feedback tests

Use 12-slot binary reward vectors with known first-positive positions. Under the intended cascade update convention discussed in the handoff, eligible labels are the prefix through the first positive, or the three initial slots when there is no positive. Confirm this convention against the pinned implementation and paper before applying it; distinguish eligible feedback from any deliberate policy-specific pessimistic imputation. The initially visible window does not imply that all its later slots must be learned from after a positive.

| Controlled cascade outcome | Expected eligible slots (1-based) | Expected binary labels |
| --- | --- | --- |
| No positive | 1–3 | 0, 0, 0 |
| First positive at 1 | 1 | 1 |
| First positive at 2 | 1–2 | 0, 1 |
| First positive at 3 | 1–3 | 0, 0, 1 |
| First positive at 5 | 1–5 | Four zeros, then 1 |
| First positive at 12 | 1–12 | Eleven zeros, then 1 |

Check the actual Segment TS success/failure count changes and the actual Linear TS training rows and signed labels (e.g. spy on the fitting call) rather than just the output of a mask helper. Verify that no ineligible slot contributes to learning unless explicitly justified by the verified original policy convention. Include repeated user draws, untouched arms, independent policy state, and Random's no-op update. For an environment input with multiple positive latent draws, verify cascade reduction leaves only the first positive. Report observed versus intentionally imputed labels separately if applicable. `q = 1` means all eligible feedback, not all 12 potential labels.

## 5. Validate and execute a small baseline

Use a deterministic smoke test first, then one modest baseline configuration. These are pilot settings, not the final experimental grid.

| Parameter | Smoke test | Main pilot |
| --- | ---: | ---: |
| Eligible catalog size | 24 | 100 |
| User draws per round | 8 | 100 |
| Rounds | 5 | 100 |
| Carousel slots | 12 | 12 |
| Initially visible slots | 3 | 3 |
| Feedback observation rate | 1.0 | 1.0 |
| Seed | 453 | 453 |
| Policies | All three | All three |

Sample catalogs uniformly without replacement from the eligible track pool and draw users uniformly with replacement from the user pool, unless the existing proposal requires a different sampling scheme. Record exact track IDs and user-draw settings. If the main pilot is impractical on the current workstation, measure runtime on a short run, use a smaller documented configuration, and record what was not completed. Do not silently change settings or start a large sweep.

Required validation:

- Verify features, segment labels, valid catalog IDs, dimensions and finite probabilities in `[0, 1]`.
- Check the logistic probability calculation against a manually computed small example; verify the calibration target and odds ratio.
- Check carousel size, unique valid recommendations per user, initially visible slots, and eligible feedback using controlled cases.
- Check that observed zero rewards are handled correctly and that updates obey each policy's documented exposure/pessimism rules. Random must not learn from feedback.
- Test oracle reward and regret on a tiny hand-computable case consistent with the verified upstream objective. Under independent Bernoulli draws with at most one retained success, the expected carousel reward is `1 - product(1 - p_i)`. For example, probabilities 0.2 and 0.5 yield 0.6, not 0.7; a realized reward of 1 gives regret −0.4 and a realized reward of 0 gives regret 0.6. Verify the oracle selects the top probabilities in the same eligible catalog (not the full pool when using a subset). Check realized carousel rewards are 0 or 1, round totals are bounded by batch size, and cumulative regret equals the cumulative sum of oracle expected reward minus realized reward. Do not require realized cumulative regret to be monotonic.
- Verify learner inputs do not include the true coefficients, probabilities, holdout outcomes, or oracle recommendations. Check that track IDs and local arm indices are mapped consistently.
- Verify the sigmoid values are finite and check user and track feature norms; investigate the previous K-means matmul warnings if they recur or affect current artifacts. Check calibration separately from the selected catalog's actual mean probability.
- Repeat the smoke configuration with the same seed and compare numeric outputs and catalog/user schedule (byte identity is optional; use tolerances where justified). Ensure all three policies run without NaN or infinite values. Investigate and report any numerical warnings; do not suppress unexplained issues.

Save a verification checklist with PASS / FAIL / NOT RUN for each required check, the command used, and actual numeric or assertion evidence. A skipped or failed required check is not a pass. Run the real smoke and pilot commands, not just unit tests. If an essential validation fails, stop before claiming the pilot is validated.

The ordering of the three policies is an experimental outcome, not a success criterion. Do not tune the reward model to force Segment TS or Linear TS to win.

## 6. Deliverables

Use existing project naming conventions. Suggested paths, subject to actual repository layout:

- `experiments/kgrec_baseline.py`: runnable track baseline entry point with CLI options for the pilot settings.
- Track-specific simulator/calibration modules and tests as needed; keep the code readable and avoid unnecessary abstractions.
- `results/kgrec/track-baseline-smoke/` and `results/kgrec/track-baseline/`: configuration, calibration diagnostics (or reference to a shared artifact), numeric cumulative regret curves, per-round reward/oracle diagnostics, final regret summary, and labeled PNG plot for all three policies. Save runtime and relevant seed settings. Store results in new paths, not the preprocessing or playlist baseline directories.
- README: exact commands for running the tests and reproducing the pilot.
- A concise Markdown status report in the same location/style as the December 9 handoff, e.g. `milestone-2-track-baseline.md`.

The status report must include changed files, actual commands executed, pass/fail/not-run test results with evidence, calibration assumptions and achieved values, upstream issue findings and any corrections (including before/after reproductions), actual pilot settings and final regret table, runtime, limitations, and any blockers. Explicitly state that the reward model has the same logistic functional form as the per-arm Linear TS learner, which may favor that learner under sufficient data; this is a modeling limitation to discuss later, not a reason to alter the baseline. Report that the 10% target and odds ratio 4 are synthetic assumptions and that the zero-feature exclusions may affect catalog representativeness. Clearly distinguish observed outputs from planned work. If any run or test fails, report the failure rather than inventing a result. Do not claim full reproduction of the Deezer paper, real-world recommendation performance, or multi-seed conclusions.

## Definition of done / stopping point

Stop once the calibrated KGRec track simulator has passed the required checks and produced a single-seed, three-policy `q = 1.0` baseline (or a documented smaller pilot if necessary). Return the Markdown handoff and exact artifact paths. If blocked, return a partial handoff with the remaining steps and evidence of the blocker.

Out of scope: `q < 1.0`, feedback masking, catalog-size sweeps, multi-seed sweeps, reward sensitivity sweeps, final report, and presentation. Those are subsequent milestones. Do not expand the task to them.
