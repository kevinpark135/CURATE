# EECS 453 project status and handoff

**December 9, 2026**

## Project scope

This individual project adapts Deezer's contextual bandit simulator from playlists to tracks using KGRec-music. The planned comparison uses Random, pessimistic Segment Thompson Sampling (TS), and pessimistic per-arm Linear TS. It studies how cumulative regret changes across feedback observation rates of 100%, 50%, 25%, and 10%, track catalog sizes, and random seeds. The final proposal commits to a Deezer-style logistic simulation and uses observed KGRec positives and song tags to construct user and track representations. The official guideline specifies a 10-minute presentation and a final report PDF in 11-point type. The report has an 8-page limit including figures and tables, with unlimited appendices and separate space for the contribution paragraph and references. [Final proposal](../EECS453_Proposal.pdf) · [Project guideline](Project_Guideline.pdf) · [Earlier handoff](../EECS453_Project_Handoff.md)

## What changed and how it was verified

### Environment and Deezer playlist baseline

- Set up a project virtual environment with Python 3.9.6 and pinned dependencies. `pip check` passed. The baseline runner invokes Deezer's original `main.py` at commit `d98ff3b7dd1e19e102f52de147e53ae6339b9f5a` with seed 453, verifies the source revision and dataset checksums, and saves configuration, regret curves, and a plot. [Requirements](../requirements.txt) · [Runner](../experiments/deezer_baseline.py) · [Deezer source](https://github.com/deezer/carousel_bandits/tree/d98ff3b7dd1e19e102f52de147e53ae6339b9f5a)
- Ran the nine-user smoke experiment for 100 rounds. A second run produced byte-identical result JSON and PNG. [Smoke settings](../results/deezer-small/config.json) · [Smoke results](../results/deezer-small/cumulative_regret.json)
- Ran the full-pool experiment for 100 rounds. Each round drew 1,000 users with replacement from the full set of 974,960 profiles. The simulator used all 862 playlists, 12 carousel slots, and 3 initially visible slots. I chose the smaller batch for workstation runtime. The upstream default of 20,000 draws per round remains available as a runner option. The runner checked every saved regret increment against the round's oracle expected reward and realized reward. [Settings](../results/deezer-full-pool/config.json) · [Results](../results/deezer-full-pool/cumulative_regret.json) · [Plot](../results/deezer-full-pool/cumulative_regret.png)

| Policy | Final cumulative regret |
| --- | ---: |
| Segment TS (Pessimistic) | 28,356.952 |
| Linear TS (Pessimistic) | 47,883.952 |
| Random | 65,520.952 |

These figures are for the single-seed, smaller-batch playlist baseline. They reproduce the policy ordering shown in the proposal's preliminary figure. The upstream metric subtracts realized simulated reward from oracle expected reward for each round.

### KGRec-music preprocessing

- Verified the official archive checksum and loaded its 5,199 users, 8,640 tracks, and 751,531 observed positives. The actual interaction file is `implicit_lf_dataset.csv` and contains tab-separated fields.
- Used the 64 most frequent tags to form normalized track vectors. Of 8,640 tracks, 401 lacked a tag file, 311 had an empty tag file, and 7,428 retained at least one feature under the 64-tag vocabulary. The output includes a mask for those 7,428 tracks.
- Split each user's observed positives with seed 453 and a 20% holdout target. The split produced 603,313 profile pairs and 148,218 holdout pairs. Averaged the tagged profile tracks to form normalized user vectors, fitted 20 K-means segments, and appended an intercept coordinate to the user vectors. The feature artifact stores user contexts of shape `5199 × 65` and track tag vectors of shape `8640 × 64`.
- Verified that the split partitions the released positive pairs, that user contexts can be reconstructed from profile pairs alone, and that the segment labels match the nearest cluster centers. The feature archive was byte-identical across repeated runs. This Mac emitted `matmul` runtime warnings during K-means. The fitted centers and inertia were finite. The reproducible preprocessing command writes `results/kgrec/prepared/features.npz` locally. [Preprocessor](../kgrec/preprocess.py) · [Preprocessing configuration](../results/kgrec/prepared/config.json) · [Reproduction command](../README.md#prepare-kgrec-music-inputs) · [Official KGRec release](https://doi.org/10.34810/DATA444)

## Decisions to discuss before track simulation

**Reward calibration.** The leading candidate is \(p_{ui}=\sigma(\alpha x_u^\top v_i+b)\), with normalized user and tag vectors and a common synthetic intercept. This fits Deezer's existing per-item coefficient format by assigning each track \([\alpha v_i,b]\). The scale and intercept require explicit simulation assumptions, such as a target response rate for randomly displayed tracks and an odds ratio over a chosen range of tag similarity. A track-specific intercept based on profile-split popularity is an alternative that assumes historical popularity predicts response conditional on exposure. KGRec provides only observed positives, so it lacks the exposure denominator needed to estimate either calibration. Missing user-track pairs are unlabeled. Held-out positives can be used to check ranking plausibility.

**Recommendation setup.** The current recommendation is to keep Deezer's 12-slot carousel with 3 initially visible slots. A one-track setup would simplify exposure handling and change the reward unit to one user-track opportunity. For a carousel, determine exposure and simulated rewards before masking individual eligible feedback labels with probability \(1-q\). The original Linear TS code checks for a positive stream after converting `0/1` rewards to `−1/+1`, which causes a zero-reward row to count as nonzero. The TS policies also slice batch rows in their initial-slot shuffle. Review both behaviors when defining track-level exposure and updates. [Upstream policies](https://github.com/deezer/carousel_bandits/blob/d98ff3b7dd1e19e102f52de147e53ae6339b9f5a/policies.py)

**Question for Web ChatGPT:** Is a common intercept with an explicit assumed response rate and tag-alignment odds ratio defensible as the primary synthetic environment? What calibration checks would make the sensitivity of the conclusions clear while keeping Deezer's logistic formulation and carousel?

## Next steps

1. Choose the calibration assumptions and carousel setup. Decide how to handle tracks with zero retained tag features in the experimental catalogs.
2. Adapt Deezer's environment to the KGRec arrays and construct track coefficients under the agreed calibration. Verify reward probabilities, exposure rules, oracle regret, and feedback masking on small cases.
3. Compare the three policies at the four planned observation rates over catalog sizes and random seeds. Save configurations, curves with seed variability, and diagnostics for the final report.

As of this entry, the track reward model, sparse feedback updates, and track-level policy comparisons are pending. The baseline and preprocessing commands are in the [workspace README](../README.md).
