# CURATE

CURATE adapts Deezer's carousel recommender from playlists to KGRec-music tracks. It compares Random, pessimistic Segment Thompson Sampling, and pessimistic per-arm Linear Thompson Sampling. The [main experiment results](results/README.md) cover four catalog sizes and four feedback observation rates. Earlier baseline and pilot outputs are retained locally.

## Environment and data

Use Python 3.9.6 for the environment used to produce the saved baselines. In VS Code, select `.venv/bin/python` as the interpreter.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
git clone https://github.com/deezer/carousel_bandits.git vendor/carousel_bandits
git -C vendor/carousel_bandits checkout d98ff3b7dd1e19e102f52de147e53ae6339b9f5a
```

The Deezer checkout includes the nine-user sample and all 862 playlists. To use the full pool, place `user_features.csv` in `vendor/carousel_bandits/data/` or symlink it there. An existing checkout of the same commit can be selected with `--deezer-dir`. The runner verifies the source revision, tracked simulation files, and published data checksums. [Deezer source](https://github.com/deezer/carousel_bandits/tree/d98ff3b7dd1e19e102f52de147e53ae6339b9f5a), [Deezer data](https://zenodo.org/records/4048678).

Download `KGRec-dataset.zip` to `data/kgrec/`. The released archive has MD5 `aedb66d1c2bbb9b65756ee7126e0e49b`. Preprocessing reads the ZIP directly. The music file is named `implicit_lf_dataset.csv` in the release and has tab-separated `user_id`, `track_id`, `1` columns with no header. [KGRec-music data](https://doi.org/10.34810/DATA444).

## Run the playlist baseline

```bash
.venv/bin/python experiments/deezer_baseline.py --user-pool small \
  --users-per-round 9 --rounds 100 --seed 453 --output results/deezer-small-rerun

.venv/bin/python experiments/deezer_baseline.py --user-pool full \
  --users-per-round 1000 --rounds 100 --seed 453 --output results/deezer-full-pool-rerun
```

Each run writes `config.json`, `cumulative_regret.json`, and `cumulative_regret.png` to a new directory. The full-pool configuration samples with replacement from all 974,960 profiles. It uses 1,000 draws per round for workstation runtime. Set `--users-per-round 20000` for Deezer's default batch size.

The saved full-pool run in `results/deezer-full-pool/` produced final cumulative regrets of 65,520.952 for Random, 28,356.952 for Segment TS (Pessimistic), and 47,883.952 for Linear TS (Pessimistic).

The original code uses 12 carousel slots, 3 initially visible slots, a Beta(1, 99) prior for Segment TS, and an initial intercept mean of −5 for Linear TS. The playlist simulation reports cumulative oracle expected reward minus realized simulated reward. A round can have negative measured regret because the realized reward is random. The runner verifies the saved regret increments against the oracle and realized reward arrays from the upstream run.

## Prepare KGRec-music inputs

```bash
.venv/bin/python kgrec/preprocess.py --archive data/kgrec/KGRec-dataset.zip \
  --max-tags 64 --segments 20 --holdout-fraction 0.2 --seed 453 --output results/kgrec/prepared
```

- Track features use binary indicators for the most common case-folded tags by track frequency, followed by row L2 normalization. Vocabulary fitting uses catalog metadata. The `usable_tracks` mask flags tracks with at least one retained tag.
- A seeded, within-user split divides observed positive interactions into profile and holdout pairs. User profiles average the usable track features of profile positives and are L2-normalized. K-means uses those profiles and produces zero-based segment IDs. A column of ones is appended after clustering for Deezer's intercept.
- `features.npz` saves the vocab, user and track IDs, contexts, track features, segment labels, and the two positive-pair arrays. Pairs use zero-based row indices into the ID arrays. The JSON records preprocessing parameters, data coverage, and package versions. Tracks without retained tags remain identifiable by their zero feature rows and the mask.

The published archive yielded 5,199 users, 8,640 tracks, and 751,531 observed positives. It has 401 tracks with absent tag files and 311 with empty tag files. The 64-tag vocabulary represents 7,428 tracks. The split yielded 603,313 profile pairs and 148,218 held-out pairs.

On the verified macOS setup, scikit-learn emitted matrix multiplication warnings during K-means. The final cluster centers and inertia were finite. The resulting inputs passed the baseline validation tests.

## Run the KGRec track baseline

Run from the project root after preprocessing. Generate a calibration for your local feature archive and reuse it for the smoke test and pilot. The checked-in calibration records the original run. Each command that writes results uses a new directory or file under `results/local/`.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -W error::RuntimeWarning -m kgrec.track_model \
  --output results/local/track-calibration.json
.venv/bin/python -W error::RuntimeWarning -m unittest discover -s tests -v

.venv/bin/python -W error::RuntimeWarning -m experiments.kgrec_baseline \
  --calibration results/local/track-calibration.json \
  --catalog-size 24 --users-per-round 8 --rounds 5 --seed 453 \
  --output results/local/track-baseline-smoke
.venv/bin/python -W error::RuntimeWarning -m experiments.kgrec_baseline \
  --calibration results/local/track-calibration.json \
  --catalog-size 24 --users-per-round 8 --rounds 5 --seed 453 \
  --output results/local/track-baseline-smoke-repeat
.venv/bin/python -W error::RuntimeWarning tests/verify_track_runs.py \
  results/local/track-baseline-smoke --repeat results/local/track-baseline-smoke-repeat

.venv/bin/python -W error::RuntimeWarning -m experiments.kgrec_baseline \
  --calibration results/local/track-calibration.json \
  --catalog-size 100 --users-per-round 100 --rounds 100 --seed 453 \
  --output results/local/track-baseline
.venv/bin/python -W error::RuntimeWarning tests/verify_track_runs.py results/local/track-baseline
```

The synthetic environment uses `theta_i = [alpha * v_i, b]` with `alpha = log(4) / 0.5`. The shared intercept sets a 10% mean latent response probability over all 38,618,172 eligible user–track pairs. Policies receive their own contexts or segment IDs and the eligible simulated labels. KGRec's held-out positives are used only for a ranking check against sampled eligible unlabeled tracks.

Pinned Deezer code computes the 12-slot carousel oracle and draws one independent latent Bernoulli outcome per slot, retaining the first success. Both track TS policies train through the first positive, or on the first three zero labels when there is no positive. The track-only adapter detects the positive in the binary rewards before converting labels for Linear TS and shuffles each user's first three recommendations within their own row. The paper's Section 2.4 includes all initially visible slots after an early positive. The track pilot uses first-success stopping for updates. Pessimistic refers to the priors. Updates exclude unseen slots. [Pinned Deezer policies](https://github.com/deezer/carousel_bandits/blob/d98ff3b7dd1e19e102f52de147e53ae6339b9f5a/policies.py) · [Deezer paper](https://arxiv.org/abs/2009.06546).

## Saved track pilot

Seed 453 selected 100 tracks and drew 100 user sessions each round for 100 rounds at `q = 1.0`. The fitted intercept was −3.376894, and the mean pair probability in the sampled catalog was 0.099208. The three policies shared the same user schedule and catalog. [Calibration](results/kgrec/track-calibration.json)

| Policy | Final cumulative regret | Realized clicks |
| --- | ---: | ---: |
| Linear TS (Pessimistic) | 625.891 | 8,373 |
| Segment TS (Pessimistic) | 1,024.891 | 7,974 |
| Random | 1,817.891 | 7,181 |

The 12 regression tests cover calibration, catalog-limited oracle rewards, carousel updates, and upstream policy corrections. The two same-seed smoke runs matched for the user schedule, diagnostics, regret curves, and plot. The pilot and verifier checked regret against round-level oracle and reward totals. The synthetic environment shares Linear TS's logistic form, which may favor that learner with enough feedback. The ordering is specific to this single-seed simulation.

## Run the sparse feedback pilot

`--feedback-rate` accepts values from 0 to 1 and defaults to 1. The original cascade determines eligibility through the first click or through the first three slots on a no-click row. A separate per-policy stream independently retains each eligible positive or zero label with probability `q`. The TS policies receive a Boolean observation mask and labels with every hidden or unseen slot replaced by a sentinel. They train only on observed entries. Realized regret uses the original session reward even when the positive label is hidden. At `q = 0`, both learners retain their initial state. Each run saves counts and retention rates by label type alongside regret. [Method and verification](log/2026-12-09-04.md)

The following commands use the checked-in [calibration](results/kgrec/track-calibration.json) and its matching preprocessed features. The four rates share the saved Milestone 2 pilot's catalog, schedule, and original RNG seeds. Use fresh output paths under `results/local/` for reruns.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -W error::RuntimeWarning -m unittest discover -s tests -v

smoke=results/local/sparse-feedback-smoke
for spec in 0:q000 1:q100 .25:q025 .25:q025-repeat; do
  .venv/bin/python -W error::RuntimeWarning -m experiments.kgrec_baseline \
    --catalog-size 24 --users-per-round 8 --rounds 5 --seed 453 \
    --feedback-rate "${spec%:*}" --output "$smoke/${spec#*:}"
done
.venv/bin/python -W error::RuntimeWarning tests/verify_track_runs.py "$smoke/q100" \
  --compare "$smoke/q000" --compare "$smoke/q025"
.venv/bin/python -W error::RuntimeWarning tests/verify_track_runs.py "$smoke/q025" \
  --repeat "$smoke/q025-repeat"

pilot=results/local/sparse-feedback-pilot
for spec in 1:q100 .5:q050 .25:q025 .1:q010; do
  .venv/bin/python -W error::RuntimeWarning -m experiments.kgrec_baseline \
    --catalog-size 100 --users-per-round 100 --rounds 100 --seed 453 \
    --feedback-rate "${spec%:*}" --output "$pilot/${spec#*:}"
done
.venv/bin/python -W error::RuntimeWarning tests/verify_track_runs.py "$pilot/q100" \
  --compare "$pilot/q050" --compare "$pilot/q025" --compare "$pilot/q010"
.venv/bin/python -W error::RuntimeWarning -m experiments.summarize_sparse_feedback "$pilot"
```

With the original local Milestone 2 artifacts available, add `--reference results/kgrec/track-baseline-smoke` to the `q100` smoke verification or `--reference results/kgrec/track-baseline` to the full pilot verification. The recorded runs passed both exact comparisons.

## Run the reduced main experiment

The approved sweep uses 100, 500 and 1,000 tracks, all four observation rates, seeds 453–457, and 500 rounds with 100 user draws each. Catalogs are nested within each seed. The runner uses one thread and runs cases sequentially. It verifies each configuration before publishing it. Running the same command again skips verified, unchanged outputs and quarantines incomplete runs.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -W error::RuntimeWarning -m unittest discover -s tests -v
.venv/bin/python -W error::RuntimeWarning -m experiments.run_main_experiment --benchmark
.venv/bin/python -W error::RuntimeWarning -m experiments.run_main_experiment
```

Add `--core-only` to run or resume the 100- and 500-track conditions first. Run without that flag to include the remaining 1,000-track cases. Use `--summary-only` to regenerate summaries from verified cases, or `--dry-run` to see the manifest. Results are local under `results/local/main-experiment/`. The runner saves wall time and peak RSS, per-seed and paired regret at rounds 100, 250 and 500, point estimates and seed-level 95% Student t intervals, and final regret figures in PNG and PDF.

Run `.venv/bin/python -W error::RuntimeWarning -m experiments.run_larger_catalog --catalog-size 2500` to add one larger nested catalog with the same seeds, rates, and horizon. Its 20 configurations and summary are saved separately under `results/local/main-experiment-2500/`. Repeat the command to resume verified runs.
