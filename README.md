# EECS 453 contextual bandits for track recommendation

This project studies how feedback availability affects Random, Segment TS (Pessimistic), and per-arm Linear TS (Pessimistic). The workspace contains Deezer's playlist baseline and a KGRec-music track pilot with complete eligible feedback.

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

## Run the KGRec track baseline

Run from the project root after preprocessing. Calibration is shared by the smoke and pilot runs. The calibration command creates the default JSON on a fresh workspace. Use the saved calibration if that file already exists and choose fresh output directories when rerunning the smoke or pilot.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -W error::RuntimeWarning -m kgrec.track_model
.venv/bin/python -W error::RuntimeWarning -m unittest discover -s tests -v

.venv/bin/python -W error::RuntimeWarning -m experiments.kgrec_baseline \
  --catalog-size 24 --users-per-round 8 --rounds 5 --seed 453 \
  --output results/kgrec/track-baseline-smoke
.venv/bin/python -W error::RuntimeWarning -m experiments.kgrec_baseline \
  --catalog-size 24 --users-per-round 8 --rounds 5 --seed 453 \
  --output results/kgrec/track-baseline-smoke-repeat
.venv/bin/python -W error::RuntimeWarning tests/verify_track_runs.py \
  results/kgrec/track-baseline-smoke --repeat results/kgrec/track-baseline-smoke-repeat

.venv/bin/python -W error::RuntimeWarning -m experiments.kgrec_baseline \
  --catalog-size 100 --users-per-round 100 --rounds 100 --seed 453 \
  --output results/kgrec/track-baseline
.venv/bin/python -W error::RuntimeWarning tests/verify_track_runs.py results/kgrec/track-baseline
```

The synthetic environment uses `theta_i = [alpha * v_i, b]` with `alpha = log(4) / 0.5`. The shared intercept sets a 10% mean latent response probability over all 38,618,172 eligible user–track pairs. Policies receive their own contexts or segment IDs and the eligible simulated labels. KGRec's held-out positives are used only for a ranking check against sampled eligible unlabeled tracks.

Pinned Deezer code computes the 12-slot carousel oracle and draws one independent latent Bernoulli outcome per slot, retaining the first success. Both track TS policies train through the first positive, or on the first three zero labels when there is no positive. The track-only adapter corrects the zero-row detection and shuffles each user's first three recommendations within their own row. The paper's Section 2.4 instead includes all initially visible slots after an early positive. Milestone 2 uses the early stopping convention specified in its design. Pessimistic refers to the priors. Updates exclude unseen slots. [Pinned Deezer policies](https://github.com/deezer/carousel_bandits/blob/d98ff3b7dd1e19e102f52de147e53ae6339b9f5a/policies.py) · [Deezer paper](https://arxiv.org/abs/2009.06546).

Each run saves the catalog and settings in `config.json`, the common user draws in `user_schedule.npy`, the realized rewards, oracle, and feedback counts in `per_round.json`, the regret curves in `cumulative_regret.json`, aggregate diagnostics in `summary.json`, and a plot. See the [Milestone 2 handoff](log/2026-12-09-milestone-2-track-baseline.md) for actual results and verification evidence.
