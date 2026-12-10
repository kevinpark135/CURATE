# Main experiment results

The completed main experiment covers 100, 500, 1,000, and 2,500 tracks, four observation rates, and five matched seeds. All 80 settings completed 500 rounds with 100 user draws per round. The published tables contain per-seed values and seed-level 95% Student t intervals at rounds 100, 250, and 500. The raw per-run artifacts and earlier baselines are local. The [calibration](kgrec/track-calibration.json) is the shared input for reproduction.

| Catalogs | Settings | Final regret per session | Data |
| --- | ---: | --- | --- |
| 100, 500, 1,000 | 60 | [PNG](main-experiment/final_regret.png) · [PDF](main-experiment/final_regret.pdf) | [Summary](main-experiment/summary.csv) · [Per-seed values](main-experiment/per_seed.csv) · [Timing](main-experiment/timings.csv) · [Manifest](main-experiment/manifest.json) |
| 2,500 | 20 | [PNG](main-experiment-2500/final_regret.png) · [PDF](main-experiment-2500/final_regret.pdf) | [Summary](main-experiment-2500/summary.csv) · [Per-seed values](main-experiment-2500/per_seed.csv) · [Timing](main-experiment-2500/timings.csv) · [Manifest](main-experiment-2500/manifest.json) |

In the 2,500-track results, the 95% intervals for the paired Linear-minus-Segment TS regret difference at round 500 included zero at every observation rate. At 10% observation, the mean difference was −0.00336 regret per session, with a 95% interval of [−0.00808, 0.00135]. The ordering at this catalog size therefore remains uncertain in these five seeds.
