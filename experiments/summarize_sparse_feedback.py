"""Summarize the four saved observation-rate pilot runs."""

import argparse
import csv
import json
import os
from pathlib import Path

from experiments.deezer_baseline import POLICIES


RUNS = ((1.0, "q100"), (.5, "q050"), (.25, "q025"), (.1, "q010"))


def summarize(root):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    curves_by_rate = {}
    fig, panels = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, layout="constrained")
    for (rate, folder), ax in zip(RUNS, panels.flat):
        path = root / folder
        config = json.loads((path / "config.json").read_text())
        if config["feedback_observation_probability"] != rate:
            raise ValueError(f"Unexpected observation rate in {folder}")
        curves = json.loads((path / "cumulative_regret.json").read_text())
        summary = json.loads((path / "summary.json").read_text())
        curves_by_rate[rate] = curves
        sessions = config["rounds"] * config["users_per_round"]
        for name, label in POLICIES.items():
            stats = summary[name]
            observed = stats["observed_positive_labels"] + stats["observed_zero_labels"]
            eligible = stats["eligible_positive_labels"] + stats["eligible_zero_labels"]
            rows.append({
                "rate": rate, "policy": label,
                "final_regret": stats["final_cumulative_regret"], "clicks": stats["realized_reward"],
                "click_rate": stats["realized_reward"] / sessions,
                "regret_per_session": stats["final_cumulative_regret"] / sessions,
                "eligible_labels": eligible, "observed_labels": observed,
                "achieved_rate": stats["achieved_observation_rate"],
                "positive_retention": stats["positive_retention_rate"], "zero_retention": stats["zero_retention_rate"],
            })
            ax.plot(range(1, config["rounds"] + 1), curves[name], label=label)
        ax.set_title(f"q = {rate:.0%}")
        ax.grid(alpha=.2)
    fig.suptitle("KGRec pilot at four feedback observation rates")
    for ax in panels[1, :]:
        ax.set_xlabel("Round")
    fig.supylabel("Cumulative regret")
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(root / "regret_by_round.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    rates = sorted(curves_by_rate)
    for name, label in POLICIES.items():
        ax.plot(rates, [curves_by_rate[rate][name][-1] for rate in rates], marker="o", label=label)
    ax.set_xticks(rates, [f"{rate:.0%}" for rate in rates])
    ax.set(xlabel="Target observation rate q", ylabel="Final cumulative regret",
           title="KGRec pilot after 100 rounds")
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(root / "final_regret_by_rate.png", dpi=180)
    plt.close(fig)

    with (root / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (root / "comparison.md").open("w") as stream:
        stream.write("# KGRec pilot comparison\n\n")
        stream.write("| Target q | Policy | Final regret | Clicks | Click rate | Regret/session | Eligible | Observed | Achieved q | Positive retention | Zero retention |\n")
        stream.write("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in rows:
            stream.write("| {rate:.0%} | {policy} | {final_regret:.3f} | {clicks:,} | {click_rate:.2%} | "
                         "{regret_per_session:.5f} | {eligible_labels:,} | {observed_labels:,} | {achieved_rate:.2%} | "
                         "{positive_retention:.2%} | {zero_retention:.2%} |\n".format(**row))
        stream.write("\nRandom's observation counts describe labels that would be available to a learner.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    summarize(parser.parse_args().pilot)
