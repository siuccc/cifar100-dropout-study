"""Redraw the report's two-panel Figure 9 adaptation from the final GPU records."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=Path("figure9_cifar100.pdf"), type=Path)
    args = parser.parse_args()

    with (ROOT / "evidence/manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["status"] == "verified_complete"]

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(6.5, 2.48))
    rates = [0.1, 0.3, 0.5, 0.7, 1.0]

    for axis, panel, title in zip(axes, ("a", "b"), (
        "(a) Fixed physical width", "(b) Fixed expected active width"
    )):
        for split, label, line in (
            ("test", "Test", "o-"), ("train", "Train", "s--")
        ):
            grouped = [
                [float(row[f"{split}_error_pct"]) for row in rows
                 if row["panel"] == panel and float(row["keep"]) == rate]
                for rate in rates
            ]
            if any(len(group) != 3 for group in grouped):
                raise ValueError(f"Expected three formal runs per point in panel {panel}.")
            axis.errorbar(rates, [mean(group) for group in grouped],
                          yerr=[stdev(group) for group in grouped], fmt=line,
                          color="black", markerfacecolor="black" if split == "test" else "white",
                          linewidth=1.15, markersize=4, capsize=2, label=label)
        axis.set(title=title, xlabel="Retention probability p", xticks=rates,
                 xlim=(0.05, 1.05), ylim=(-3, 100), yticks=[0, 20, 40, 60, 80, 100])
        axis.grid(axis="y", linewidth=0.4, color="0.80")
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Classification error (%)")
    axes[1].legend(loc="lower left", frameon=False, fontsize=8)
    figure.tight_layout(pad=0.55, w_pad=1.0)
    figure.savefig(args.output, dpi=420, facecolor="white")


if __name__ == "__main__":
    main()
