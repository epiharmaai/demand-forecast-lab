"""Render the first 56 test days of the stress scenario."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    directory = Path("results")
    with (directory / "weaker_promo_lift.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))[:56]

    x = list(range(1, len(rows) + 1))

    def column(key):
        return [float(row[key]) for row in rows]

    actual = column("orders")
    promotional_indices = [i for i, row in enumerate(rows) if row["promotion"] == "1"]
    plt.rcParams.update({"svg.hashsalt": "demand-forecast-lab", "font.size": 10})
    fig, axis = plt.subplots(figsize=(10.5, 3.7), layout="constrained")
    axis.set_title("When promotions stop lifting demand as much", loc="left", fontweight="bold")
    axis.fill_between(x, column("lo90"), column("hi90"), color="#dbeafe", label="Nominal 90% interval")
    axis.plot(x, column("forecast"), color="#2563eb", linewidth=1.6, label="Model forecast")
    axis.plot(x, actual, color="#172554", linewidth=1.1, label="Actual orders")
    axis.scatter([x[i] for i in promotional_indices], [actual[i] for i in promotional_indices],
                 color="#b45309", s=32, label="Promotion day", zorder=5)
    axis.set(xlabel="Day of held-out test", ylabel="Orders", xlim=(1, len(rows)))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False)
    fig.savefig(directory / "holdout.svg", metadata={"Date": None})


if __name__ == "__main__":
    main()
