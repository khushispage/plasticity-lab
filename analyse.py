"""Read the saved logs, then make the results table and graphs.

Usage: python analyse.py            (or: python analyse.py --out results_quick)
"""
import argparse, csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TOO_LOW = 0.80   # struggle point: 5-task average accuracy falls below this
WINDOW = 5
STYLE = {        # name on graph, colour, line style
    "no_fix": ("No fix (baseline)", "#D85A30", "-"),
    "frozen": ("Frozen (stops learning)", "#777777", ":"),
    "refresh": ("Refresh", "#0F6E56", "-"),
    "wake_up": ("Wake up", "#534AB7", "--"),
    "partial_restart": ("Partial restart", "#BA7517", "-."),
}


def load(out, method, column):
    """Table of numbers: one row per seed, one column per task."""
    files = sorted((Path(out) / "logs" / method).glob("seed_*/metrics.csv"))
    return np.array([[float(r[column]) for r in csv.DictReader(open(f))] for f in files])


def struggle_point(scores):
    """Number of task changes before the 5-task average gets too low (None = never)."""
    for i in range(len(scores) - WINDOW + 1):
        if scores[i:i + WINDOW].mean() < TOO_LOW:
            return i + WINDOW - 1
    return None


def main(out):
    out = Path(out)
    methods = [m for m in STYLE if (out / "logs" / m).exists()]
    rows = []
    for m in methods:
        acc, sleep = load(out, m, "accuracy"), load(out, m, "sleeping_fraction")
        last = acc[:, -10:].mean(1)              # one number per seed
        points = [struggle_point(s) for s in acc]
        hit = [p for p in points if p is not None]
        rows.append({
            "method": m, "seeds": len(acc),
            "first_task_accuracy": f"{acc[:, 0].mean():.3f}",
            "last_10_tasks_accuracy": f"{last.mean():.3f}",
            "spread_between_seeds_sd": f"{last.std(ddof=1):.3f}",
            "worst_seed": f"{last.min():.3f}",
            "sleeping_cells_at_end": f"{sleep[:, -1].mean():.3f}",
            "seeds_that_struggled": f"{len(hit)}/{len(points)}",
            "median_struggle_point": f"{np.median(hit):g}" if len(hit) == len(points) else
                                     ("never" if not hit else "not all struggled"),
            "seconds_per_run": f"{load(out, m, 'seconds').sum(1).mean():.1f}",
        })
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    for r in rows:
        print("  ".join(f"{k}={v}" for k, v in r.items()))

    for column, title, name in [
        ("accuracy", "Can it still learn the newest task?", "accuracy.png"),
        ("sleeping_fraction", "How many brain cells are sleeping?", "sleeping_cells.png")]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for m in methods:
            label, colour, line = STYLE[m]
            y = 100 * load(out, m, column)
            x = np.arange(1, y.shape[1] + 1)
            ax.plot(x, y.mean(0), color=colour, ls=line, lw=2, label=label)
            ax.fill_between(x, y.min(0), y.max(0), color=colour, alpha=0.10, lw=0)
        if column == "accuracy":
            ax.axhline(100 * TOO_LOW, color="black", lw=0.8, ls=(0, (2, 4)), label="Too-low line (80%)")
        ax.set(title=title, xlabel="Task number (labels change every task)",
               ylabel="Correct (%)" if column == "accuracy" else "Sleeping cells (%)", ylim=(0, 104))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
        fig.text(0.99, 0.01, "Line = average, shading = lowest to highest seed", ha="right", fontsize=8)
        fig.savefig(out / name, dpi=150, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    main(ap.parse_args().out)
