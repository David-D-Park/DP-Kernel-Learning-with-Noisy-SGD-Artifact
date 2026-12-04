"""Render the six-size Figure 10 from the completed without-replacement interval table."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
sizes = 2 ** np.arange(8, 14)
styles = [
    ("Alg1", "Alg. 1", "#0072B2"), ("Alg2", "Alg. 2", "#56B4E9"),
    ("OutPert", "OutPert", "#E69F00"), ("Ridge", "Ridge", "#009E73"),
    ("ObjPert", "ObjPert", "#D55E00"),
]
with (root / "paper/intervals.csv").open() as stream:
    rows = list(csv.DictReader(stream))

fig, ax = plt.subplots(figsize=(6.4, 4.6))
for method, label, color in styles:
    cells = sorted((r for r in rows if r["method"] == method and int(r["n"]) in sizes),
                   key=lambda r: int(r["n"]))
    assert [int(r["n"]) for r in cells] == sizes.tolist()
    assert all(int(r["repetitions"]) == 30 for r in cells)
    mean = np.array([float(r["mean"]) for r in cells])
    band = np.array([float(r["half_width_95"]) for r in cells])
    slope = np.polyfit(np.log(sizes), np.log(mean), 1)[0]
    if method == "Alg1":
        anchor = mean[0]
    # The two SGD curves coincide. A larger dark marker exposes both at the same coordinates.
    ax.plot(sizes, mean, "o-", color=color, markersize=6.5 if method=="Alg1" else 4.5,
            label=f"{label} (slope {slope:.2f})")
    ax.fill_between(sizes, mean-band, mean+band, color=color, alpha=.2, edgecolor="none")

for exponent, style, label in [(.75, "k--", r"$n^{-3/4}$"), (.8, "k:", r"$n^{-4/5}$")]:
    ax.plot(sizes, anchor*(sizes/sizes[0])**(-exponent), style, alpha=.7, label=label)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(sizes, [rf"$2^{{{k}}}$" for k in range(8,14)])
ax.set(xlabel="Training sample size n", ylabel="Excess prediction MSE")
ax.grid(True, which="both", alpha=.25)
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
for ext in ("pdf","png"):
    fig.savefig(root / "paper" / f"figure10_256_8192.{ext}", dpi=220)
plt.close(fig)
