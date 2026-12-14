"""Reproducible schematic for Section 2.12.2; NOT empirical thesis data.

Run from any directory with Python, NumPy, SciPy, and Matplotlib installed.
All five families are fitted by unweighted least squares to the same nine
synthetic anchors. The generating trajectory is exponential with a small
deterministic oscillation. It is deliberately illustrative, not a benchmark
for ranking model families. No points are digitised from Brumen et al.
"""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"
N_REF = 400.0
n = np.arange(80.0, 401.0, 40.0)
x = n / N_REF
y = 0.02 + 0.10 * np.exp(-(x - 0.2) / 0.40)
y += 0.0015 * np.sin(np.arange(len(x)) * 1.6)


def power(x, a, b, c):
    return c + a * x ** (-b)


def exponential(x, a, tau, c):
    return c + a * np.exp(-(x - 1) / tau)


def vap3(x, a, b, c):
    return np.exp(a + b / x + c * np.log(x))


specs = [
    ("Power", power, [0.02, 0.8, 0.0], ([0, 0.001, 0], [2, 5, 0.2])),
    ("Exponential", exponential, [0.01, 0.4, 0.02], ([0, 0.01, 0], [2, 5, 0.2])),
    ("VAP3", vap3, [-4, 0, -1], ([-15, -5, -5], [2, 5, 5])),
]
models = {}
metadata = {"data_type": "synthetic illustration", "n_ref": N_REF,
            "objective": "unweighted least squares on loss, all nine anchors",
            "models": {}}
for name, fun, initial, bounds in specs:
    result = least_squares(lambda p: fun(x, *p) - y, initial,
                           bounds=bounds, max_nfev=10000)
    assert result.success, (name, result.message)
    models[name] = lambda z, f=fun, p=result.x.copy(): f(z, *p)
    metadata["models"][name] = {
        "parameters": result.x.tolist(), "bounds": bounds,
        "training_rmse": float(np.sqrt(np.mean(result.fun ** 2)))}

log_slope, log_intercept = np.polyfit(np.log(x), y, 1)
constant = float(np.mean(y))
models["Logarithmic"] = lambda z: log_intercept + log_slope * np.log(z)
models["Constant"] = lambda z: np.full_like(np.asarray(z), constant)
metadata["models"]["Logarithmic"] = {"a": float(log_intercept), "b": float(log_slope)}
metadata["models"]["Constant"] = {"c": constant}

plt.rcParams.update({"font.family": "serif", "font.size": 11,
                     "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8.1, 4.8))
fig.subplots_adjust(left=0.105, right=0.98, bottom=0.15, top=0.91)
ax.axvspan(80, 400, color="#eff2f5", zorder=0)
ax.axhspan(-0.065, 0, color="#fcf1ee", zorder=0)
ax.axhline(0, color="#8a8a8a", lw=0.8)
ax.axvline(400, color="#737373", lw=1.0, linestyle=(0, (4, 4)))
grid = np.linspace(80, 1600, 1000)
styles = {"Power": ("#0072B2", "-"),
          "Exponential": ("#D55E00", (0, (6, 2))),
          "Logarithmic": ("#009E73", (0, (5, 2, 1, 2))),
          "Constant": ("#6b6b6b", (0, (2, 2))),
          "VAP3": ("#A3429D", (0, (7, 2, 2, 2)))}
for name, (color, style) in styles.items():
    ax.plot(grid, models[name](grid / N_REF), color=color, ls=style,
            lw=1.9, label=name)
ax.scatter(n, y, s=29, color="black", edgecolor="white", linewidth=0.5,
           zorder=5, label="Synthetic observations")
ax.set(xlim=(60, 1620), ylim=(-0.065, 0.145),
       xlabel=r"Training sample size $n$ (illustrative)",
       ylabel=r"Loss $L(n)$ (arbitrary units)")
ax.set_xticks([80, 400, 800, 1200, 1600])
ax.set_yticks([-0.04, 0, 0.04, 0.08, 0.12])
ax.grid(axis="y", color="#e5e5e5", lw=0.5)
ax.set_axisbelow(True)
ax.text(240, 1.035, "Fitting range", transform=ax.get_xaxis_transform(),
        ha="center", fontsize=10)
ax.text(1010, 1.035, "Extrapolation", transform=ax.get_xaxis_transform(),
        ha="center", fontsize=10)
ax.text(460, -0.057, "Negative loss: inadmissible", fontsize=9.5, color="#8c4639")
ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=1,
          facecolor="white", edgecolor="#cccccc", fontsize=9.5,
          handlelength=3.2, columnspacing=1.2)
fig.savefig(OUT / "learning_extrapolation_families.pdf")
fig.savefig(OUT / "learning_extrapolation_families.png", dpi=220)
plt.close(fig)
with (OUT / "source/learning_extrapolation_anchors.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["synthetic_sample_size", "synthetic_loss"])
    writer.writerows(zip(n, y))
(OUT / "source/learning_extrapolation_parameters.json").write_text(
    json.dumps(metadata, indent=2), encoding="utf-8")
print("Created vector PDF, PNG preview, synthetic anchors and fitted parameters.")
