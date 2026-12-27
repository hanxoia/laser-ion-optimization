"""Static plots and interactive lab generated from the same numeric artifacts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from .experiment import METHODS

NAMES = ["Random", "Max uncertainty", "Upper confidence bound"]
COLORS = ["#52688b", "#008172", "#b45129"]
PALETTE = ["#201935", "#443982", "#256796", "#109298", "#79c698", "#fae282"]
INK = "#172a39"


def plots(tables, out):
    summary = tables["summary"]
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#ccd5dc", "xtick.color": "#526474", "ytick.color": "#526474",
        "axes.labelcolor": INK, "text.color": INK, "axes.titlecolor": INK,
    })
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.subplots_adjust(bottom=.25, top=.8, wspace=.25)
    for axis, key, title in zip(axes, ["mae", "hit_rate"],
                                 ["Holdout MAE (MeV)", "Pool maximum found (%)"]):
        for method, color, name in zip(METHODS, COLORS, NAMES):
            rows = summary[summary.method == method]
            y = rows[key] * (100 if key == "hit_rate" else 1)
            axis.plot(rows.budget, y, color=color, marker="o", ms=4, lw=2, label=name)
            if key == "mae":
                axis.fill_between(rows.budget, y - rows.mae_sd, y + rows.mae_sd,
                                  color=color, alpha=.10, lw=0)
        axis.set_xticks(np.arange(30, 91, 10))
        axis.set(xlim=(29, 91), xlabel="Observed grid points")
        axis.grid(axis="y", color="#e5ebef")
        axis.set_title(title, loc="left", weight="bold", fontsize=14, pad=10)
    fig.text(.122, .95, "20 paired starts    /    29 fixed holdout points    /    Shading = ±1 SD across starts",
             fontsize=11, color="#526474")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(out / "curves.png", dpi=155, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)

    grid = tables["grid"]
    sample = grid[(grid.budget == 60) & (grid.method == "uncertainty")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.65))
    fig.subplots_adjust(wspace=.28, bottom=.16, top=.765, left=.07, right=.988)
    fig.text(.058, .94, "Proton energy across the scan", weight="bold", fontsize=18)
    fig.text(.985, .946, "MAX UNCERTAINTY     /     60 OBSERVED     /     SEED 0", ha="right",
             color="#007762", weight="bold")
    fig.text(.058, .855, "Ring = held out    ·    Cross = observed    ·    Energy and absolute error in MeV",
             color="#526474")
    cmap = LinearSegmentedColormap.from_list("ion", PALETTE)
    for ax, field, label in zip(axes, ["energy_mev", "pred_mev", "abs_error_mev"],
                                ["Archived survey", "GP posterior mean", "Absolute error"]):
        err = field == "abs_error_mev"
        obj = ax.imshow(sample[field].to_numpy().reshape(11, 13), origin="lower",
                        vmin=0, vmax=1.5 if err else 2.4, aspect="auto",
                        interpolation="nearest", cmap="magma" if err else cmap)
        for group, marker in [("test", "o"), ("seen", "+")]:
            ids = sample[sample.status == group].point_id.to_numpy()
            kwargs = {"facecolor": "none", "edgecolors": "white"} if marker == "o" else {"c": "white"}
            ax.scatter(ids % 13, ids // 13, s=32, marker=marker, linewidths=.9, **kwargs)
        ax.set_title(label, loc="left", fontsize=12, pad=8, weight="bold")
        ax.set(xticks=[0, 3, 6, 9, 12], xticklabels=[-200, -100, 0, 100, 200],
               yticks=[0, 5, 10], yticklabels=[-2, 0, 2], xlabel="Target position (µm)")
        ax.tick_params(length=0)
        bar = fig.colorbar(obj, ax=ax, fraction=.047, pad=.035)
        bar.outline.set_visible(False)
    axes[0].set_ylabel("Astigmatism (µm)")
    fig.savefig(out / "maps.png", dpi=155, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def render(scan, tables, out):
    plots(tables, out)
    payload = {
        "sites": scan[["z_um", "astig_um", "energy_mev"]].to_numpy().round(7).tolist(),
        "test": tables["split"].query("role == 'test'").point_id.tolist(),
        "curves": {},
        "maps": {},
    }
    for method in METHODS:
        summary = tables["summary"]
        rows = summary[summary.method == method]
        payload["curves"][method] = rows[["budget", "mae", "mae_sd", "rmse", "hit_rate", "gap"]].round(8).values.tolist()
        grid = tables["grid"]
        frames = []
        for _, part in grid[grid.method == method].groupby("budget", sort=True):
            frames.append({
                "pred": part.pred_mev.round(7).tolist(), "std": part.std_mev.round(7).tolist(),
                "seen": part[part.status == "seen"].point_id.tolist()
            })
        payload["maps"][method] = frames
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    html = template.replace("__PAYLOAD__", json.dumps(payload, allow_nan=False, separators=(",", ":")))
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")
