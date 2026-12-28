"""Static plots and interactive lab generated from the same numeric artifacts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from .experiment import METHODS

NAMES = ["Random", "Max uncertainty", "Upper confidence bound", "Hybrid (1 + 4)"]
COLORS = ["#52688b", "#008172", "#b45129", "#7652b7"]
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
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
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


def region_plot(paired, out):
    rows = paired[paired.budget == 60]
    names = rows.split.unique()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    fig.subplots_adjust(left=.105, right=.98, bottom=.16, top=.73, wspace=.28)
    fig.text(.035, .92, "What changes when an entire strip is hidden?", weight="bold", fontsize=18)
    fig.text(.035, .835, "60 observed points    /    20 paired starts per split    /    Each strip has its own pool maximum",
             color="#526474", fontsize=11)

    def matrix(key):
        return rows.pivot(index="split", columns="method", values=key).loc[names, list(METHODS)].to_numpy()

    mae, hits, eligible = matrix("mae"), matrix("new_hits"), matrix("initial_misses")
    rate = np.divide(hits, eligible, out=np.zeros_like(mae), where=eligible > 0)
    for ax, values, title, palette in zip(
        axes, [mae, rate], ["Holdout MAE (MeV)    /    lower is better",
                            "New hits among initial misses    /    higher is better"],
        [["#eaf5f0", "#f9d6ae", "#9e4825"], ["#edf0f5", "#71c6b1", "#006559"]]
    ):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        image = ax.imshow(values, cmap=LinearSegmentedColormap.from_list("score", palette),
                          aspect="auto", interpolation="nearest")
        for (i, j), value in np.ndenumerate(values):
            label = f"{value:.4f}" if values is mae else f"{hits[i,j]}/{eligible[i,j]}"
            ax.text(j, i, label, ha="center", va="center", weight="bold",
                    color="white" if image.norm(value) > .8 else INK)
        ax.set(xticks=range(4), xticklabels=["Random", "Max σ", "UCB", "Hybrid"],
               yticks=range(6), yticklabels=["Scattered", *names[1:]])
        ax.tick_params(length=0, pad=7)
        ax.axhline(.5, color="white", lw=4)
        ax.spines[:].set_visible(False)
    fig.text(.035, .026, "Z1 to Z5 span consecutive bands of target position, from left to right. The same scan is reused throughout.",
             color="#526474", fontsize=10)
    fig.savefig(out / "regions.png", dpi=150, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


def _case(scan, partition, summary, grid, paired):
    payload = {
        "sites": scan[["z_um", "astig_um", "energy_mev"]].to_numpy().round(7).tolist(),
        "test": partition.query("role == 'test'").point_id.tolist(),
        "curves": {},
        "maps": {},
        "pairs": {},
    }
    for method in METHODS:
        rows = summary[summary.method == method]
        payload["curves"][method] = rows[["budget", "mae", "mae_sd", "rmse", "hit_rate", "gap"]].round(8).values.tolist()
        payload["pairs"][method] = paired[paired.method == method].round(8).to_dict("records")
        frames = []
        for _, part in grid[grid.method == method].groupby("budget", sort=True):
            frames.append({
                "pred": part.pred_mev.round(7).tolist(), "std": part.std_mev.round(7).tolist(),
                "seen": part[part.status == "seen"].point_id.tolist()
            })
        payload["maps"][method] = frames
    return payload


def render(scan, tables, out):
    plots(tables, out)
    region_plot(tables["paired"], out)
    payload = {}
    for name, paired in tables["paired"].groupby("split", sort=False):
        frames = []
        for kind in ("split", "summary", "grid"):
            if name == "scattered":
                frames.append(tables[kind])
            else:
                blocked = tables[f"blocked_{kind}"]
                frames.append(blocked[blocked.split == name])
        payload[name] = _case(scan, *frames, paired)
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    html = template.replace("__PAYLOAD__", json.dumps(payload, allow_nan=False, separators=(",", ":")))
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")
