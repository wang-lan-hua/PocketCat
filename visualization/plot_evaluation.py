"""Plot OOD and EC comparisons from the unified evaluation tables."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_summary(rows, groups, labels, xlabel, destination):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, layout="constrained")
    for ax, (task, title) in zip(axes, [("kcat", r"$k_{\rm cat}$"), ("km", r"$K_{\rm m}$")]):
        table = rows[rows.task.eq(task)]
        for label, model in table.groupby("model_label", sort=False):
            entries = model.set_index("group").reindex(groups)
            counts = entries["n"].where(entries["n"].ge(2))
            values = entries["r2"].where(counts.notna()).to_numpy()
            ax.plot(np.arange(len(groups)), values, marker="o", markersize=3.5, label=label)
        ax.axhline(0, color="0.7", linewidth=0.8)
        ax.set_title(title)
        ax.set_xticks(np.arange(len(groups)), labels)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color="0.88", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"$R^2$")
    handles = {}
    for ax in axes:
        artists, names = ax.get_legend_handles_labels()
        handles.update(zip(names, artists))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(destination.with_suffix(".svg"))
    fig.savefig(destination.with_suffix(".png"), dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--output", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ood = pd.read_csv(args.metrics / "ood_summary.csv")
    ec = pd.read_csv(args.metrics / "ec_summary.csv")
    plot_summary(ood[ood.reference.eq("train_val")],
        ["exact_unseen", "cluster_99", "cluster_80", "cluster_60", "cluster_40"],
        ["Exact", "99%", "80%", "60%", "40%"], "Unseen relative to train and validation",
        args.output / "ood_comparison")
    plot_summary(ec, list("1234567"), list("1234567"), "EC class", args.output / "ec_comparison")


if __name__ == "__main__":
    main()
