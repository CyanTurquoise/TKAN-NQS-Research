"""Plot complete short-run energy curves against recorded L10 references."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
mpl.rcParams.update(
    {
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.linewidth": 0.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
    }
)


COLORS = {
    "curve": "#0F4D92",
    "former_1": "#9A4D8E",
    "former_2": "#6F63A6",
    "research_1": "#B64342",
    "research_2": "#D07B52",
}

PLOT_LABELS = {
    "Former H128 zero-feature control": "Former H128 zero-feature",
    "Former H128 Neel arm": "Former H128 Neel",
    "SSE-QMC L10 PBC (refined)": "SSE-QMC (L10)",
    "Best former local single-seed record": "Former local best (unmatched)",
    "Hu et al. variance-extrapolated VMC, L10 torus": "Hu VMC p->infinity (L10)",
    "Gong et al. extrapolated DMRG, L10 torus": "Gong DMRG-infinity (L10)",
}


def read_training(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [int(row["step"]) for row in rows], [float(row["energy_per_site"]) for row in rows]


def draw_panel(ax, system, title, run_root, benchmarks):
    steps, energies = read_training(run_root / system / "training.csv")
    ax.plot(
        steps,
        energies,
        color=COLORS["curve"],
        marker="o",
        markersize=3.5,
        linewidth=1.6,
        label="Snake TKAN (mean, n=100)",
        zorder=3,
    )
    former_index = 0
    research_index = 0
    for benchmark in benchmarks[system]:
        is_research = benchmark["kind"] == "research"
        if is_research:
            research_index += 1
            color = COLORS[f"research_{research_index}"]
            linestyle = ":" if research_index == 1 else (0, (1, 1, 4, 1))
        else:
            former_index += 1
            color = COLORS[f"former_{former_index}"]
            linestyle = "--" if former_index == 1 else "-."
        ax.axhline(
            benchmark["energy_per_site"],
            color=color,
            linestyle=linestyle,
            linewidth=1.0,
            alpha=0.9,
            label=PLOT_LABELS[benchmark["label"]],
            zorder=1,
        )
    ax.set_title(title, pad=5)
    ax.set_xlabel("VMC update")
    ax.set_ylabel("Mean energy per site")
    ax.set_xticks(steps)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.5, alpha=0.7)
    ax.legend(fontsize=5.2, loc="center right", bbox_to_anchor=(0.99, 0.50))

    inset = ax.inset_axes((0.07, 0.49, 0.37, 0.31))
    inset.plot(
        steps,
        energies,
        color=COLORS["curve"],
        marker="o",
        markersize=2.2,
        linewidth=1.0,
    )
    span = max(energies) - min(energies)
    padding = 0.2 * span
    inset.set_ylim(min(energies) - padding, max(energies) + padding)
    inset.set_xticks((steps[0], steps[len(steps) // 2], steps[-1]))
    inset.tick_params(labelsize=5, length=2)
    inset.set_title("Training-scale zoom", fontsize=5.5, pad=2)
    inset.grid(axis="y", color="#D8D8D8", linewidth=0.4, alpha=0.7)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("figures/energy_vs_steps"))
    return parser.parse_args()


def main():
    args = parse_args()
    benchmarks = json.loads((Path(__file__).parent / "benchmarks.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.9), constrained_layout=True)
    draw_panel(
        axes[0],
        "heisenberg",
        "Square Heisenberg, L=10",
        args.run_root,
        benchmarks,
    )
    draw_panel(
        axes[1],
        "j1j2",
        "Square J1-J2, J2/J1=0.5, L=10",
        args.run_root,
        benchmarks,
    )
    axes[0].text(-0.14, 1.04, "a", transform=axes[0].transAxes, fontweight="bold", fontsize=9)
    axes[1].text(-0.14, 1.04, "b", transform=axes[1].transAxes, fontweight="bold", fontsize=9)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
