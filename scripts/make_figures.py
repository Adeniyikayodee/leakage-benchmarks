#!/usr/bin/env python3
"""Build every figure. PLAN.md Phase 7.

Nothing under paper/figures/ is ever hand-edited. If a figure needs changing,
this script changes.

COLOUR. Three categorical slots, validated all-pairs for colour-vision
deficiency before use: worst CVD deltaE 9.2, worst normal-vision deltaE 24.0.
All three sit inside one lightness band, which is what makes them safe in
colour and useless in greyscale, so every series also carries a distinct line
style and marker and every line is directly labelled. Identity is never colour
alone. The aqua slot sits below 3:1 against the surface, and direct labels are
the declared relief for that.

Figure 1 is a provenance schematic and NOT a study-area map. A context map in
the first position tells a reviewer this is a case study, and it does so before
they have read a word.

Determinism: matplotlib stamps a wall-clock CreationDate into every PDF unless
told not to, which would make two identical rebuilds differ byte for byte.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import provclose as pc  # noqa: E402

FIGURE_DIR = REPO_ROOT / "paper" / "figures"
TABLES = REPO_ROOT / "outputs" / "tables"

# Validated categorical slots, in fixed order. Never cycled, never reassigned.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d8d7d3"
STATUS_CRITICAL = "#d03b3b"

FIGURES = {
    1: "provenance closure and redundancy, schematic",
    2: "S1 redundancy sweep against k and phi, with the seed-noise band",
    3: "R1 extent ladder with the L1 literature sample overlaid",
    4: "R3 ablation ladder and R2 within-basin against transfer, per basin",
    5: "reporting decision tree",
}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pc.determinism.apply()
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300,
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.labelcolor": INK,
        "lines.linewidth": 2.0, "lines.markersize": 5,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    return plt


def load(name: str) -> list[dict]:
    path = TABLES / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; run its experiment first")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


def save(fig, number: int, plt):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURE_DIR / f"fig{number}.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", **pc.determinism.savefig_kwargs())
    plt.close(fig)
    print(f"  wrote {out.relative_to(REPO_ROOT)}")
    return out


# --------------------------------------------------------------------------

def figure_1(plt):
    """Provenance schematic. Deliberately not a map."""
    from matplotlib.patches import FancyArrowPatch, Rectangle

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.1),
                                 gridspec_kw={"width_ratios": [1.3, 1]})
    fig.subplots_adjust(wspace=0.32)
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off"); ax.grid(False)

    def box(a, x, y, w, h, label, edge, fill="white", style="-"):
        a.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge,
                              linewidth=1.4, linestyle=style, zorder=2))
        a.text(x + w / 2, y + h / 2, label, ha="center", va="center",
               fontsize=7.5, color=INK, zorder=3)

    def arrow(a, p, q, colour=MUTED, style="-"):
        a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9,
                                    color=colour, linewidth=1.0, linestyle=style,
                                    shrinkA=2, shrinkB=2, zorder=1))

    ax.set_title("a  the declared provenance graph", loc="left", color=INK, pad=6)
    box(ax, 0.3, 7.6, 2.6, 1.3, "observation", MUTED)
    box(ax, 6.9, 7.6, 2.6, 1.3, "elevation", MUTED)
    box(ax, 0.3, 4.8, 2.6, 1.3, "label  y", STATUS_CRITICAL)
    box(ax, 3.3, 2.0, 2.2, 1.3, "leak A", ORANGE)
    box(ax, 6.0, 2.0, 2.2, 1.3, "leak B", ORANGE)
    box(ax, 0.3, 2.0, 2.2, 1.3, "terrain", BLUE)
    arrow(ax, (1.6, 7.6), (1.6, 6.1), STATUS_CRITICAL)
    arrow(ax, (2.9, 8.0), (4.4, 3.3), ORANGE)
    arrow(ax, (2.9, 7.9), (7.1, 3.3), ORANGE)
    arrow(ax, (7.6, 7.6), (1.7, 3.3), BLUE)
    ax.plot([3.0, 8.6], [3.9, 3.9], color=ORANGE, linewidth=1.0, linestyle=(0, (3, 2)))
    ax.text(5.8, 4.15, "C(L): one closure", ha="center", fontsize=7, color=ORANGE)
    ax.text(1.6, 1.6, "outside it", ha="center", fontsize=7, color=BLUE)

    bx.set_title("b  what each repair recovers", loc="left", color=INK, pad=6)
    heights = [0.940, 0.932, 0.860]
    labels = ["all\nfeatures", "minus\nleak A", "minus\n$C(L)$"]
    colours = [MUTED, ORANGE, BLUE]
    floor = 0.845
    for i, (h, label, colour) in enumerate(zip(heights, labels, colours)):
        bx.bar(i, h - floor, bottom=floor, width=0.6, color=colour,
               edgecolor="white", linewidth=1.4, zorder=2)
        bx.text(i, h + 0.003, f"{h:.3f}", ha="center", fontsize=7, color=INK)
    bx.set_xticks(range(3), labels)
    bx.set_ylim(floor, 0.975)
    bx.set_ylabel("ROC-AUC")
    bx.grid(axis="x", visible=False)
    bx.annotate("", xy=(1, 0.951), xytext=(0, 0.951),
                arrowprops=dict(arrowstyle="<->", color=ORANGE, linewidth=1.1))
    bx.text(0.5, 0.954, r"$\Delta_1$ small", ha="center", fontsize=7.5, color=ORANGE)
    bx.annotate("", xy=(2, 0.967), xytext=(0, 0.967),
                arrowprops=dict(arrowstyle="<->", color=BLUE, linewidth=1.1))
    bx.text(1.0, 0.970, r"$\Delta_C$ large, so $R \rightarrow 1$",
            ha="center", fontsize=7.5, color=BLUE)
    return fig


def figure_2(plt):
    rows = [r for r in load("s1_redundancy.csv") if r["terrain_arm"] == "False"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    fig.subplots_adjust(wspace=0.30)

    sigma = "0.1"
    ks = sorted({int(r["k"]) for r in rows})
    at_phi1 = {int(r["k"]): r for r in rows
               if r["sigma"] == sigma and r["phi"] == "1.0"}
    d1 = np.array([float(at_phi1[k]["delta_one"]) for k in ks])
    dc = np.array([float(at_phi1[k]["delta_closure"]) for k in ks])
    sd = np.array([float(at_phi1[k]["sd_seed"]) for k in ks])

    ax.fill_between(ks, -0.5 * sd, 0.5 * sd, color=GRID, alpha=0.7, linewidth=0,
                    label="seed-noise band")
    ax.plot(ks, dc, color=BLUE, marker="o", linestyle="-", label=r"$\Delta_C$")
    ax.plot(ks, d1, color=ORANGE, marker="s", linestyle="--", label=r"$\Delta_1$")
    ax.text(ks[-1] - 0.2, dc[-1] + 0.008, r"$\Delta_C$", color=BLUE, ha="right",
            va="bottom", fontsize=8)
    ax.text(ks[-1] - 0.2, d1[-1] - 0.006, r"$\Delta_1$", color=ORANGE, ha="right",
            va="top", fontsize=8)
    ax.set_xlabel("redundant pathways $k$")
    ax.set_ylabel("change in ROC-AUC on removal")
    ax.set_title("a  one leak against the whole closure", loc="left", color=INK, pad=6)
    ax.set_xticks(ks)
    ax.legend(frameon=False, loc="upper left")

    bx.set_title("b  $R$ against subset overlap", loc="left", color=INK, pad=6)
    phis = sorted({float(r["phi"]) for r in rows})
    for k, colour, marker, style in ((2, BLUE, "o", "-"), (4, ORANGE, "s", "--"),
                                     (8, AQUA, "^", ":")):
        xs, ys = [], []
        for phi in phis:
            m = [r for r in rows if int(r["k"]) == k and r["sigma"] == sigma
                 and float(r["phi"]) == phi and r["R"] != "NA"]
            if m:
                xs.append(phi); ys.append(float(m[0]["R"]))
        bx.plot(xs, ys, color=colour, marker=marker, linestyle=style)
        if xs:
            # Every curve ends at R near 1, so the end labels would stack.
            # Label each on the rung where it separates from the others instead.
            j = min(range(len(xs)), key=lambda i: abs(ys[i] - 0.5)) if len(xs) > 2 else -1
            bx.text(xs[j], ys[j] - 0.075, f"$k={k}$", color=colour,
                    fontsize=7.5, ha="center", va="top")
    bx.set_xlabel(r"subset overlap $\varphi$")
    bx.set_ylabel("$R$")
    bx.set_ylim(-0.08, 1.18)
    bx.set_xlim(-0.05, 1.22)
    return fig


def figure_3(plt):
    r1 = load("r1_extent_auc.csv")
    lit = [r for r in load("l1_literature.csv")
           if r["reported_auc"] and r["study_area_km2"]]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))

    series = (("elevation_only", BLUE, "o", "-", "absolute elevation"),
              ("terrain_only", ORANGE, "s", "--", "terrain descriptors"),
              ("terrain_and_elevation", AQUA, "^", ":", "both"))
    for key, colour, marker, style, label in series:
        pts = sorted((float(r["extent_km2"]), float(r["roc_auc_mean"]))
                     for r in r1 if r["feature_set"] == key)
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        ax.plot(xs, ys, color=colour, marker=marker, linestyle=style, label=label,
                zorder=3)
        ax.text(xs[-1] * 1.35, ys[-1], label, color=colour, fontsize=7.5,
                va="center", ha="left")

    ax.scatter([float(r["study_area_km2"]) for r in lit],
               [float(r["reported_auc"]) for r in lit],
               s=22, facecolor="white", edgecolor=MUTED, linewidth=0.9,
               zorder=2, label="published models")
    ax.set_xscale("log")
    ax.set_xlabel("evaluation extent (km$^2$)")
    ax.set_ylabel("ROC-AUC")
    ax.set_xlim(8, 4e7)
    ax.set_ylim(0.5, 1.03)
    ax.legend(frameon=False, loc="lower left", ncol=1)
    ax.set_title("the same model, the same resolution, the same cell budget",
                 loc="left", color=INK, pad=6)
    return fig


def figure_4(plt):
    r3 = [r for r in load("r3_ablation.csv") if r["is_primary_block"] == "True"]
    r2 = load("r2_transfer.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6, 3.3),
                                 gridspec_kw={"width_ratios": [1, 1.05]})
    fig.subplots_adjust(wspace=0.42)

    rungs = [("auc_all", "all features"),
             ("auc_minus_identified_leak", "minus identified leak"),
             ("auc_minus_closure", "minus closure"),
             ("auc_minus_all_landcover", "minus all land cover"),
             ("auc_terrain_form_only", "terrain form only"),
             ("auc_hand_alone", "HAND alone")]
    values = [[float(r[k]) for r in r3 if r[k]] for k, _ in rungs]
    ypos = np.arange(len(rungs))[::-1]
    for y, vals in zip(ypos, values):
        ax.plot(vals, [y] * len(vals), marker="o", linestyle="none",
                markersize=4, color=BLUE, alpha=0.45, zorder=2)
        ax.plot([np.median(vals)], [y], marker="|", markersize=16,
                color=INK, markeredgewidth=1.6, zorder=3)
    ax.set_yticks(ypos, [label for _, label in rungs])
    ax.set_xlabel("ROC-AUC, one point per basin")
    ax.set_title("a  ablation ladder", loc="left", color=INK, pad=6)
    ax.set_xlim(0.72, 1.005)
    ax.grid(axis="y", visible=False)

    order = sorted(r2, key=lambda r: float(r["within_auc"]))
    y = np.arange(len(order))
    within = [float(r["within_auc"]) for r in order]
    transfer = [float(r["transfer_auc"]) for r in order]
    for yi, w, t in zip(y, within, transfer):
        bx.plot([t, w], [yi, yi], color=GRID, linewidth=1.4, zorder=1)
    bx.plot(within, y, marker="o", linestyle="none", color=BLUE, zorder=3)
    bx.plot(transfer, y, marker="s", linestyle="none", color=ORANGE, zorder=3)
    bx.text(within[-1] + 0.006, y[-1] + 0.45, "within basin", color=BLUE,
            fontsize=7.5, va="center", ha="right")
    bx.text(transfer[1] - 0.010, y[1], "transfer", color=ORANGE, fontsize=7.5,
            va="center", ha="right")
    bx.set_yticks(y, [f"{r['continent']}  {float(r['area_km2']):,.0f}" for r in order])
    bx.set_xlabel("ROC-AUC")
    bx.set_title("b  within basin against leave-one-basin-out",
                 loc="left", color=INK, pad=6)
    bx.set_xlim(0.60, 1.02)
    bx.grid(axis="y", visible=False)
    bx.tick_params(axis="y", labelsize=6.5)
    return fig


def figure_5(plt):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off"); ax.grid(False)

    def node(x, y, w, h, text, edge, fill="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                                    facecolor=fill, edgecolor=edge, linewidth=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=7.3, color=INK)

    def link(p, q, label="", colour=MUTED):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9,
                                     color=colour, linewidth=1.0,
                                     shrinkA=3, shrinkB=3))
        if label:
            ax.text((p[0] + q[0]) / 2 + 0.15, (p[1] + q[1]) / 2, label,
                    fontsize=6.8, color=MUTED, ha="left", va="center")

    node(3.1, 8.4, 3.8, 1.1, "declare the provenance graph", MUTED)
    node(3.1, 6.4, 3.8, 1.1, "compute $C(L)$ and $\\Delta_C$", MUTED)
    node(0.4, 4.2, 4.1, 1.1, "$\\Delta_C \\leq \\tau$\nno shortcut to assess", BLUE)
    node(5.5, 4.2, 4.1, 1.1, "$\\Delta_C > \\tau$\nreport $R$", MUTED)
    node(0.4, 1.9, 4.1, 1.1, "report the ladder, the extent,\nPR-AUC and calibration", BLUE)
    node(5.5, 1.9, 4.1, 1.1, "$R$ near 1: the repair is\nuninformative, not an all-clear",
         ORANGE, fill="#fdf0ea")
    node(2.9, 0.1, 4.2, 1.0, "never difference across a\nlabel-side repair", STATUS_CRITICAL)

    link((5.0, 8.4), (5.0, 7.5))
    link((4.4, 6.4), (2.5, 5.3), "below the floor", BLUE)
    link((5.6, 6.4), (7.5, 5.3), "above it")
    link((2.5, 4.2), (2.5, 3.0), colour=BLUE)
    link((7.5, 4.2), (7.5, 3.0), colour=ORANGE)
    link((5.0, 1.9), (5.0, 1.1), colour=STATUS_CRITICAL)
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the paper figures.")
    ap.add_argument("figures", nargs="*", type=int, choices=sorted(FIGURES), default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        for n, what in FIGURES.items():
            print(f"  Figure {n}: {what}")
        return 0

    plt = setup()
    builders = {1: figure_1, 2: figure_2, 3: figure_3, 4: figure_4, 5: figure_5}
    wanted = args.figures or sorted(FIGURES)
    for n in wanted:
        try:
            save(builders[n](plt), n, plt)
        except FileNotFoundError as exc:
            print(f"  figure {n}: skipped, {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
