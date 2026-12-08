"""Version 3 figures: graphs of one experiment that share an x axis go on one figure.

    python figures/make_v3_figures.py                 # PNGs  -> version3_images/png/
    python figures/make_v3_figures.py --tif           # TIFFs -> version3_images/tif/
    python figures/make_v3_figures.py --series DIR    # read the .npz files from DIR

Reads the same outputs/series/<figure>.npz files as make_tif_figures.py and keeps
its style. Graphs are merged only inside one experiment folder, and only when they
share the x axis:

  * same quantity (the three regimes' ||a(t)||, final activation of two runs):
    one shared y axis, one colour per graph;
  * a different quantity (energy or entropy next to activation): its own y axis
    on the right, drawn in the colour of its line;
  * two graphs that each have one line per memory are never merged, because the
    same colours would then mean two different things;
  * grouped bars over the same memories become one bar chart.

Before merging, each merge checks that it has the graphs it expects (by title and
content). If a check fails, those graphs are drawn on their own and the reason is
written to figure_map.txt. F60 is left out only if it is identical to F54.
The x axis line is drawn thick. figure_map.txt lists the old F-numbers in each figure.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.container import BarContainer  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tif_figures import (DPI, GRID, INK, PALETTE, RELABEL, WIDTH,  # noqa: E402
                              draw_panel, fix_text, has_data, slug)
from run_notebooks import SERIES, load_tree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RED = PALETTE[7]
HEIGHT = 2.45

# Experiment folders in paper order, with how many graphs each has (F01-F65).
GROUPS = [
    ("dynamics_demo", 3), ("three_regimes_sweep_a", 3), ("three_regimes_sweep_b", 3),
    ("softmax_results", 6), ("normalised", 8), ("normalised_10_memories", 4),
    ("paper_scale", 4), ("paper_tuned_sweep", 3), ("paper_tuned_comparison", 4),
    ("forgetting_5_plus_5", 4), ("forgetting_fixes", 6), ("bayesian_4_memories", 5),
    ("bayesian_200", 6), ("bayesian_200_fixed", 6),
]

# What goes on each new figure, in order. A number is one graph drawn as before
# (graph numbers count from 1 inside the folder, as in tif_figures/<folder>/NN_*.tif).
PLAN = {
    "dynamics_demo": [
        dict(kind="twin", panels=(1, 2), name="activation_norm_and_energy",
             title="Activation Norm and Energy", right_label="Energy E(a)", right_color=RED),
        3,
    ],
    "three_regimes_sweep_a": [
        dict(kind="lines", panels=(1, 2, 3), name="three_regimes", title="Three Regimes (Sweep A)"),
    ],
    "three_regimes_sweep_b": [
        dict(kind="lines", panels=(1, 2, 3), name="three_regimes", title="Three Regimes (Sweep B)"),
    ],
    "softmax_results": [
        dict(kind="twin", panels=(1, 5), name="activation_and_energy",
             title="Per-Memory Activation and Energy", right_label="Energy E(a)", right_color=INK),
        2, 3, 4, 6,
    ],
    "normalised": [
        dict(kind="twin", panels=(1, 4), name="original_activations_and_energy",
             title="ORIGINAL: Activations and Energy", right_label="Energy E(a)", right_color=INK),
        2, 3,
        dict(kind="twin", panels=(5, 8), name="normalized_activations_and_energy",
             title="NORMALIZED: Activations and Energy", right_label="Energy E(a)", right_color=INK),
        6, 7,
    ],
    "normalised_10_memories": [1, 2, 3, 4],
    "paper_scale": [
        dict(kind="twin", panels=(1, 4), name="activations_and_replay_entropy",
             title="All 200 Activations and Replay Entropy", left_series="Activation, 200 memories",
             right_label="Replay entropy", right_series="Replay entropy, MA(20)", right_color=RED),
        2, 3,
    ],
    "paper_tuned_sweep": [1, 2, 3],
    "paper_tuned_comparison": [
        1, 2,
        dict(kind="scatter", panels=(3, 4), name="final_activation_vs_decay_paper_and_tuned",
             title="Final Activation vs Decay Rate", labels=("Paper parameters", "Tuned parameters")),
    ],
    "forgetting_5_plus_5": [1, 2, 3, 4],
    "forgetting_fixes": [
        1, 2, 3,
        dict(kind="retention", panels=(4, 5, 6), name="old_memory_retention_all_runs",
             title="Old Memory Retention",
             labels=("original", "Fix 1, init at mean", "Fix 2, gradual warm-up")),
    ],
    "bayesian_4_memories": [
        1, 2, 3,
        dict(kind="bayes_bars", panels=(4, 5), name="final_activation_confidence_effective",
             title="Final Activation, Confidence and a × c", ylabel="Value"),
    ],
    "bayesian_200": [
        1, 2,
        dict(kind="scatter", panels=(3, 5), name="final_activation_vs_decay_standard_and_bayesian",
             title="Final Activation vs Decay Rate", labels=("Standard", "Bayesian")),
        4, 6,
    ],
    "bayesian_200_fixed": [
        dict(kind="drop_if_same", panels=(1,), same_as=("bayesian_200", 1)),
        2, 3, 4, 5, 6,
    ],
}

# Start of the title slug of every graph a merge uses, so the right graphs are merged.
EXPECT = {
    ("dynamics_demo", 1): "memory_activation_trajectory", ("dynamics_demo", 2): "energy_descent",
    ("three_regimes_sweep_a", 1): "collapse", ("three_regimes_sweep_a", 2): "balanced",
    ("three_regimes_sweep_a", 3): "runaway",
    ("three_regimes_sweep_b", 1): "collapse", ("three_regimes_sweep_b", 2): "balanced",
    ("three_regimes_sweep_b", 3): "runaway",
    ("softmax_results", 1): "per_memory_activation", ("softmax_results", 5): "energy",
    ("normalised", 1): "original_activations", ("normalised", 4): "original_energy",
    ("normalised", 5): "normalized_activations", ("normalised", 8): "normalized_energy",
    ("paper_scale", 1): "all_200_memory_activations", ("paper_scale", 4): "replay_entropy",
    ("paper_tuned_comparison", 3): "final_activation_vs_decay_rate",
    ("paper_tuned_comparison", 4): "final_activation_vs_decay_rate",
    ("forgetting_fixes", 4): "old_memory_retention", ("forgetting_fixes", 5): "old_memory_retention",
    ("forgetting_fixes", 6): "old_memory_retention",
    ("bayesian_4_memories", 4): "final_activations_compared",
    ("bayesian_4_memories", 5): "bayesian_activation_vs_confidence",
    ("bayesian_200", 1): "standard_activations",
    ("bayesian_200", 3): "standard_final_activation_vs_decay",
    ("bayesian_200", 5): "bayesian_final_activation_vs_decay",
    ("bayesian_200_fixed", 1): "standard_activations",
}


class Skip(Exception):
    """A merge check failed: draw the graphs on their own instead."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def new_axes():
    return plt.subplots(figsize=(WIDTH, HEIGHT))


@contextlib.contextmanager
def onto(fig, ax):
    """Make make_tif_figures.draw_panel draw on our axes instead of a new figure."""
    real = plt.subplots
    plt.subplots = lambda *a, **k: (fig, ax)
    try:
        yield
    finally:
        plt.subplots = real


def thick_x(ax):
    """The x axis line, drawn thick."""
    if ax.spines["bottom"].get_visible():
        ax.spines["bottom"].set_linewidth(1.6)
        ax.spines["bottom"].set_color(INK)
        ax.tick_params(axis="x", width=1.0, length=3, color=INK)


def colour_axis(ax, side, colour):
    ax.spines[side].set_visible(True)
    ax.spines[side].set_color(colour)
    ax.spines[side].set_linewidth(1.0)
    ax.tick_params(axis="y", colors=colour, width=0.8)
    ax.yaxis.label.set_color(colour)


def legend_below(ax, handles, labels):
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.24),
              ncol=1 if max(len(s) for s in labels) > 34 else 2, frameon=False,
              columnspacing=1.0, handletextpad=0.4)


def data_lines(p):
    return [ln for ln in p["lines"] if ln["kind"] == "data"]


def only(p, *allowed):
    """Fail unless the graph holds nothing but the listed kinds of things."""
    kinds = {"lines": p["lines"], "scatters": p["scatters"], "bars": p["bars"],
             "areas": p["areas"], "images": p["images"], "rects": p["rects"]}
    extra = [k for k, v in kinds.items() if len(v) and k not in allowed]
    if extra:
        raise Skip(f"unexpected {', '.join(extra)}")


def bars_by_label(p):
    return {b["label"]: b for b in p["bars"]}


def same_values(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.allclose(a, b, rtol=1e-9, atol=0, equal_nan=True)


def timestep_label(p, tl):
    return p["xlabel"] or tl


# --------------------------------------------------------------------------
# Merged figures
# --------------------------------------------------------------------------

def draw_twin(m, ps, names, tl):
    """Main graph on the left axis as before; a one-line graph on a right axis."""
    main, extra = ps
    only(extra, "lines")
    if len([ln for ln in data_lines(extra) if not (ln["alpha"] is not None and ln["alpha"] < 0.5)]) != 1:
        raise Skip("right-axis graph should have exactly one main line")
    if extra["texts"]:
        raise Skip("right-axis graph has text notes")

    fig, ax = new_axes()
    with onto(fig, ax):
        draw_panel(main, names, tl)
    if ax.get_legend():
        ax.get_legend().remove()
    handles, labels = ax.get_legend_handles_labels()
    one_line = len(data_lines(main)) == 1
    if one_line or not labels:
        colour = ax.get_lines()[0].get_color()
        name = m.get("left_series") or fix_text(main["ylabel"], names)
        handles = [Line2D([], [], color=colour, lw=1.0)] + handles
        labels = [f"{name} (left axis)"] + labels
        if one_line:
            colour_axis(ax, "left", colour)

    c = m["right_color"]
    ax2 = ax.twinx()
    for ln in extra["lines"]:
        label = fix_text(ln["label"], names)
        if ln["kind"] == "hline":
            ax2.axhline(ln["y"][0], color=c, ls="--", lw=0.8,
                        label="_" if label.startswith("_") else f"{label} (right axis)")
        elif ln["kind"] == "data":
            faint = ln["alpha"] is not None and ln["alpha"] < 0.5
            name = m.get("right_series") or m["right_label"]
            ax2.plot(ln["x"], ln["y"], color=c, lw=0.35 if faint else 1.1,
                     alpha=0.35 if faint else 1.0, label="_" if faint else f"{name} (right axis)")
    ax2.set_yscale(extra["yscale"])
    if extra["yscale"] == "linear":
        ax2.ticklabel_format(axis="y", useOffset=False)
    ax2.set_ylim(*extra["ylim"])
    ax2.set_ylabel(m["right_label"])
    for side in ("top", "left", "bottom"):
        ax2.spines[side].set_visible(False)
    colour_axis(ax2, "right", c)
    h2, l2 = ax2.get_legend_handles_labels()

    ax.set_title(m["title"])
    thick_x(ax)
    legend_below(ax, handles + h2, labels + l2)
    return fig


def draw_lines(m, ps, names, tl):
    """One line per graph on one shared y axis (same quantity)."""
    for p in ps:
        only(p, "lines")
        if len(p["lines"]) != 1 or len(data_lines(p)) != 1 or p["texts"]:
            raise Skip("each graph should be a single line")
    if len({p["ylabel"] for p in ps}) != 1:
        raise Skip("graphs plot different quantities")
    fig, ax = new_axes()
    handles = []
    for k, p in enumerate(ps):
        ln = data_lines(p)[0]
        handles += ax.plot(ln["x"], ln["y"], color=PALETTE[k], lw=1.0,
                           label=fix_text(p["title"], names))
    ax.set_xlim(*ps[0]["xlim"])
    ax.set_ylim(min(p["ylim"][0] for p in ps), max(p["ylim"][1] for p in ps))
    ax.set_xlabel(fix_text(timestep_label(ps[0], tl), names))
    ax.set_ylabel(fix_text(ps[0]["ylabel"], names))
    ax.set_title(m["title"])
    ax.grid(True, axis="y", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    thick_x(ax)
    legend_below(ax, handles, [h.get_label() for h in handles])
    return fig


def draw_scatter(m, ps, names, tl):
    """Two scatter graphs of the same quantity on one shared y axis."""
    for p in ps:
        only(p, "scatters", "lines")
        if len(p["scatters"]) != 1 or data_lines(p) or p["texts"]:
            raise Skip("each graph should be one set of points")
    thresholds = [sorted(ln["y"][0] for ln in p["lines"] if ln["kind"] == "hline") for p in ps]
    if not all(same_values(t, thresholds[0]) for t in thresholds):
        raise Skip("threshold lines differ")
    if len({p["ylabel"] for p in ps}) != 1:
        raise Skip("graphs plot different quantities")

    fig, ax = new_axes()
    for k, (p, label) in enumerate(zip(ps, m["labels"])):
        xy = p["scatters"][0]["xy"]
        if k == 0:
            ax.scatter(xy[:, 0], xy[:, 1], s=9, color=PALETTE[k], alpha=0.6, linewidths=0,
                       label=label, zorder=3)
        else:  # hollow, so points that sit on top of the first set stay visible
            ax.scatter(xy[:, 0], xy[:, 1], s=9, facecolors="none", edgecolors=PALETTE[k],
                       linewidths=0.6, label=label, zorder=4)
    for y in thresholds[0]:
        ax.axhline(y, color=RED, ls="--", lw=0.8, label=f"Alive threshold ({y:g})", zorder=2)
    ax.set_xlim(*ps[0]["xlim"])
    ax.set_ylim(min(p["ylim"][0] for p in ps), max(p["ylim"][1] for p in ps))
    ax.set_xlabel(fix_text(ps[0]["xlabel"], names))
    ax.set_ylabel(fix_text(ps[0]["ylabel"], names))
    ax.set_title(m["title"])
    ax.grid(True, axis="y", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    thick_x(ax)
    h, lab = ax.get_legend_handles_labels()
    legend_below(ax, h, lab)
    return fig


def set_memory_ticks(ax, p, names, n):
    ticks = p["xticks"]
    if not ticks:
        ax.set_xticks(np.arange(n))  # one tick per memory, even without names
        return
    ax.set_xticks(ticks["pos"], [fix_text(s, names) for s in ticks["labels"]])
    if ticks["rotation"]:
        plt.setp(ax.get_xticklabels(), rotation=ticks["rotation"], ha="right",
                 rotation_mode="anchor")


def finish_bars(ax, m, p, names, n):
    set_memory_ticks(ax, p, names, n)
    ax.set_ylabel(m.get("ylabel") or fix_text(p["ylabel"], names))
    ax.set_title(m["title"])
    ax.grid(True, axis="y", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    thick_x(ax)
    h, lab = ax.get_legend_handles_labels()
    order = sorted(range(len(h)), key=lambda i: not isinstance(h[i], BarContainer))  # bars first
    legend_below(ax, [h[i] for i in order], [lab[i] for i in order])


def draw_retention(m, ps, names, tl):
    """Before/after bars of the three runs in one chart (the 'before' bars are shared)."""
    befores, afters, rets = [], [], []
    for p in ps:
        only(p, "bars")
        b = bars_by_label(p)
        if set(b) != {"Before injection", "After injection"}:
            raise Skip("unexpected bar groups")
        found = [re.search(r"Retention:\s*([\d.]+%)", t["text"]) for t in p["texts"]]
        found = [f.group(1) for f in found if f]
        if len(found) != 1:
            raise Skip("retention note not found")
        befores.append(b["Before injection"]["h"])
        afters.append(b["After injection"]["h"])
        rets.append(found[0])
    if not all(same_values(b, befores[0]) for b in befores):
        raise Skip("the runs' 'before injection' values differ")

    fig, ax = new_axes()
    x = np.arange(len(befores[0]), dtype=float)
    series = [("Before injection", befores[0])]
    series += [(f"After, {lab} (retention {r})", a) for lab, r, a in zip(m["labels"], rets, afters)]
    w = 0.8 / len(series)
    for k, (label, h) in enumerate(series):
        ax.bar(x + (k - (len(series) - 1) / 2) * w, h, width=w, color=PALETTE[k],
               edgecolor="white", linewidth=0.4, label=label, zorder=2)
    finish_bars(ax, m, ps[0], names, len(x))
    return fig


def draw_bayes_bars(m, ps, names, tl):
    """Standard vs Bayesian final activation, Bayesian confidence and a x c in one chart."""
    p4, p5 = ps
    only(p4, "bars")
    only(p5, "bars", "scatters")
    b4, b5 = bars_by_label(p4), bars_by_label(p5)
    if set(b4) != {"Standard", "Bayesian"} or set(b5) != {"Activation", "Confidence"}:
        raise Skip("unexpected bar groups")
    if not same_values(b4["Bayesian"]["h"], b5["Activation"]["h"]):
        raise Skip("Bayesian activations differ between the two graphs")
    eff = [s for s in p5["scatters"] if "Effective" in s["label"]]
    if len(eff) != 1 or len(eff[0]["xy"]) != len(b4["Standard"]["h"]):
        raise Skip("effective-strength points not found")
    xy = eff[0]["xy"][np.argsort(eff[0]["xy"][:, 0])]

    fig, ax = new_axes()
    x = np.arange(len(xy), dtype=float)
    series = [("Standard: activation", b4["Standard"]["h"]),
              ("Bayesian: activation", b4["Bayesian"]["h"]),
              ("Bayesian: confidence", b5["Confidence"]["h"])]
    w = 0.26
    for k, (label, h) in enumerate(series):
        ax.bar(x + (k - 1) * w, h, width=w, color=PALETTE[k], edgecolor="white",
               linewidth=0.4, label=label, zorder=2)
    ax.scatter(x, xy[:, 1], marker="D", s=14, color=INK, linewidths=0, zorder=5,
               label="Bayesian: effective a × c")
    finish_bars(ax, m, p5 if p5["xticks"] else p4, names, len(x))
    return fig


DRAW = {"twin": draw_twin, "lines": draw_lines, "scatter": draw_scatter,
        "retention": draw_retention, "bayes_bars": draw_bayes_bars}


def draw_single(p, names, tl):
    fig = draw_panel(p, names, tl)
    thick_x(fig.axes[0])
    return fig


# --------------------------------------------------------------------------
# Running the plan
# --------------------------------------------------------------------------

def save(fig, path, tif):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    if tif:
        im.save(path, format="TIFF", compression="tiff_lzw", dpi=(DPI, DPI))
    else:
        im.save(path, format="PNG", dpi=(DPI, DPI), optimize=True)


def check_titles(group, nums, panels, names):
    for n in nums:
        want = EXPECT.get((group, n))
        got = slug(fix_text(panels[n - 1]["title"], names))
        if want and not got.startswith(want):
            raise Skip(f"graph {n} is '{got}', expected '{want}'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tif", action="store_true", help="write TIFFs instead of PNGs")
    ap.add_argument("--series", type=Path, default=SERIES, help="folder with the .npz files")
    ap.add_argument("--out", type=Path, default=ROOT / "version3_images")
    args = ap.parse_args()
    ext = ".tif" if args.tif else ".png"
    out = args.out / ext[1:]
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"V*{ext}"):
        old.unlink()

    trees, rows, notes = {}, [], []
    first = 0  # F-number of the folder's graph 0
    v = 0
    for group, count in GROUPS:
        tree = load_tree(args.series / f"{group}.npz")
        panels = [p for p in tree["axes"] if has_data(p)]
        if len(panels) != count:
            raise SystemExit(f"{group}: expected {count} graphs, found {len(panels)}")
        trees[group] = panels
        names = RELABEL.get(group, {})
        tl = next((a["xlabel"] for a in tree["axes"] if a["xlabel"] in ("Timestep", "Time step")),
                  "Timestep")

        def fid(n, first=first):
            return f"F{first + n:02d}"

        jobs, used = [], set()
        for item in PLAN[group]:
            if isinstance(item, int):
                p = panels[item - 1]
                jobs.append(((item,), slug(fix_text(p["title"], names)),
                             lambda p=p: draw_single(p, names, tl)))
                continue
            nums = item["panels"]
            if item["kind"] == "drop_if_same":
                og, on = item["same_as"]
                mine, other = panels[nums[0] - 1], trees[og][on - 1]
                try:
                    check_titles(group, nums, panels, names)
                    check_titles(og, (on,), trees[og], RELABEL.get(og, {}))
                    a, b = data_lines(mine), data_lines(other)
                    same = len(a) == len(b) and all(
                        same_values(x["x"], y["x"]) and same_values(x["y"], y["y"])
                        for x, y in zip(a, b))
                except Skip:
                    same = False
                if same:
                    used.add(nums[0])
                    other_first = sum(c for g, c in GROUPS[:[g for g, _ in GROUPS].index(og)])
                    notes.append(f"{fid(nums[0])} left out: identical to F{other_first + on:02d}.")
                    continue
                p = mine
                jobs.append((nums, slug(fix_text(p["title"], names)),
                             lambda p=p: draw_single(p, names, tl)))
                continue
            try:
                check_titles(group, nums, panels, names)
                ps = [panels[n - 1] for n in nums]
                fig = DRAW[item["kind"]](item, ps, names, tl)
                jobs.append((nums, item["name"], lambda fig=fig: fig))
            except Skip as why:
                plt.close("all")
                notes.append(f"{' + '.join(fid(n) for n in nums)} kept separate ({group}): {why}")
                for n in nums:
                    p = panels[n - 1]
                    jobs.append(((n,), slug(fix_text(p["title"], names)),
                                 lambda p=p: draw_single(p, names, tl)))

        for nums, name, make in jobs:
            v += 1
            fname = f"V{v:02d}_{group}_{name}{ext}"
            save(make(), out / fname, args.tif)
            used |= set(nums)
            rows.append((f"V{v:02d}", " + ".join(fid(n) for n in nums), fname))
            print(f"  {rows[-1][0]}  {rows[-1][1]:<17} {fname}")
        missing = [n for n in range(1, count + 1) if n not in used]
        for n in missing:
            notes.append(f"{fid(n)} ({group} graph {n}) is not in any figure.")
        first += count

    lines = [f"{len(rows)} figures (version 3), made from F01-F65.", "",
             "New   Old graphs        File"]
    lines += [f"{a}   {b:<17} {c}" for a, b, c in rows]
    if notes:
        lines += ["", "Notes:"] + [f"  {s}" for s in notes]
    (args.out / "figure_map.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{len(rows)} figures in {out}")
    for s in notes:
        print("  note:", s)


if __name__ == "__main__":
    main()
