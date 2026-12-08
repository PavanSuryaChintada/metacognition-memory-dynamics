"""Draw every panel saved by run_notebooks.py as its own TIFF.

    python figures/make_tif_figures.py

Reads outputs/series/<figure>.npz and writes tif_figures/<figure>/<NN>_<panel>.tif:
3.5 in wide (one IEEE column), 600 dpi, RGB, LZW-compressed. The data in each
panel is exactly what the notebook plotted; only the styling changes:

  * colours: matplotlib's default cycle puts green next to orange, which
    colour-blind readers cannot tell apart, so series take a checked palette
    instead. With more than 8 series, 5 colours are reused, dashed the second time.
  * memory names follow the photos, as in README and results/*.json
    (the notebooks' "labrador" is the beagle, "coffee" the armchair, and so on).
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_notebooks import RUNS, SERIES, load_tree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tif_figures"
DPI = 600
WIDTH = 3.5  # inches, one IEEE column

# Checked palette (dataviz reference palette, slots in order).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TAB10 = [to_hex(f"C{i}") for i in range(10)]
NAMED = {  # single-colour series the notebooks named
    "steelblue": PALETTE[0], "royalblue": PALETTE[0], "dodgerblue": PALETTE[0],
    "blue": PALETTE[0], "coral": PALETTE[1], "orange": PALETTE[1],
    "teal": PALETTE[2], "green": PALETTE[5], "darkgreen": PALETTE[5],
    "mediumpurple": PALETTE[6], "purple": PALETTE[6],
    "red": PALETTE[7], "crimson": PALETTE[7],
}
NAMED = {to_hex(k): v for k, v in NAMED.items()}

INK, INK2, GRID, AXIS = "#191919", "#555555", "#e7e7e7", "#9a9a9a"

# What each memory is a photo of, per figure (from results/*.json label_in_run).
RELABEL = {
    "softmax_results": {"labrador": "beagle", "cute_dog": "french_bulldog"},
    "normalised": {"labrador": "beagle", "cute_dog": "french_bulldog"},
    "normalised_10_memories": {"labrador": "beagle", "bulldog": "french_bulldog",
                               "coffee": "armchair"},
    "forgetting_5_plus_5": {"labrador": "beagle", "bulldog": "french_bulldog",
                            "coffee": "armchair", "horse": "random vector"},
    "forgetting_fixes": {"labrador": "beagle", "bulldog": "french_bulldog",
                         "coffee": "armchair", "horse": "puppy", "puppy": "tabby_cat"},
}
# Panel titles that named colours the palette changed.
TITLE_FIX = {"(blue=old, red=new)": "(blue = old, orange = new)"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlepad": 4, "legend.frameon": True, "legend.framealpha": 0.9,
    "legend.edgecolor": "none", "legend.handlelength": 1.8,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def fix_text(s, names):
    s = s.replace("̷", "η").replace("̸", "η")
    for old, new in TITLE_FIX.items():
        s = s.replace(old, new)
    if names:
        pattern = r"(?<![A-Za-z_])(" + "|".join(map(re.escape, names)) + r")(?![A-Za-z_])"
        s = re.sub(pattern, lambda m: names[m.group(1)], s)
    return s


def slug(title):
    first = title.split("\n")[0]
    for g, w in {"η": "eta", "ρ": "rho", "α": "alpha", "β": "beta", "γ": "gamma",
                 "δ": "delta", "×": "x"}.items():
        first = first.replace(g, f" {w} ")
    s = re.sub(r"[^a-z0-9]+", "_", first.lower()).strip("_")
    return s[:60] or "panel"


def has_data(p):
    return bool(
        [ln for ln in p["lines"] if ln["kind"] == "data" and len(ln["x"])]
        or p["scatters"] or p["areas"] or p["images"]
        or any(np.any(np.asarray(b["h"]) != 0) for b in p["bars"])
    )


class Colours:
    """Maps the notebook's colours onto the palette for one panel."""

    def __init__(self, panel):
        used = {ln["color"] for ln in panel["lines"]} | {
            to_hex(a["rgba"][:3]) for a in panel["areas"]}
        n_cycle = len([c for c in TAB10 if c in used])
        self.reuse = n_cycle > len(PALETTE)  # >8 series: 5 colours x solid/dashed

    def line(self, hex_, ls):
        if hex_ in TAB10:
            k = TAB10.index(hex_)
            if self.reuse or k >= len(PALETTE):
                return PALETTE[k % 5], ("--" if k >= 5 and ls == "-" else ls), True
            return PALETTE[k], ls, True
        if hex_ in NAMED:
            return NAMED[hex_], ls, True
        return hex_, ls, False  # greys and black stay as they were

    def point(self, rgba):
        hex_ = to_hex(rgba[:3])
        mapped = self.line(hex_, "-")[0]
        return (*to_rgb(mapped), rgba[3])


def draw_panel(p, names, timestep_label):
    col = Colours(p)
    heat = bool(p["images"])
    fig, ax = plt.subplots(figsize=(WIDTH, 2.75 if heat else 2.45))

    for im in p["images"]:
        arr = np.asarray(im["array"], dtype=float)
        lo, hi = im["clim"]
        h = ax.imshow(arr, cmap="Blues", vmin=lo, vmax=hi, aspect="auto",
                      extent=tuple(im["extent"]), interpolation="nearest")
        if im["colorbar"]:
            cb = fig.colorbar(h, ax=ax, fraction=0.05, pad=0.03)
            cb.outline.set_visible(False)
            cb.ax.tick_params(labelsize=6.5, length=2)

    for a in p["areas"]:
        color, _, _ = col.line(to_hex(a["rgba"][:3]), "-")
        for poly in a["polys"]:
            ax.fill(poly[:, 0], poly[:, 1], color=color, alpha=0.9, lw=0,
                    label=fix_text(a["label"], names), zorder=a["zorder"])
            a["label"] = "_"  # one legend entry per layer

    if len(p["bars"]) > 1:  # grouped bars: one palette slot per group, in order
        bar_colours = [[PALETTE[i % len(PALETTE)]] * len(b["x"])
                       for i, b in enumerate(p["bars"])]
    else:
        bar_colours = [[NAMED.get(c, c) for c in b["color"]] for b in p["bars"]]
    for b, colours in zip(p["bars"], bar_colours):
        ax.bar(b["x"], b["h"], width=b["w"], bottom=b["y"], align="edge",
               color=colours, edgecolor="white", linewidth=0.4,
               label=fix_text(b["label"], names), zorder=2)

    for r in p["rects"]:
        ax.add_patch(Rectangle(tuple(r["xy"]), r["w"], r["h"], fill=r["fill"],
                               facecolor=r["facecolor"],
                               edgecolor=col.point(r["edgecolor"]),
                               linestyle=r["ls"], linewidth=1.0, zorder=4))

    for ln in p["lines"]:
        color, ls, series = col.line(ln["color"], ln["ls"])
        alpha = ln["alpha"]
        faint = alpha is not None and alpha < 0.5
        lw = 0.35 if faint else (1.0 if series or ln["kind"] == "data" else 0.8)
        kw = dict(color=color, linestyle=ls, linewidth=lw,
                  alpha=alpha if faint or not series else 1.0,
                  label=fix_text(ln["label"], names), zorder=ln["zorder"])
        if ln["marker"] not in ("None", "", "none"):
            kw.update(marker=ln["marker"], markersize=3)
        if ln["kind"] == "hline":
            ax.axhline(ln["y"][0], **kw)
        elif ln["kind"] == "vline":
            ax.axvline(ln["x"][0], **kw)
        else:
            ax.plot(ln["x"], ln["y"], **kw)

    for s in p["scatters"]:
        rgba = np.asarray(s["rgba"])
        colours = [col.point(c) for c in rgba]
        codes = s["marker_codes"] if len(s["marker_codes"]) else None
        marker = MplPath(s["marker_vertices"], codes)
        sizes = np.clip(np.asarray(s["sizes"]) * 0.35, 3, 30)
        ax.scatter(s["xy"][:, 0], s["xy"][:, 1], s=sizes, c=colours, marker=marker,
                   linewidths=0, label=fix_text(s["label"], names), zorder=s["zorder"])

    for t in p["texts"]:
        transform = ax.transAxes if t["kind"] == "axes" else ax.transData
        colour = t["color"]
        va = t["va"]
        if t["kind"] == "data" and not heat:  # keep notes at the top edge inside the plot
            lo, hi = sorted(p["ylim"])
            if t["xy"][1] >= hi - 0.02 * (hi - lo):
                va = "top"
        if heat and re.fullmatch(r"-?[\d.]+", t["text"].strip()):  # heatmap cell value
            im = p["images"][0]
            lo, hi = im["clim"]
            arr = np.asarray(im["array"], dtype=float)
            ext = im["extent"]
            j = int(np.clip(np.floor(t["xy"][0] - ext[0]), 0, arr.shape[1] - 1))
            i = int(np.clip(np.floor(t["xy"][1] - ext[3]), 0, arr.shape[0] - 1))
            frac = (arr[i, j] - lo) / (hi - lo) if hi > lo else 0
            colour = "white" if frac > 0.55 else INK
        else:
            colour = col.line(colour, "-")[0]
        box = None
        if t["box"] is not None:
            box = dict(boxstyle="round,pad=0.25", facecolor="white",
                       edgecolor=AXIS, linewidth=0.5)
        ax.text(*t["xy"], fix_text(t["text"], names), transform=transform,
                ha=t["ha"], va=va, fontsize=min(t["size"] * 0.7, 7.5),
                color=colour, fontweight="bold" if t["weight"] == "bold" else "normal",
                bbox=box, zorder=6)

    ax.set_xscale(p["xscale"])
    ax.set_yscale(p["yscale"])
    ax.set_xlim(*p["xlim"])
    ax.set_ylim(*p["ylim"])
    for axis, ticks in ((ax.xaxis, p["xticks"]), (ax.yaxis, p["yticks"])):
        if ticks:
            labels = [fix_text(s, names) for s in ticks["labels"]]
            axis.set_ticks(ticks["pos"], labels)
            if ticks["rotation"]:
                plt.setp(axis.get_ticklabels(), rotation=ticks["rotation"],
                         ha="right" if axis is ax.xaxis else "center",
                         rotation_mode="anchor")

    ax.set_title(fix_text(p["title"], names))
    xlabel = p["xlabel"] or (timestep_label if _is_time(p) else "")
    ax.set_xlabel(fix_text(xlabel, names))
    ax.set_ylabel(fix_text(p["ylabel"], names))

    if heat:
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    else:
        ax.grid(True, axis="y", color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)

    if p["legend"] is not None:
        handles, labels = ax.get_legend_handles_labels()
        if len(labels) > 4:
            ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.2),
                      ncol=3 if len(labels) > 6 else 2, frameon=False,
                      columnspacing=1.0, handletextpad=0.4)
        elif labels:
            ax.legend(handles, labels, loc="best")
    return fig


def _is_time(p):
    xs = [ln["x"] for ln in p["lines"] if ln["kind"] == "data" and len(ln["x"]) > 50]
    xs += [a["polys"][0][:, 0] for a in p["areas"] if a["polys"]]
    return any(np.nanmax(x) >= 100 for x in xs)


def save_tiff(fig, path):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    buf.seek(0)
    Image.open(buf).convert("RGB").save(path, format="TIFF", compression="tiff_lzw",
                                        dpi=(DPI, DPI))


def _show(path):
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def main():
    names = [n for *_, figs in RUNS for n in figs]
    made, skipped = 0, []
    for name in names:
        src = SERIES / f"{name}.npz"
        if not src.exists():
            skipped.append(f"{name}: no data (run figures/run_notebooks.py first)")
            continue
        fig_data = load_tree(src)
        relabel = RELABEL.get(name, {})
        time_label = next((a["xlabel"] for a in fig_data["axes"]
                           if a["xlabel"] in ("Timestep", "Time step")), "Timestep")
        out_dir = OUT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("*.tif"):
            old.unlink()
        n = 0
        for panel in fig_data["axes"]:
            if not has_data(panel):
                skipped.append(f"{name}: '{panel['title'].splitlines()[0] if panel['title'] else '?'}'"
                               " has no data to plot")
                continue
            n += 1
            title = fix_text(panel["title"], relabel)
            path = out_dir / f"{n:02d}_{slug(title)}.tif"
            save_tiff(draw_panel(panel, relabel, time_label), path)
            made += 1
            print(f"  {_show(path)}")
    print(f"\n{made} TIFFs in {_show(OUT)}")
    for s in skipped:
        print("  skipped:", s)


if __name__ == "__main__":
    main()
