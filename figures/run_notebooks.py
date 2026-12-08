"""Re-run the notebooks that made results/figures and save what every panel plotted.

Each notebook's own code runs unchanged. plt.show() is swapped for a function that
reads the data back out of every axes on the figure (lines, scatter points, bars,
stacked areas, heatmaps, text) and saves it to outputs/series/<figure>.npz.
make_tif_figures.py then draws one TIFF per panel from those files.

Two things are cached so the run fits on a laptop; neither changes a number:
  * each image goes through I-JEPA once; later notebooks reuse the mean-pooled
    output (every notebook pools with last_hidden_state.mean(dim=1));
  * the model is loaded once, but only if loading it leaves torch's random state
    untouched. Otherwise every notebook loads it again, as it did in Colab.

Usage:
    python figures/run_notebooks.py              # every run
    python figures/run_notebooks.py normalised   # just the runs named
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import io
import json
import os
import shutil
import sys
import time
import traceback
import types
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PathCollection, PolyCollection  # noqa: E402
from matplotlib.colors import to_hex, to_rgba_array  # noqa: E402
from matplotlib.container import BarContainer  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "outputs" / "series"
WORK = ROOT / "outputs" / "work"  # notebooks write CIFAR-100 and their own PNGs here

# run id, notebook, code cells to run (None = all), name of each figure it shows
RUNS = [
    ("metacognition", "notebooks/metacognition.ipynb", [2, 3, 5],
     ["dynamics_demo", "three_regimes_sweep_a", "three_regimes_sweep_b"]),
    ("unnormalised", "notebooks/colab/unnormalised/metacognition_4_memories.ipynb", [8],
     ["softmax_results"]),
    ("normalised", "notebooks/colab/normalised/normalised_metacognition.ipynb", None,
     ["normalised"]),
    ("normalised_10", "notebooks/colab/normalised/metacognition_10_mem.ipynb", None,
     ["normalised_10_memories"]),
    ("forgetting", "notebooks/colab/normalised/beyond_paper/5_5_forgetting_test.ipynb", None,
     ["forgetting_5_plus_5"]),
    ("forgetting_fixes", "notebooks/colab/normalised/beyond_paper/5_5forgetting_test_fix.ipynb",
     None, ["forgetting_fixes"]),
    ("bayes4", "notebooks/colab/baysian approach/baysian_4_mem.ipynb", None,
     ["bayesian_4_memories"]),
    ("paper_scale", "notebooks/colab/paper/paper_scale_real_jepa.ipynb", None,
     ["paper_scale"]),
    ("paper_tuned", "notebooks/colab/paper/paper_scale_tuned.ipynb", None,
     ["paper_tuned_sweep", "paper_tuned_comparison"]),
    ("bayes200", "notebooks/colab/baysian approach/baysian_200_mem.ipynb", None,
     ["bayesian_200"]),
    ("bayes200_fixed", "notebooks/colab/baysian approach/baysian 200 fixed.ipynb", None,
     ["bayesian_200_fixed"]),
]


# --------------------------------------------------------------------------
# Reading a figure back out
# --------------------------------------------------------------------------

def _kind(artist, ax):
    """Which coordinates an artist uses: data, hline (axhline), vline (axvline), axes."""
    xb, yb = artist.get_transform().contains_branch_seperately(ax.transData)
    return {(True, True): "data", (False, True): "hline",
            (True, False): "vline", (False, False): "axes"}[(xb, yb)]


def _floats(values):
    return np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)


def _ticks(axis):
    """Tick positions and labels when the labels are words, not numbers."""
    fmt = type(axis.get_major_formatter()).__name__
    if fmt not in ("FixedFormatter", "StrCategoryFormatter", "FuncFormatter"):
        return None
    labels = axis.get_ticklabels()
    return {
        "pos": _floats(axis.get_ticklocs()),
        "labels": [t.get_text() for t in labels],
        "rotation": float(labels[0].get_rotation()) if labels else 0.0,
    }


def capture_axes(ax):
    bar_patches, bars = set(), []
    for cont in ax.containers:
        if isinstance(cont, BarContainer):
            rects = list(cont.patches)
            bar_patches.update(rects)
            bars.append({
                "label": cont.get_label(),
                "x": _floats([r.get_x() for r in rects]),
                "y": _floats([r.get_y() for r in rects]),
                "w": _floats([r.get_width() for r in rects]),
                "h": _floats([r.get_height() for r in rects]),
                "color": [to_hex(r.get_facecolor()) for r in rects],
            })

    lines = []
    for ln in ax.get_lines():
        lines.append({
            "x": _floats(ln.get_xdata()), "y": _floats(ln.get_ydata()),
            "color": to_hex(ln.get_color()), "alpha": ln.get_alpha(),
            "ls": ln.get_linestyle(), "lw": ln.get_linewidth(),
            "marker": str(ln.get_marker()), "label": ln.get_label(),
            "kind": _kind(ln, ax), "zorder": ln.get_zorder(),
        })

    scatters, areas = [], []
    for c in ax.collections:
        if isinstance(c, PathCollection):
            path = c.get_paths()[0]
            scatters.append({
                "xy": _floats(c.get_offsets()),
                "rgba": np.asarray(c.get_facecolors(), dtype=float),
                "sizes": _floats(c.get_sizes()),
                "label": c.get_label(), "zorder": c.get_zorder(),
                "marker_vertices": np.asarray(path.vertices, dtype=float),
                "marker_codes": (np.asarray(path.codes, dtype=int)
                                 if path.codes is not None else np.zeros(0, int)),
            })
        elif isinstance(c, PolyCollection):
            fc = c.get_facecolor()
            areas.append({
                "polys": [_floats(p.vertices) for p in c.get_paths()],
                "rgba": np.asarray(fc[0] if len(fc) else (0, 0, 0, 0), dtype=float),
                "label": c.get_label(), "zorder": c.get_zorder(),
            })

    rects = []
    for p in ax.patches:
        if p in bar_patches or not isinstance(p, Rectangle):
            continue
        rects.append({
            "xy": _floats(p.get_xy()), "w": float(p.get_width()), "h": float(p.get_height()),
            "fill": bool(p.get_fill()),
            "facecolor": np.asarray(to_rgba_array(p.get_facecolor())[0]),
            "edgecolor": np.asarray(to_rgba_array(p.get_edgecolor())[0]),
            "ls": p.get_linestyle(), "lw": p.get_linewidth(),
        })

    images = []
    for im in ax.images:
        images.append({
            "array": _floats(im.get_array()),
            "extent": _floats(im.get_extent()),
            "cmap": im.get_cmap().name,
            "clim": _floats(im.get_clim()),
            "colorbar": im.colorbar is not None,
        })

    texts = []
    for t in ax.texts:
        box = t.get_bbox_patch()
        texts.append({
            "text": t.get_text(), "xy": _floats(t.get_position()), "kind": _kind(t, ax),
            "ha": t.get_ha(), "va": t.get_va(), "size": float(t.get_fontsize()),
            "color": to_hex(t.get_color()), "weight": str(t.get_fontweight()),
            "box": None if box is None else to_hex(box.get_facecolor()),
        })

    legend = ax.get_legend()
    return {
        "title": ax.get_title(),
        "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
        "xscale": ax.get_xscale(), "yscale": ax.get_yscale(),
        "xlim": _floats(ax.get_xlim()), "ylim": _floats(ax.get_ylim()),
        "xticks": _ticks(ax.xaxis), "yticks": _ticks(ax.yaxis),
        "axis_on": bool(ax.axison) and ax.xaxis.get_visible(),
        "no_ticks": len(ax.get_xticks()) == 0 and len(ax.get_yticks()) == 0,
        "legend": None if legend is None else {
            "ncol": int(getattr(legend, "_ncols", 1)),
            "labels": [t.get_text() for t in legend.get_texts()],
        },
        "lines": lines, "scatters": scatters, "areas": areas, "bars": bars,
        "rects": rects, "images": images, "texts": texts,
    }


def capture_figure(fig):
    fig.canvas.draw()  # fills in tick labels
    colorbar_axes = {im.colorbar.ax for ax in fig.axes for im in ax.images
                     if im.colorbar is not None}
    sup = fig._suptitle.get_text() if fig._suptitle is not None else ""
    return {"suptitle": sup,
            "axes": [capture_axes(ax) for ax in fig.axes if ax not in colorbar_axes]}


# --------------------------------------------------------------------------
# Saving: a JSON tree with every array pulled out into the same .npz
# --------------------------------------------------------------------------

def save_tree(tree, path):
    arrays = {}

    def pull(x):
        if isinstance(x, np.ndarray):
            key = f"a{len(arrays)}"
            arrays[key] = x
            return {"__array__": key}
        if isinstance(x, dict):
            return {k: pull(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [pull(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x

    meta = json.dumps(pull(tree))
    np.savez_compressed(path, __meta__=np.array(meta), **arrays)


def load_tree(path):
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}

    def push(x):
        if isinstance(x, dict):
            if set(x) == {"__array__"}:
                return arrays[x["__array__"]]
            return {k: push(v) for k, v in x.items()}
        if isinstance(x, list):
            return [push(v) for v in x]
        return x

    return push(json.loads(str(arrays.pop("__meta__"))))


# --------------------------------------------------------------------------
# I-JEPA: load once if that is safe, encode each image once
# --------------------------------------------------------------------------

_POOLED: dict[str, object] = {}
_MODEL = {"model": None, "rng_neutral": None}


def _patch_transformers():
    import torch
    import transformers

    original = transformers.AutoModel.from_pretrained

    def memo_forward(model):
        real_forward = model.forward

        def forward(*args, **kwargs):
            pv = kwargs.get("pixel_values", args[0] if args else None)
            key = hashlib.sha1(pv.detach().cpu().numpy().tobytes()).hexdigest()
            if key not in _POOLED:
                out = real_forward(*args, **kwargs)
                # same op the notebooks use, keepdim so their .mean(dim=1) is exact
                _POOLED[key] = out.last_hidden_state.mean(dim=1, keepdim=True).detach()
            return types.SimpleNamespace(last_hidden_state=_POOLED[key])

        model.forward = forward
        return model

    def from_pretrained(*args, **kwargs):
        if _MODEL["rng_neutral"] and _MODEL["model"] is not None:
            return _MODEL["model"]
        before = torch.get_rng_state()
        model = memo_forward(original(*args, **kwargs))
        neutral = torch.equal(before, torch.get_rng_state())
        if _MODEL["rng_neutral"] is None:
            print(f"[runner] model load {'leaves' if neutral else 'changes'} torch's "
                  f"random state; {'loading once' if neutral else 'reloading per notebook'}")
        _MODEL["rng_neutral"] = neutral
        _MODEL["model"] = model if neutral else None
        return model

    transformers.AutoModel.from_pretrained = from_pretrained


def _patch_requests():
    """Retry dropped connections. HTTP errors (the horse photo's 404) still reach the notebook."""
    import requests

    real_get = requests.get

    def get(*args, **kwargs):
        for attempt in range(6):
            try:
                return real_get(*args, **kwargs)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 5:
                    raise
                time.sleep(2 * (attempt + 1))

    requests.get = get


# --------------------------------------------------------------------------
# Running one notebook
# --------------------------------------------------------------------------

class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _cell_sources(nb_path, cells):
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    picked = [nb["cells"][i] for i in cells] if cells is not None else code
    out = []
    for c in picked:
        src = "".join(c["source"])
        if src.lstrip().startswith("%%"):
            continue  # %%bash pip install cells
        out.append("\n".join(l for l in src.splitlines()
                             if not l.lstrip().startswith(("!", "%"))))
    return out


def run(run_id, nb_rel, cells, figure_names):
    SERIES.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    shown = []

    def show(*_a, **_k):
        for num in plt.get_fignums():
            shown.append(capture_figure(plt.figure(num)))
        plt.close("all")

    plt.show = show
    log_path = SERIES / f"{run_id}_stdout.txt"
    t0 = time.time()
    ok = True
    with open(log_path, "w", encoding="utf-8") as log, \
            contextlib.redirect_stdout(_Tee(sys.__stdout__, log)):
        print(f"[runner] {run_id}: {nb_rel}")
        cwd = os.getcwd()
        os.chdir(WORK)
        ns = {"__name__": "__main__"}
        try:
            for src in _cell_sources(ROOT / nb_rel, cells):
                exec(compile(src, str(nb_rel), "exec"), ns)
        except Exception:
            ok = False
            traceback.print_exc(file=sys.stdout)
        finally:
            os.chdir(cwd)
            plt.close("all")
            del ns
            gc.collect()

    tar = WORK / "data" / "cifar-100-python.tar.gz"
    if tar.exists() and (WORK / "data" / "cifar-100-python").is_dir():
        tar.unlink()  # torchvision checks the extracted files, not the archive

    for i, fig in enumerate(shown):
        name = figure_names[i] if i < len(figure_names) else f"{run_id}_figure_{i + 1}"
        save_tree(fig, SERIES / f"{name}.npz")
    status = "ok" if ok and len(shown) == len(figure_names) else "CHECK"
    print(f"[runner] {run_id}: {status}, {len(shown)} figure(s) "
          f"(expected {len(figure_names)}), {time.time() - t0:.0f}s")
    return status


def main():
    wanted = set(sys.argv[1:])
    _patch_transformers()
    _patch_requests()
    results = {}
    for run_id, nb, cells, names in RUNS:
        if wanted and run_id not in wanted:
            continue
        free = shutil.disk_usage(ROOT).free / 1e9
        print(f"[runner] free disk {free:.2f} GB")
        if free < 0.5:
            print("[runner] stopping: less than 0.5 GB free")
            break
        results[run_id] = run(run_id, nb, cells, names)
    print("\n[runner] summary:", json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
