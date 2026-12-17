"""
validation_plots.py

For each ONNX model in models_onnx/, loads the test split of the training data,
runs the model, inverts preprocessing, and generates a 2x2 residual plot:

    (Δ_pred - Δ_truth)  vs  Δ_truth

for the four delta-nLL outputs: pre-fit expected, observed, pre-fit expected Asimov,
observed Asimov.

Usage:
    python validation_plots.py [--max-events N] [--out-dir DIR] [--panels] [model1.onnx ...]

--panels also writes each residual panel as its own figure, with the 2x2's axis ranges.

If no model files are given, all *.onnx in models_onnx/ are processed.
"""

import os
import sys
import json
import re
import argparse
import subprocess
import numpy as np
import onnx
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LogNorm
from matplotlib.ticker import ScalarFormatter
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olll_transforms  # noqa: E402

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (script lives in tools/)
MODELS_ONNX   = os.path.join(BASE_DIR, "models_onnx")

SUBPLOT_TITLES = ["Pre-fit expected", "Observed", "Pre-fit expected Asimov", "Observed Asimov"]

# Max test-set events used for plotting (keeps plots fast; set None to use all)
DEFAULT_MAX_EVENTS = None


# ---------------------------------------------------------------------------
# Preprocessing helpers  (must match experiment.py exactly)
# ---------------------------------------------------------------------------

def log_w_negatives(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log(np.abs(x) + 1.0)

def inv_log_w_negatives(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * (np.exp(np.abs(x)) - 1.0)

def preprocess_features(features: np.ndarray, mean, std, pipeline=None) -> np.ndarray:
    """Apply the feature preprocessing pipeline used during training.

    pipeline: ordered list of transform names, e.g. ["standardization"] or
              ["log_w_negatives", "standardization"].  Extracted from the
              run_config stored in the ONNX metadata (cfg['data']['trafos']).
              Defaults to the old hard-coded behaviour if None.
    """
    if pipeline is None:
        pipeline = ["log_w_negatives", "standardization"]
    x = features.astype(np.float64)
    for step in pipeline:
        if step == "log_w_negatives":
            x = log_w_negatives(x)
        elif step == "standardization":
            x = (x - np.array(mean)) / np.array(std)
        # Unknown steps are silently skipped; add cases here as needed.
    return x.astype(np.float32)

def inverse_preprocess_nLLs(prepd: np.ndarray, mean, std,
                             pipeline=None, nll_bounds=None) -> np.ndarray:
    if pipeline is None:
        pipeline = ["log_w_negatives", "standardization"]
    # per-output spec: {"per_output": [[log, standardization], [asinh, ...], ...],
    # "asinh_scale": s} — each output column has its own pipeline.
    if isinstance(pipeline, dict) and "per_output" in pipeline:
        per_output = [list(p) for p in pipeline["per_output"]]
        scale = float(pipeline.get("asinh_scale", 1.0))
        mean = np.asarray(mean); std = np.asarray(std)
        x = prepd.astype(np.float64).copy()
        for c in range(x.shape[1]):
            col = x[:, c]
            for step in reversed(per_output[c]):
                if step == "standardization":
                    col = col * std[c] + mean[c]
                elif step == "asinh":
                    col = scale * np.sinh(col)
                elif step == "log":
                    col = np.exp(col)
                elif step == "log_w_negatives":
                    col = inv_log_w_negatives(col)
            x[:, c] = col
        return x
    nll_bounds = nll_bounds or {}
    x = prepd.astype(np.float64)
    for step in reversed(pipeline):
        if step == "standardization":
            x = x * np.array(std) + np.array(mean)
        elif step == "log_w_negatives":
            x = inv_log_w_negatives(x)
        elif step == "logit_bounded":
            lo = np.array(nll_bounds["lo"])
            hi = np.array(nll_bounds["hi"])
            x = lo + (hi - lo) / (1.0 + np.exp(-x))
    return x


# ---------------------------------------------------------------------------
# Data loading  (mmap + sorted indices — avoids loading the full file)
# ---------------------------------------------------------------------------

def load_test_split(cfg: dict, standardization: dict, max_events: int | None):
    """
    Replicates experiment.py init_data() + _init_dataloader() for the test split.
    Returns:
        features_prepd  (N, n_features)  float32  — preprocessed, ready for ONNX
        nLLs_raw        (N, 4)           float64  — raw delta-nLLs (ground truth)
    """
    dataset   = cfg["data"]["dataset"]
    if isinstance(dataset, list):
        dataset = dataset[0]

    data_path = cfg["data"]["data_path"]
    # configs written as ${oc.env:VAR,default} (release and ww_retrain configs) keep
    # the interpolation in the stored run_config: resolve it as Hydra would
    data_path = re.sub(r"\$\{oc\.env:([A-Za-z_]+)(?:,([^}]*))?\}",
                       lambda m: os.environ.get(m.group(1), m.group(2) or ""), data_path)
    if not os.path.isabs(data_path):
        data_path = os.path.join(BASE_DIR, data_path)
    # older exports stored the absolute data path of the site they were trained on: off that site, read
    # the same dataset from this site's DATA_DIR
    if not os.path.isfile(os.path.join(data_path, f"{dataset}.npy")) and os.environ.get("DATA_DIR"):
        data_path = os.environ["DATA_DIR"]

    train_frac, _, val_frac = cfg["data"]["train_test_val"]
    subsample = cfg["data"].get("subsample")

    npy_path  = os.path.join(data_path, f"{dataset}.npy")
    val_path  = os.path.join(data_path, f"{dataset}_val.npy")
    test_path = os.path.join(data_path, f"{dataset}_test.npy")

    if os.path.exists(val_path):
        # <dataset>{,_val,_test}.npy is a FIXED on-disk split: _test.npy IS the
        # test set. Matches experiment.init_data, which honours the split rather
        # than concatenating and reshuffling (the train block may oversample a
        # region, so a reshuffle would leak duplicated train rows into test).
        data_test = np.array(np.load(test_path, allow_pickle=True))
    else:
        mmap = np.load(npy_path, mmap_mode="r", allow_pickle=True)
        N    = len(mmap)
        np.random.seed(1234)
        perm = np.random.permutation(N)

        n_train = int(N * train_frac)
        if subsample:
            n_train = min(int(subsample), n_train)
        n_val     = max(int(n_train * val_frac / train_frac), 1)
        test_idx  = np.sort(perm[n_train + n_val:])
        data_test = mmap[test_idx]

    if max_events and len(data_test) > max_events:
        rng = np.random.default_rng(seed=42)
        idx = rng.choice(len(data_test), max_events, replace=False)
        data_test = data_test[np.sort(idx)]

    features = data_test[:, :-8]
    nLLs_all = data_test[:, -8:].astype(np.float64)
    nLL0     = nLLs_all[:, ::2].copy()   # (N, 4) baseline nLL values (even cols, before subtraction)
    for i in range(4):
        nLLs_all[:, 2 * i + 1] -= nLLs_all[:, 2 * i]
    nLLs_raw = nLLs_all[:, 1::2]   # (N, 4) delta-nLLs

    feat_mean = standardization["features_mean"][0]
    feat_std  = standardization["features_std"][0]

    # Build the feature pipeline from the stored config, preserving the
    # exact sequence of transforms applied during training.  A single trafos
    # group is assumed (multi-group would require per-group mean/std storage).
    trafos = cfg.get("data", {}).get("trafos") or {}
    feat_pipeline = []
    for trafo_fns in trafos.values():
        if isinstance(trafo_fns, list):
            feat_pipeline.extend(trafo_fns)

    features_prepd = preprocess_features(
        features, feat_mean, feat_std,
        pipeline=feat_pipeline if feat_pipeline else None,
    )

    return features_prepd, nLLs_raw, nLL0, features


# ---------------------------------------------------------------------------
# ONNX inference
# ---------------------------------------------------------------------------

def run_onnx(session: ort.InferenceSession, features: np.ndarray,
             batch_size: int = 4096) -> np.ndarray:
    """Run ONNX model in batches, return first 4 outputs (mean predictions).
    AmplitudeMLPWrapper ignores global_token so the exported model only has 'features'."""
    input_names = {i.name for i in session.get_inputs()}
    all_preds = []
    for start in range(0, len(features), batch_size):
        chunk = features[start:start + batch_size]
        feed  = {"features": chunk}
        if "global_token" in input_names:
            feed["global_token"] = np.zeros(len(chunk), dtype=np.int64)
        out = session.run(None, feed)[0]
        all_preds.append(out[:, :4])   # first 4 = mean predictions (HETEROSC has 8 outputs)
    return np.concatenate(all_preds, axis=0)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

# exp (0) + expA (2) share x limits; obs (1) + obsA (3) share x limits.
_EXP_IDX = [0, 2]
_OBS_IDX = [1, 3]
_FONTSIZE   = 15


PERCENTILE_CUTS = [None, 99.999, 99.99, 99.9, 99, 95]

# Per-dataset final cuts: (pct_exp, pct_obs). Pattern matched against dataset name.
# pct=None → no cut (full range). Checked in order; first match wins.
FINAL_CUTS = [
    ('1908',              (99.999, 99.95)),   # ATLAS-SUSY-2018-32 (arXiv:1908.08215)
    ('1909',              (99.95,  99.95)),   # ATLAS-SUSY-2019-08 (arXiv:1909.09226)
    ('offshell-higgsino', (None,   None)),    # ATLAS-SUSY-2021-06 offshell higgsinos
    ('offshell-winobino', (None,   None)),    # ATLAS-SUSY-2021-06 offshell wino/bino
    ('onshell-winobino',  (99.99,  99.9)),    # ATLAS-SUSY-2021-06 onshell wino/bino
    ('sleptons',          (99.99,  99.99)),   # ATLAS-SUSY-2019-02 (arXiv:1911.12606)
]


def _get_final_cuts(dataset: str):
    ds = dataset.lower()
    for pattern, cuts in FINAL_CUTS:
        if pattern in ds:
            return cuts
    return (None, None)


def _pct_suffix(pct):
    """None → 'nocut', 99.9 → 'p99p9', 99 → 'p99', 95 → 'p95'."""
    if pct is None:
        return "nocut"
    return "p" + f"{pct}".replace(".", "p")


def _finite_range(arr, pct=None):
    """pct=None → full [min, max]; pct=99 → [1st, 99th percentile]."""
    f = arr[np.isfinite(arr)]
    if pct is None:
        return float(f.min()), float(f.max())
    tail = 100.0 - pct
    return float(np.percentile(f, tail)), float(np.percentile(f, pct))


def _sci_formatter():
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_scientific(True)
    fmt.set_powerlimits((0, 0))
    return fmt


def _savefig_pair(fig, out_path: str) -> None:
    """Write the figure as both .pdf and .png (CLAUDE.md: figures ship as a pair)."""
    stem = out_path[:-4] if out_path.lower().endswith((".pdf", ".png")) else out_path
    for ext in (".pdf", ".png"):
        fig.savefig(stem + ext, dpi=150, bbox_inches="tight")


def _apply_style(ax, xlabel, ylabel, subtitle, plain_x=False):
    if plain_x:   # plain numbers, shortest form (0.05, -0.025, 10), few enough ticks not to collide
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: "0" if abs(v) < 1e-12 else f"{v:.6g}".replace("-", "$-$")))
    else:
        ax.xaxis.set_major_formatter(_sci_formatter())
    ax.yaxis.set_major_formatter(_sci_formatter())
    ax.set_xlabel(xlabel, fontsize=_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=_FONTSIZE)
    ax.set_title(subtitle, fontsize=_FONTSIZE)
    ax.tick_params(labelsize=_FONTSIZE - 1)
    ax.yaxis.get_offset_text().set_fontsize(_FONTSIZE - 3)
    ax.xaxis.get_offset_text().set_fontsize(_FONTSIZE - 3)


def _make_plot(fig, axes, xs, ys, xlabel, ylabel, title, pct=None, pct_exp=None, pct_obs=None,
               caxes=None, labels=None, subtitles=True, same_y=False, plain_x=False, same_z=False):
    """caxes: one colorbar axis per panel (fixed layout) instead of stealing room from each panel;
    labels: one (xlabel, ylabel) per panel instead of the shared pair; subtitles=False: no panel titles;
    same_y: one y range for all four panels (the union of theirs); plain_x: x tick labels as plain numbers
    (0.01, 10), no x10^n multiplier; same_z: one colour scale (counts) for all four panels."""
    #fig.suptitle(title, fontsize=_FONTSIZE + 2, y=1.01)

    cmap = plt.cm.plasma.copy()
    cmap.set_bad("white")

    _pe = pct_exp if pct_exp is not None else pct
    _po = pct_obs if pct_obs is not None else pct

    exp_abs = max(abs(_finite_range(xs[i], _pe)[j]) for i in _EXP_IDX for j in (0, 1))
    obs_abs = max(abs(_finite_range(xs[i], _po)[j]) for i in _OBS_IDX for j in (0, 1))
    x_limits = {i: (-exp_abs, exp_abs) for i in _EXP_IDX}
    x_limits.update({i: (-obs_abs, obs_abs) for i in _OBS_IDX})
    y_ranges = [_finite_range(ys[i], _pe if i in _EXP_IDX else _po) for i in range(len(ys))]
    if same_y:
        y_ranges = [(min(r[0] for r in y_ranges), max(r[1] for r in y_ranges))] * len(ys)

    hists = []
    for i in range(len(xs)):
        n_bins = max(40, min(80, int(np.sqrt(len(xs[i]) / 10))))
        hists.append(np.histogram2d(xs[i], ys[i], bins=[n_bins, n_bins], range=[x_limits[i], y_ranges[i]]))
    vmax_all = max(h[0].max() for h in hists)

    for i, (ax, subtitle) in enumerate(zip(np.ravel(axes), SUBPLOT_TITLES)):
        x_lo, x_hi = x_limits[i]
        y_lo, y_hi = y_ranges[i]
        counts, xedges, yedges = hists[i]
        counts_ma = np.ma.masked_where(counts == 0, counts)

        im = ax.pcolormesh(
            xedges, yedges, counts_ma.T,
            norm=LogNorm(vmin=1, vmax=vmax_all if same_z else counts.max()),
            cmap=cmap, rasterized=True,
        )
        if caxes is None:
            cb = ax.figure.colorbar(im, ax=ax)
        elif caxes[i] is not None:
            cb = ax.figure.colorbar(im, cax=caxes[i])
        else:
            cb = None
        if cb is not None:
            cb.set_label("counts", fontsize=_FONTSIZE - 1)
            cb.ax.tick_params(labelsize=_FONTSIZE - 1)

        ax.axvline(0, color="black", lw=0.6, ls="--")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        xl, yl = labels[i] if labels is not None else (xlabel, ylabel)
        _apply_style(ax, xl, yl, subtitle if subtitles else "", plain_x=plain_x)


def _symlog_bins(lo: float, hi: float, linthresh: float,
                 n_log: int = 60, n_lin: int = 30) -> np.ndarray:
    """Bins that are uniform in symlog space — bars look equal-width on a symlog axis."""
    parts = []
    if lo < -linthresh:
        parts.append(-np.geomspace(-lo, linthresh, n_log + 1)[:-1])
    parts.append(np.linspace(max(lo, -linthresh), min(hi, linthresh), n_lin + 1))
    if hi > linthresh:
        parts.append(np.geomspace(linthresh, hi, n_log + 1)[1:])
    return np.unique(np.concatenate(parts))


def make_histogram_plots(nLLs_truth: np.ndarray, title: str, out_dir: str, stem: str,
                         pct=None) -> None:
    """Two 2×2 grids of delta-nLL histograms: log-y/linear-x and log-y/symlog-x."""
    # Pre-compute shared x-limits per group (exp+expA and obs+obsA)
    def _group_range(indices):
        lo = min(_finite_range(nLLs_truth[np.isfinite(nLLs_truth[:, i]), i], pct)[0]
                 for i in indices)
        hi = max(_finite_range(nLLs_truth[np.isfinite(nLLs_truth[:, i]), i], pct)[1]
                 for i in indices)
        return lo, hi

    group_lims = {i: _group_range(_EXP_IDX) for i in _EXP_IDX}
    group_lims.update({i: _group_range(_OBS_IDX) for i in _OBS_IDX})

    for xscale, suffix in [("linear", "linx"), ("symlog", "symlogx")]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 10))
        # fig.suptitle(f"{title} — nLL$_1$ distribution ({xscale} x)",
        #              fontsize=_FONTSIZE + 2, y=1.01)

        for i, (ax, subtitle) in enumerate(zip(axes.flat, SUBPLOT_TITLES)):
            vals   = nLLs_truth[:, i]
            finite = vals[np.isfinite(vals)]
            lo, hi = group_lims[i]

            if xscale == "symlog":
                # linthresh at the median |val| so the linear region covers
                # the dense central band; at least 0.01 to avoid log(0).
                nonzero = np.abs(finite[finite != 0.0])
                linthresh = float(np.median(nonzero)) if len(nonzero) else 1.0
                linthresh = max(linthresh, 1e-2)
                bins = _symlog_bins(lo, hi, linthresh)
                ax.set_xscale("symlog", linthresh=linthresh)
            else:
                bins = 200

            ax.hist(finite, bins=bins, range=(lo, hi) if xscale == "linear" else None,
                    color="steelblue", alpha=0.85)
            ax.set_xlim(lo, hi)
            ax.set_yscale("log")
            ax.axvline(0, color="black", lw=0.8, ls="--")
            ax.set_xlabel(r"nLL$_1$", fontsize=_FONTSIZE)
            ax.set_ylabel("counts", fontsize=_FONTSIZE)
            ax.set_title(subtitle, fontsize=_FONTSIZE)
            ax.tick_params(labelsize=_FONTSIZE - 1)
            ax.yaxis.set_major_formatter(_sci_formatter())

        fig.tight_layout()
        out_path = os.path.join(out_dir, f"{stem}_hist_{suffix}.pdf")
        _savefig_pair(fig, out_path)
        plt.close(fig)
        print(f"  Saved: {out_path}")


PANEL_SLUGS = ["prefit_exp", "obs", "prefit_expA", "obsA"]


def make_residual_plot(nLLs_truth: np.ndarray, nLLs_pred: np.ndarray,
                       title: str, out_path: str, pct=None, pct_exp=None, pct_obs=None,
                       panels: bool = False) -> None:
    global _FONTSIZE
    old_fs, _FONTSIZE = _FONTSIZE, _PANEL_FONTSIZE
    try:
        with plt.rc_context(_PANEL_RC):
            _make_panels(nLLs_truth, nLLs_pred, stem, pct, pct_exp, pct_obs)
    finally:
        _FONTSIZE = old_fs


def _make_panels(nLLs_truth, nLLs_pred, stem, pct, pct_exp, pct_obs):
    residuals = nLLs_pred - nLLs_truth
    xs = [residuals[:, i] for i in range(4)]
    ys = [nLLs_truth[:, i] for i in range(4)]
    kw = dict(xlabel=r"$\mathrm{nLL}_{1,\mathrm{pred}} - \mathrm{nLL}_{1,\mathrm{truth}}$",
              ylabel=r"$\mathrm{nLL}_{1,\mathrm{truth}}$",
              title=title, pct=pct, pct_exp=pct_exp, pct_obs=pct_obs)

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    _make_plot(fig, axes, xs, ys, **kw)
    fig.tight_layout()
    _savefig_pair(fig, out_path)
    plt.close(fig)
    print(f"  Saved: {out_path}")

    if panels:
        stem = out_path[:-4] if out_path.lower().endswith((".pdf", ".png")) else out_path
        make_panels(nLLs_truth, nLLs_pred, stem, pct=pct, pct_exp=pct_exp, pct_obs=pct_obs)


# panel geometry in inches: every panel has the same plot box, only the last (rightmost in the paper) carries the
# colour bar, which all four share, so its page is wider; include them in LaTeX at the same height
_BOX_W, _BOX_H, _LEFT, _BOTTOM, _TOP, _RIGHT = 3.1, 3.8, 1.15, 1.05, 0.45, 0.6
_CB_GAP, _CB_W, _CB_RIGHT = 0.1, 0.19, 0.95
# LaTeX text (Computer Modern, as in the paper and its limit plots), sized for four panels side by side in the paper
_PANEL_RC = {"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]}
_PANEL_FONTSIZE = 22


def make_panels(nLLs_truth, nLLs_pred, stem, pct=None, pct_exp=None, pct_obs=None):
    """The four residual panels, one figure each (<stem>_<panel>.pdf/.png): no title, the axes name the likelihood,
    one y range and one colour scale for all four, the colour bar only on the last panel."""
    global _FONTSIZE
    old_fs, _FONTSIZE = _FONTSIZE, _PANEL_FONTSIZE
    try:
        with plt.rc_context(_PANEL_RC):
            _make_panels(nLLs_truth, nLLs_pred, stem, pct, pct_exp, pct_obs)
    finally:
        _FONTSIZE = old_fs


def _make_panels(nLLs_truth, nLLs_pred, stem, pct, pct_exp, pct_obs):
    residuals = nLLs_pred - nLLs_truth
    xs = [residuals[:, i] for i in range(4)]
    ys = [nLLs_truth[:, i] for i in range(4)]
    figs, axs, caxs = [], [], []
    for i in range(4):
        last = i == 3
        fw = _LEFT + _BOX_W + (_CB_GAP + _CB_W + _CB_RIGHT if last else _RIGHT)
        fh = _BOTTOM + _BOX_H + _TOP
        f = plt.figure(figsize=(fw, fh))
        axs.append(f.add_axes([_LEFT / fw, _BOTTOM / fh, _BOX_W / fw, _BOX_H / fh]))
        caxs.append(f.add_axes([(_LEFT + _BOX_W + _CB_GAP) / fw, _BOTTOM / fh, _CB_W / fw, _BOX_H / fh])
                    if last else None)
        figs.append(f)
    labels = [(rf"$\log L^{{\mathrm{{{s}}}}}_{{\mu=1,\,\mathrm{{true}}}} - \log L^{{\mathrm{{{s}}}}}_{{\mu=1,\,\mathrm{{NN}}}}$",
               rf"$-\log L^{{\mathrm{{{s}}}}}_{{\mu=1}}$")
              for s in ("exp", "obs", r"exp,\,Asimov", r"obs,\,Asimov")]
    _make_plot(None, axs, xs, ys, None, None, None, pct=pct, pct_exp=pct_exp, pct_obs=pct_obs, caxes=caxs,
               labels=labels, subtitles=False, same_y=True, plain_x=True, same_z=True)
    for f, slug in zip(figs, PANEL_SLUGS):
        out = f"{stem}_{slug}"
        f.savefig(out + ".pdf")           # no bbox_inches="tight": it would crop each panel differently
        plt.close(f)
        # the png is rasterised from the pdf: usetex png output would need dvipng
        subprocess.run(["pdftoppm", "-png", "-r", "150", "-singlefile", out + ".pdf", out], check=True)
    print(f"  Saved: {stem}_{{{','.join(PANEL_SLUGS)}}}.pdf")


def make_relative_residual_plot(nLLs_truth: np.ndarray, nLLs_pred: np.ndarray,
                                title: str, out_path: str, pct=None, pct_exp=None, pct_obs=None) -> None:
    """Same layout but x-axis shows (pred - truth) / truth (relative residual)."""
    MIN_TRUTH = 1e-3
    xs, ys = [], []
    for i in range(4):
        truth = nLLs_truth[:, i]
        pred  = nLLs_pred[:, i]
        mask  = np.abs(truth) >= MIN_TRUTH
        xs.append((pred[mask] - truth[mask]) / truth[mask])
        ys.append(truth[mask])

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    _make_plot(fig, axes, xs, ys,
               xlabel=r"$(\mathrm{nLL}_{1,\mathrm{pred}} - \mathrm{nLL}_{1,\mathrm{truth}})\,/\,\mathrm{nLL}_{1,\mathrm{truth}}$",
               ylabel=r"$\mathrm{nLL}_{1,\mathrm{truth}}$",
               title=title, pct=pct, pct_exp=pct_exp, pct_obs=pct_obs)
    fig.tight_layout()
    _savefig_pair(fig, out_path)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _base_data_cfg(path: str) -> dict:
    """The data block (dataset, data_path, split) of a base model: its ONNX's run_config or a run YAML."""
    if path.endswith(".onnx"):
        md = {p.key: p.value for p in onnx.load(path).metadata_props}
        return yaml.safe_load(md["run_config"])["data"]
    return yaml.safe_load(open(path))["data"]


def process_model(onnx_path: str, out_dir: str, max_events: int | None, panels: bool = False,
                  test_from: str | None = None) -> None:
    model_name = os.path.splitext(os.path.basename(onnx_path))[0]
    print(f"\n=== {model_name} ===")

    # --- metadata ---
    m  = onnx.load(onnx_path)
    md = {p.key: p.value for p in m.metadata_props}

    run_config_str = md.get("run_config", "")
    if not run_config_str:
        print("  No run_config — skipping.")
        return

    cfg            = yaml.safe_load(run_config_str)
    standardization = json.loads(md["standardization"])
    nLLs_mean = np.array(standardization["nLLs_mean"][0])
    nLLs_std  = np.array(standardization["nLLs_std"][0])

    nll_pipeline = cfg.get("data", {}).get("nLL_trafos") or None
    nll_lo = standardization.get("nLLs_lo")
    nll_hi = standardization.get("nLLs_hi")
    nll_bounds = ({"lo": nll_lo, "hi": nll_hi} if nll_lo is not None else {})

    # a fine-tune's own test set holds only its new scan points: evaluate it instead on its base model's
    # test block (never in the fine-tune's training), with the base split and this model's preprocessing
    if test_from:
        base = _base_data_cfg(test_from)
        cfg["data"] = {**cfg["data"], **{k: base.get(k) for k in ("dataset", "data_path", "train_test_val", "subsample")}}
        print(f"  Test set from {test_from}: {cfg['data']['dataset']}")

    # --- load test data ---
    print("  Loading test data ...")
    features_prepd, nLLs_truth, nLL0, features_raw = load_test_split(cfg, standardization, max_events=None)
    print(f"  Test events: {len(features_prepd)}")

    # Convert deltas to absolute nLL1 = nLL0 + delta for plots
    nLL1_truth = nLL0 + nLLs_truth

    analysis = md.get("analysis_altname", model_name).strip('"')

    # --- data distribution histograms (in nLL1 space) ---
    #make_histogram_plots(nLL1_truth, analysis, out_dir, model_name)

    # --- run model ---
    print("  Running ONNX inference ...")
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    preds_prepd = run_onnx(session, features_prepd)

    # --- inverse preprocessing → predicted deltas → absolute nLL1 ---
    nLLs_pred = inverse_preprocess_nLLs(preds_prepd, nLLs_mean, nLLs_std,
                                         pipeline=nll_pipeline, nll_bounds=nll_bounds)
    nLL1_pred = nLL0 + nLLs_pred

    # --- cross-check: the same deltas through the deployed decoding
    # (olll_transforms, as olll_publish's closure test) from this file's metadata ---
    d = cfg["data"]
    Xp, _, _ = olll_transforms.preprocess_features(
        np.asarray(features_raw, dtype=np.float64), trafos=d["trafos"],
        mean=np.asarray(standardization["features_mean"][0]),
        std=np.asarray(standardization["features_std"][0]))
    out = session.run(None, {i.name: (Xp.astype(np.float32) if i.name == "features"
                                      else np.zeros(len(Xp), dtype=np.int64))
                             for i in session.get_inputs()})[0]
    deltas_dep = np.array([olll_transforms.undo_preprocess_nLLs(
        o[:4].astype(np.float64), mean=nLLs_mean, std=nLLs_std,
        trafos=d["nLL_trafos"], nll_bounds=nll_bounds or None) for o in out])
    rel = np.abs(deltas_dep - nLLs_pred) / np.maximum(np.abs(deltas_dep), 1e-12)
    print(f"  Deployed-decoding check: max |delta diff| = {np.abs(deltas_dep - nLLs_pred).max():.3g},"
          f" max rel = {rel.max():.3g}")
    mu0_meta = np.array([float(json.loads(md[k])) for k in ("nLL_exp_mu0", "nLL_obs_mu0",
                                                 "nLLA_exp_mu0", "nLLA_obs_mu0") if k in md])
    if len(mu0_meta) == 4:
        print(f"  Row nLL0 vs metadata mu0: max |diff| per output = "
              f"{np.round(np.abs(nLL0 - mu0_meta[None, :]).max(axis=0), 6).tolist()}")

    # --- final plots with per-dataset cuts ---
    dataset_cfg = cfg["data"]["dataset"]
    if isinstance(dataset_cfg, list):
        dataset_cfg = dataset_cfg[0]
    pct_exp_final, pct_obs_final = _get_final_cuts(dataset_cfg)
    np.savez_compressed(os.path.join(out_dir, f"{model_name}_preds.npz"), truth=nLL1_truth, pred=nLL1_pred,
                        analysis=analysis, pct_exp_final=np.nan if pct_exp_final is None else pct_exp_final,
                        pct_obs_final=np.nan if pct_obs_final is None else pct_obs_final)
    make_residual_plot(
        nLL1_truth, nLL1_pred, analysis,
        os.path.join(out_dir, f"{model_name}_residuals_final.pdf"),
        pct_exp=pct_exp_final, pct_obs=pct_obs_final, panels=panels,
    )
    make_relative_residual_plot(
        nLL1_truth, nLL1_pred, analysis,
        os.path.join(out_dir, f"{model_name}_relative_residuals_final.pdf"),
        pct_exp=pct_exp_final, pct_obs=pct_obs_final,
    )

    # --- residual plots (in nLL1 space) — one file per percentile cut ---
    for pct in PERCENTILE_CUTS:
        suf = _pct_suffix(pct)
        make_residual_plot(
            nLL1_truth, nLL1_pred, analysis,
            os.path.join(out_dir, f"{model_name}_residuals_{suf}.pdf"),
            pct=pct, panels=panels,
        )
        make_relative_residual_plot(
            nLL1_truth, nLL1_pred, analysis,
            os.path.join(out_dir, f"{model_name}_relative_residuals_{suf}.pdf"),
            pct=pct,
        )
        #make_histogram_plots(nLL1_truth, analysis, out_dir, f"{model_name}_{suf}", pct=pct)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate residual validation plots for ONNX models.")
    parser.add_argument("models", nargs="*",
                        help="ONNX files to process (default: all in models_onnx/)")
    parser.add_argument("--max-events", type=int, default=DEFAULT_MAX_EVENTS,
                        help="Max test events per model (default: %(default)s; 0 = all)")
    parser.add_argument("--out-dir", default=os.path.join(BASE_DIR, "validation_plots"),
                        help="Output directory for plots (default: %(default)s)")
    parser.add_argument("--panels", action="store_true",
                        help="also write each residual panel as its own figure (<stem>_<panel>.pdf/.png)")
    parser.add_argument("--from-preds", nargs="+", metavar="NPZ",
                        help="redraw only the panels from saved <model>_preds.npz files (no ONNX, no data needed)")
    parser.add_argument("--cut", default="final",
                        help="with --from-preds: 'final' (the per-dataset cuts), 'nocut', or a percentile like 99.9")
    parser.add_argument("--test-from", nargs="+", metavar="BASE",
                        help="one per model: take the test split (dataset, data path, split fractions, subsample) "
                             "from this base model's ONNX or run YAML, e.g. to evaluate a fine-tune on its base model's test set")
    args = parser.parse_args()

    if args.from_preds:
        os.makedirs(args.out_dir, exist_ok=True)
        for npz in args.from_preds:
            d = np.load(npz)
            name = os.path.basename(npz)[:-len("_preds.npz")]
            if args.cut == "final":
                f = lambda v: None if np.isnan(v) else float(v)
                kw, suf = dict(pct_exp=f(d["pct_exp_final"]), pct_obs=f(d["pct_obs_final"])), "final"
            else:
                pct = None if args.cut == "nocut" else float(args.cut)
                pct = int(pct) if pct is not None and pct.is_integer() else pct
                kw, suf = dict(pct=pct), _pct_suffix(pct)
            make_panels(d["truth"], d["pred"], os.path.join(args.out_dir, f"{name}_residuals_{suf}"), **kw)
        return

    max_events = args.max_events or None

    os.makedirs(args.out_dir, exist_ok=True)

    onnx_files = args.models or sorted(
        os.path.join(MODELS_ONNX, f)
        for f in os.listdir(MODELS_ONNX)
        if f.endswith(".onnx") and not f.startswith("._")
    )

    if not onnx_files:
        print("No ONNX files found.")
        sys.exit(1)

    if args.test_from and len(args.test_from) != len(onnx_files):
        sys.exit("--test-from needs one base per model")
    for i, path in enumerate(onnx_files):
        try:
            process_model(path, args.out_dir, max_events, panels=args.panels,
                          test_from=args.test_from[i] if args.test_from else None)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback; traceback.print_exc()

    print("\nAll done.")


if __name__ == "__main__":
    main()
