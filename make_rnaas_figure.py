"""The single figure for the RNAAS note: data and fits, where the models differ, and the planet radius.

Run after analyze.py:  python make_rnaas_figure.py
Writes figures/rnaas_figure.pdf and figures/rnaas_figure.png
"""

import sys
import warnings
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from exoringpy import bayes, plotting

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
import run_inference as R  # noqa: E402

TARGETS = ("hip41378f", "kepler51b")
N_DRAWS = 60  # posterior draws used for the model-difference band


def binned(t, f, e, width_days):
    edges = np.arange(t.min(), t.max() + width_days, width_days)
    idx = np.digitize(t, edges)
    out = []
    for k in np.unique(idx):
        m = idx == k
        w = 1 / e[m] ** 2
        out.append((np.sum(w * t[m]) / w.sum(), np.sum(w * f[m]) / w.sum(), 1 / np.sqrt(w.sum())))
    return np.array(out).T


def main():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7})
    fig, axes = plt.subplots(3, 2, figsize=(7.1, 6.4), gridspec_kw={"height_ratios": [1.6, 1, 1]})
    rng = np.random.default_rng(1)
    for col, key in enumerate(TARGETS):
        t, f, e, meta = R.load(key)
        post = {}
        nested = {}
        for ringed in (False, True):
            name = f"{key}_{'rings' if ringed else 'sphere'}"
            nested[ringed] = bayes.NestedResult.load(R.RESULTS / f"{name}_nested.npz")
            post[ringed] = bayes.Posterior(R.base_model(key, meta, ringed), t, f, e, R.priors_for(key, ringed))
        best_s, best_r = post[False].build(nested[False].best), post[True].build(nested[True].best)
        ln_k = nested[True].log_z - nested[False].log_z

        # (a) data and best fits
        ax = axes[0, col]
        tt = np.linspace(t.min(), t.max(), 3000)
        ax.plot(t * 24, f, "o", ms=1.6, color=plotting.TEXT_2, alpha=0.35, mec="none", label="Data")
        tb, fb, eb = binned(t, f, e, (60 if key == "hip41378f" else 30) / 1440)
        ax.errorbar(tb * 24, fb, eb, fmt="o", ms=3, color=plotting.TEXT, elinewidth=0.8, capsize=0, label="Binned")
        ax.plot(tt * 24, best_s.light_curve(tt), color=plotting.PLAIN, lw=2, label="Puffy sphere")
        ax.plot(tt * 24, best_r.light_curve(tt), color=plotting.RINGED, lw=2, ls="--", label="Planet + rings")
        ax.set_title(f"{meta['label']} ({meta['n_transits']} transits)", loc="left")
        ax.text(0.03, 0.42, f"ln K(rings/sphere) = {ln_k:+.1f}", transform=ax.transAxes, color=plotting.TEXT, ha="left")
        ax.set_ylabel("Relative flux" if col == 0 else "")
        ax.set_xlabel("Hours from mid-transit")
        if col == 0:
            ax.legend(frameon=False, loc="lower right")

        # (b) ringed minus sphere, at 1-minute cadence, for posterior draws of each model
        ax = axes[1, col]
        t1 = np.arange(t.min(), t.max(), 1 / 1440)
        fine = lambda m: replace(m, supersample=1, exposure_time=0.0)
        diffs = []
        for _ in range(N_DRAWS):
            ps = nested[False].samples[rng.integers(len(nested[False].samples))]
            pr = nested[True].samples[rng.integers(len(nested[True].samples))]
            diffs.append(fine(post[True].build(pr)).light_curve(t1) - fine(post[False].build(ps)).light_curve(t1))
        lo, hi = np.percentile(np.array(diffs) * 1e6, [16, 84], axis=0)
        best_diff = (fine(best_r).light_curve(t1) - fine(best_s).light_curve(t1)) * 1e6
        ax.fill_between(t1 * 24, lo, hi, color=plotting.RINGED, alpha=0.18, lw=0, label="68% of posterior draws")
        ax.plot(t1 * 24, best_diff, color=plotting.RINGED, lw=2, label="Best fits")
        ax.axhline(0, color=plotting.TEXT_2, lw=0.8)
        ax.set_ylabel("Rings − sphere (ppm)" if col == 0 else "")
        ax.set_xlabel("Hours from mid-transit (1-min cadence)")
        if col == 0:
            ax.legend(frameon=False, loc="lower right")

        # (c) planet radius
        ax = axes[2, col]
        r_star = A.SYSTEMS[key]["r_star"]
        for ringed, color, label in ((False, plotting.PLAIN, "Puffy sphere"), (True, plotting.RINGED, "Planet + rings")):
            rp = nested[ringed].samples[:, list(nested[ringed].names).index("rp")] * r_star * A.R_SUN_IN_R_EARTH
            bins = np.linspace(2, 11, 90)
            ax.hist(rp, bins=bins, density=True, histtype="stepfilled", alpha=0.3, color=color)
            ax.hist(rp, bins=bins, density=True, histtype="step", lw=1.5, color=color, label=label)
        ax.set_xlabel(r"Planet radius ($R_\oplus$)")
        ax.set_ylabel("Posterior density" if col == 0 else "")
        ax.set_yticks([])
        if col == 0:
            ax.legend(frameon=False, loc="upper left")

    for ax in axes.ravel():
        plotting._style_axes(ax)
    for ax, letter in zip(axes.ravel(), "abcdef"):
        ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(A.FIG / f"rnaas_figure.{ext}", dpi=300)
    print("wrote", A.FIG / "rnaas_figure.pdf")


if __name__ == "__main__":
    main()
