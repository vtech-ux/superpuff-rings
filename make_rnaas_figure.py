"""The single figure for the RNAAS note: data and fits, where the models differ, and the planet radius.

Run after analyze.py:  python make_rnaas_figure.py
Writes figures/[<run>/]rnaas_figure.pdf and .png

The ringed curve is the best small-planet solution (rp/R* below run_inference.SMALL_MODE_CUT), the one the note
discusses, not the global best fit, which can sit in the near-spherical ring mode.
"""

import sys
import warnings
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
import forecast as F  # noqa: E402

TARGETS = ("hip41378f", "kepler51b")
N_SMALL_CANDIDATES = 1500  # small-mode samples searched for the best small-planet solution


def best_small_mode(post, nested, key, rng):
    rs = nested.samples
    small = rs[rs[:, list(nested.names).index("rp")] < R.SMALL_MODE_CUT[key]]
    if len(small) > N_SMALL_CANDIDATES:
        small = small[rng.choice(len(small), N_SMALL_CANDIDATES, replace=False)]
    return small[int(np.argmax([post.log_likelihood(th) for th in small]))]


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
        post = {}
        nested = {}
        for ringed in (False, True):
            nested[ringed] = bayes.NestedResult.load(R.result_path(key, ringed))
            post[ringed], (t, f, e, meta) = R.make_posterior(key, ringed)
        theta_r = best_small_mode(post[True], nested[True], key, rng)
        best_s, best_r = post[False].build(nested[False].best), post[True].build(theta_r)
        show_s, show_r = post[False].display(nested[False].best), post[True].display(theta_r)
        ln_k = nested[True].log_z - nested[False].log_z

        # (a) data and best fits
        ax = axes[0, col]
        tt = np.linspace(t.min(), t.max(), 3000)
        ax.plot(t * 24, f, "o", ms=1.6, color=plotting.TEXT_2, alpha=0.35, mec="none", label="Data")
        tb, fb, eb = binned(t, f, e, (60 if key == "hip41378f" else 30) / 1440)
        ax.errorbar(tb * 24, fb, eb, fmt="o", ms=3, color=plotting.TEXT, elinewidth=0.8, capsize=0, label="Binned")
        ax.plot(tt * 24, show_s.light_curve(tt), color=plotting.PLAIN, lw=2, label="Puffy sphere")
        ax.plot(tt * 24, show_r.light_curve(tt), color=plotting.RINGED, lw=2, ls="--", label="Planet + rings")
        ax.set_title(f"{meta['label']} ({meta['n_transits']} transits), ln K = {ln_k:+.1f}", loc="left")
        ax.set_ylabel("Relative flux" if col == 0 else "")
        ax.set_xlabel("Hours from mid-transit")
        if col == 0:
            ax.legend(frameon=False, loc="lower left")

        # (c, d) ringed minus sphere at 1-minute cadence: against the best-fit sphere, and against a sphere
        # refitted to the noise-free 1-minute ringed curve (as in forecast.py)
        ax = axes[1, col]
        F._init(key)
        t1 = F._ctx["t1"]
        tr = dict(zip(post[True].names, theta_r))
        ring = F._curve(post[True], tr)
        fixed = ring - F._curve(post[False], dict(zip(post[False].names, nested[False].best)))
        starts = [np.array([tr["t0"], tr["b"], tr["a"], tr["q1"], tr["q2"], np.sqrt(1 - ring.min())]),
                  np.array([dict(zip(post[False].names, nested[False].best))[n] for n in F.SPHERE])]
        phi, _ = F._fit(ring, starts)
        refit = ring - F._sphere(phi)
        ax.plot(t1 * 24, fixed * 1e6, color=plotting.RINGED, lw=1.2, alpha=0.45, label="vs. best-fit sphere")
        ax.plot(t1 * 24, refit * 1e6, color=plotting.RINGED, lw=2, label="vs. refitted sphere")
        ax.axhline(0, color=plotting.TEXT_2, lw=0.8)
        ax.set_ylabel("Rings − sphere (ppm)" if col == 0 else "")
        ax.set_xlabel("Hours from mid-transit (1-min cadence)")
        ax.legend(frameon=False, loc="upper left")
        print(f"{key}: peak |diff| {np.abs(fixed).max() * 1e6:.0f} ppm vs best-fit sphere, "
              f"{np.abs(refit).max() * 1e6:.0f} ppm after refit; rms ratio "
              f"{np.sqrt(np.sum(refit**2) / np.sum(fixed**2)):.2f}")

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
