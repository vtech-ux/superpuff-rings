"""Download, clean and stack the transits of two super-puff planets.

Targets
-------
* HIP 41378 f: two K2 transits (Campaign 5, 2015 and Campaign 18, 2018). C18 was also observed at
  1-minute (short) cadence.
* Kepler-51 b: every Kepler transit (2009-2013). Quarters 12-16 also have 1-minute cadence.

Cadence
-------
--cadence best (default): for each transit, use short-cadence data if they cover the whole window
                          (both edges plus a baseline), otherwise long cadence. Never both for one transit.
                          Writes data/<target>_sc.npz, used by the sc_* runs of run_inference.py.
--cadence long:           long cadence only, as in the published (v1) analysis. Writes data/<target>.npz.

Pipeline (identical for both targets and cadences)
--------------------------------------------------
1. Cut a window around each predicted transit.
2. Mask transits of sibling planets in the system.
3. Detrend each window with a quadratic fitted to out-of-transit points only.
4. Fit each transit's own mid-time with a spherical model (removes transit-timing variations).
5. Stack the transits on a common time axis (time since each transit's mid-point).
6. Clip 5-sigma outliers; noise per point = robust scatter of that window's out-of-transit data.

Each point also records its exposure time and its data set (e.g. "K2-C18-SC", "Kepler-LC"), so that
run_inference.py can integrate the model over the right exposure and fit one noise term per data set.

Caveat for K2 short cadence: the mission-pipeline (PDCSAP) light curve keeps some of the 6-hour roll
systematics, which a quadratic per window does not remove. The sc_gp run is meant to absorb them; check the
residuals before trusting a sc_jitter result for HIP 41378 f.

Output: data/<target>[_sc].npz, data/<target>[_sc].json and figures/<target>[_sc]_data.png
Run:    python prepare_data.py [--cadence best|long] [target ...]
"""

import argparse
import json
import warnings
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np

import exoringpy as er
from exoringpy import plotting

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
(HERE / "data").mkdir(exist_ok=True)
(HERE / "figures").mkdir(exist_ok=True)
BKJD = 2454833.0
LONG_CADENCE = 29.4244 / 60 / 24
SHORT_CADENCE = 58.84876 / 86400

# Ephemerides and shapes from the NASA Exoplanet Archive (composite parameters).
TARGETS = {
    "hip41378f": {
        "label": "HIP 41378 f",
        "period": 542.0797, "t0_bjd": 2457186.914, "duration_h": 18.9,
        "rp": 0.0666, "a": 230.12, "b": 0.207, "ld": (0.33, 0.27),
        "half_window": 1.5,
        "siblings": [  # name, period, t0 (BJD), duration (h)
            ("b", 15.57209, 2457152.282, 5.26), ("c", 31.70591, 2457163.166, 3.22),
            ("d", 278.3618, 2457166.261, 12.71), ("e", 393.0, 2457142.018, 13.2),
        ],
        # (label, search arguments, preferred authors in order)
        "long": [(f"K2-C{c}-LC", dict(target="HIP 41378", mission="K2", campaign=c, cadence="long"),
                  ("EVEREST", "K2SFF", "K2")) for c in (5, 18)],
        "short": [(f"K2-C{c}-SC", dict(target="HIP 41378", mission="K2", campaign=c, cadence="short"),
                   ("K2",)) for c in (5, 18)],
    },
    "kepler51b": {
        "label": "Kepler-51 b",
        "period": 45.154, "t0_bjd": 2455714.5977, "duration_h": 5.797,
        "rp": 0.07414, "a": 61.5, "b": 0.251, "ld": (0.40, 0.25),
        "half_window": 0.6,
        "siblings": [("c", 85.312, 2455726.0, 2.70), ("d", 130.194, 2455696.0, 8.45)],
        "long": [("Kepler-LC", dict(target="Kepler-51", mission="Kepler", cadence="long"), ("Kepler",))],
        "short": [("Kepler-SC", dict(target="Kepler-51", mission="Kepler", cadence="short"), ("Kepler",))],
    },
}


def download(label, query, authors, one_campaign):
    """All light curves for one search, from the first preferred author that has any."""
    query = dict(query)  # do not mutate TARGETS
    res = lk.search_lightcurve(query.pop("target"), **query)
    if len(res) == 0:
        print(f"  {label}: none found")
        return None
    preferred = [a for a in authors if a in set(res.author)]
    res = res[res.author == preferred[0]] if preferred else res
    if one_campaign:
        res = res[:1]
    pieces = []
    for lc in res.download_all():
        lc = lc.remove_nans().normalize()
        time = np.ma.filled(np.ma.asarray(lc.time.value, dtype=float), np.nan) + BKJD
        flux = np.ma.filled(np.ma.asarray(lc.flux.value, dtype=float), np.nan)  # lightkurve may mask
        pieces.append((time, flux))
    t = np.concatenate([p[0] for p in pieces])
    f = np.concatenate([p[1] for p in pieces])
    order = np.argsort(t)
    print(f"  {label} ({preferred[0] if preferred else 'any author'}): {t.size} points")
    return t[order], f[order]


def sibling_mask(t, siblings, margin=0.3):
    bad = np.zeros(t.size, dtype=bool)
    for _, period, t0, dur_h in siblings:
        phase = (t - t0 + 0.5 * period) % period - 0.5 * period
        bad |= np.abs(phase) < dur_h / 48 + margin  # siblings also have TTVs: generous margin
    return bad


def usable_window(t_all, f_all, tc, spec, siblings):
    """The points of one transit window, or None if it lacks both edges or a baseline."""
    half_dur, hw = spec["duration_h"] / 48, spec["half_window"]
    sel = (np.abs(t_all - tc) < hw) & ~siblings & np.isfinite(f_all)
    dt, f = t_all[sel] - tc, f_all[sel]
    oot = np.abs(dt) > half_dur + 0.08
    intr = np.abs(dt) < half_dur - 0.02
    if oot.sum() < 10 or intr.sum() < 3 or dt.size == 0 or dt.min() > -half_dur or dt.max() < half_dur:
        return None
    return dt, f, oot


def prepare(key, cadence):
    spec = TARGETS[key]
    print(f"{spec['label']}: downloading ({cadence} cadence)")
    sources = []  # (label, exposure, t, f)
    kinds = ("short", "long") if cadence == "best" else ("long",)  # short first = preferred
    for kind in kinds:
        for label, query, authors in spec[kind]:
            got = download(label, query, authors, one_campaign="campaign" in query)
            if got is not None:
                sources.append((label, SHORT_CADENCE if kind == "short" else LONG_CADENCE, *got))
    if not sources:
        raise SystemExit(f"No data found for {spec['label']}")

    model = er.TransitModel(
        star=er.Star(coefficients=spec["ld"]),
        planet=er.Planet(spec["rp"]),
        orbit=er.Orbit(period=spec["period"], semi_major_axis=spec["a"], impact_parameter=spec["b"]),
        n_vertices=128,
    )
    t_min = min(s[2].min() for s in sources)
    t_max = max(s[2].max() for s in sources)
    n_first = int(np.floor((t_min - spec["t0_bjd"]) / spec["period"]))
    n_last = int(np.ceil((t_max - spec["t0_bjd"]) / spec["period"]))
    masks = [sibling_mask(s[2], spec["siblings"]) for s in sources]
    group_names = []

    rows, windows = [], []
    for epoch in range(n_first, n_last + 1):
        tc = spec["t0_bjd"] + epoch * spec["period"]
        for (label, exptime, t_all, f_all), sib in zip(sources, masks):
            win = usable_window(t_all, f_all, tc, spec, sib)
            if win is not None:
                break  # the first usable source wins (short cadence when available)
        else:
            continue
        dt, f, oot = win
        coeffs = np.polyfit(dt[oot], f[oot], 2)
        f = f / np.polyval(coeffs, dt)
        sigma = 1.4826 * np.median(np.abs(f[oot] - np.median(f[oot])))

        # Individual mid-time (removes TTVs); planet shape held at literature values.
        m = replace(model, exposure_time=exptime, supersample=7 if exptime > 10 / 1440 else 1)
        fitres = er.fit(m, dt, f, sigma, free={"t0": (-0.15, 0.15)})
        t_mid = float(fitres.values[0])
        resid = f - fitres.model.light_curve(dt)
        keep = np.abs(resid) < 5 * sigma
        if label not in group_names:
            group_names.append(label)
        n = int(keep.sum())
        rows.append((dt[keep] - t_mid, f[keep], np.full(n, sigma), np.full(n, epoch), np.full(n, exptime),
                     np.full(n, group_names.index(label))))
        windows.append({"epoch": epoch, "data_set": label, "exposure_min": exptime * 1440,
                        "t_mid_bjd": tc + t_mid, "ttv_min": t_mid * 1440,
                        "sigma_ppm": sigma * 1e6, "n": n, "clipped": int((~keep).sum())})
        print(f"  epoch {epoch:4d} [{label}]: {n:5d} pts, noise {sigma * 1e6:5.0f} ppm, "
              f"timing offset {t_mid * 1440:+6.1f} min")

    cols = [np.concatenate([r[k] for r in rows]) for k in range(6)]
    order = np.argsort(cols[0])
    t, f, e, ep, ex, grp = (c[order] for c in cols)
    suffix = "_sc" if cadence == "best" else ""
    arrays = {"time": t, "flux": f, "err": e, "epoch": ep}
    if cadence == "best":
        arrays.update(exptime=ex, group=grp)
    np.savez_compressed(HERE / "data" / f"{key}{suffix}.npz", **arrays)
    ttv = [w["ttv_min"] for w in windows]
    meta = {"label": spec["label"], "cadence": cadence, "n_transits": len(windows), "n_points": int(t.size),
            "groups": group_names, "max_abs_ttv_min": float(np.max(np.abs(ttv))), "windows": windows,
            **{k: spec[k] for k in ("period", "t0_bjd", "duration_h", "rp", "a", "b", "ld")}}
    (HERE / "data" / f"{key}{suffix}.json").write_text(json.dumps(meta, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4))
    for g, name in enumerate(group_names):
        s = grp == g
        ax.errorbar(t[s] * 24, f[s], yerr=e[s], fmt="o", ms=1.5 if ex[s][0] < 0.01 else 2.5, alpha=0.35,
                    elinewidth=0.4, label=name)
    ax.set_xlabel("Hours from each transit's mid-point")
    ax.set_ylabel("Relative flux")
    ax.set_title(f"{spec['label']}: {len(windows)} stacked transits, {t.size} points", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    plotting._style_axes(ax)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / f"{key}{suffix}_data.png", dpi=150)
    plt.close(fig)
    by_set = {name: sum(w["data_set"] == name for w in windows) for name in group_names}
    print(f"  -> {len(windows)} transits ({by_set}), {t.size} points, max |TTV| {meta['max_abs_ttv_min']:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cadence", choices=("best", "long"), default="best")
    ap.add_argument("targets", nargs="*", default=list(TARGETS))
    args = ap.parse_args()
    for key in args.targets:
        prepare(key, args.cadence)
