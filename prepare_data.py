"""Download, clean and stack the transits of two super-puff planets.

Targets
-------
* HIP 41378 f: two K2 transits (Campaign 5, 2015 and Campaign 18, 2018), 29.4-min cadence.
* Kepler-51 b: every Kepler long-cadence transit (2009-2013), 29.4-min cadence.

Pipeline (identical for both)
-----------------------------
1. Cut a window around each predicted transit.
2. Mask transits of sibling planets in the system.
3. Detrend each window with a quadratic fitted to out-of-transit points only.
4. Fit each transit's own mid-time with a spherical model (removes transit-timing variations).
5. Stack the transits on a common time axis (time since each transit's mid-point).
6. Clip 5-sigma outliers; noise per point = robust scatter of that window's out-of-transit data.

Output: data/<target>.npz  and  figures/<target>_data.png
Run:    python prepare_data.py
"""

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
        "search": [dict(target="HIP 41378", mission="K2", campaign=c) for c in (5, 18)],
    },
    "kepler51b": {
        "label": "Kepler-51 b",
        "period": 45.154, "t0_bjd": 2455714.5977, "duration_h": 5.797,
        "rp": 0.07414, "a": 61.5, "b": 0.251, "ld": (0.40, 0.25),
        "half_window": 0.6,
        "siblings": [("c", 85.312, 2455726.0, 2.70), ("d", 130.194, 2455696.0, 8.45)],
        "search": [dict(target="Kepler-51", mission="Kepler", cadence="long")],
    },
}


def download(spec):
    pieces = []
    for query in spec["search"]:
        res = lk.search_lightcurve(query.pop("target"), **query)
        preferred = [a for a in ("Kepler", "EVEREST", "K2SFF") if a in set(res.author)]
        res = res[res.author == preferred[0]] if preferred else res
        if "campaign" in query:
            res = res[:1]
        for lc in res.download_all():
            lc = lc.remove_nans().normalize()
            time = np.ma.filled(np.ma.asarray(lc.time.value, dtype=float), np.nan) + BKJD
            flux = np.ma.filled(np.ma.asarray(lc.flux.value, dtype=float), np.nan)  # lightkurve may mask
            pieces.append((time, flux))
            print(f"  {lc.meta.get('MISSION', '')} {lc.meta.get('AUTHOR', '')}: {len(lc)} points")
    t = np.concatenate([p[0] for p in pieces])
    f = np.concatenate([p[1] for p in pieces])
    order = np.argsort(t)
    return t[order], f[order]


def sibling_mask(t, siblings, margin=0.3):
    bad = np.zeros(t.size, dtype=bool)
    for _, period, t0, dur_h in siblings:
        phase = (t - t0 + 0.5 * period) % period - 0.5 * period
        bad |= np.abs(phase) < dur_h / 48 + margin  # siblings also have TTVs: generous margin
    return bad


def prepare(key):
    spec = TARGETS[key]
    print(f"{spec['label']}: downloading")
    t_all, f_all = download(spec)
    model = er.TransitModel(
        star=er.Star(coefficients=spec["ld"]),
        planet=er.Planet(spec["rp"]),
        orbit=er.Orbit(period=spec["period"], semi_major_axis=spec["a"], impact_parameter=spec["b"]),
        supersample=7, exposure_time=LONG_CADENCE, n_vertices=128,
    )
    half_dur = spec["duration_h"] / 48
    hw = spec["half_window"]
    n_first = int(np.floor((t_all.min() - spec["t0_bjd"]) / spec["period"]))
    n_last = int(np.ceil((t_all.max() - spec["t0_bjd"]) / spec["period"]))
    siblings = sibling_mask(t_all, spec["siblings"])

    rows, windows = [], []
    for epoch in range(n_first, n_last + 1):
        tc = spec["t0_bjd"] + epoch * spec["period"]
        sel = (np.abs(t_all - tc) < hw) & ~siblings & np.isfinite(f_all)
        dt, f = t_all[sel] - tc, f_all[sel]
        oot = np.abs(dt) > half_dur + 0.08
        intr = np.abs(dt) < half_dur - 0.02
        if oot.sum() < 10 or intr.sum() < 3 or dt.min() > -half_dur or dt.max() < half_dur:
            continue  # need both edges and a baseline on each side
        coeffs = np.polyfit(dt[oot], f[oot], 2)
        f = f / np.polyval(coeffs, dt)
        sigma = 1.4826 * np.median(np.abs(f[oot] - np.median(f[oot])))

        # Individual mid-time (removes TTVs); planet shape held at literature values.
        fitres = er.fit(model, dt, f, sigma, free={"t0": (-0.15, 0.15)})
        t_mid = float(fitres.values[0])
        resid = f - fitres.model.light_curve(dt)
        keep = np.abs(resid) < 5 * sigma
        rows.append((dt[keep] - t_mid, f[keep], np.full(keep.sum(), sigma), np.full(keep.sum(), epoch)))
        windows.append({"epoch": epoch, "t_mid_bjd": tc + t_mid, "ttv_min": t_mid * 1440,
                        "sigma_ppm": sigma * 1e6, "n": int(keep.sum()), "clipped": int((~keep).sum())})
        print(f"  epoch {epoch:4d}: {keep.sum():4d} pts, noise {sigma * 1e6:5.0f} ppm, "
              f"timing offset {t_mid * 1440:+6.1f} min")

    t = np.concatenate([r[0] for r in rows])
    f = np.concatenate([r[1] for r in rows])
    e = np.concatenate([r[2] for r in rows])
    ep = np.concatenate([r[3] for r in rows])
    order = np.argsort(t)
    np.savez_compressed(HERE / "data" / f"{key}.npz", time=t[order], flux=f[order], err=e[order], epoch=ep[order])
    meta = {"label": spec["label"], "n_transits": len(windows), "n_points": int(t.size), "windows": windows,
            **{k: spec[k] for k in ("period", "t0_bjd", "duration_h", "rp", "a", "b", "ld")}}
    (HERE / "data" / f"{key}.json").write_text(json.dumps(meta, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(t * 24, f, yerr=e, fmt="o", ms=2, color=plotting.TEXT_2, alpha=0.35, elinewidth=0.4)
    ax.set_xlabel("Hours from each transit's mid-point")
    ax.set_ylabel("Relative flux")
    ax.set_title(f"{spec['label']}: {len(windows)} stacked transits, {t.size} points", loc="left", fontsize=10)
    plotting._style_axes(ax)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / f"{key}_data.png", dpi=150)
    plt.close(fig)
    print(f"  -> {len(windows)} transits, {t.size} points")


if __name__ == "__main__":
    for key in TARGETS:
        prepare(key)
