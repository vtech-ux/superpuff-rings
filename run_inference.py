"""Bayesian comparison of 'puffy sphere' vs. 'smaller planet + opaque rings' for each super-puff.

For each target and each model:
1. Nested sampling (dynesty) -> Bayesian evidence ln Z and a global map of the posterior.
2. MCMC (emcee), started from nested-sampling draws -> converged posterior samples.

Priors (identical between models wherever they share a parameter)
-----------------------------------------------------------------
t0       Uniform(-0.02, 0.02) d   (offset from the stacked mid-time)
b        Uniform(0, 1)
a/R*     Normal(a_star, 5%)        from Kepler's third law with the stellar mass and radius
q1, q2   Uniform(0, 1)             quadratic limb darkening, Kipping (2013)
rp       Uniform(0.01, 0.2)        planet radius / stellar radius
rings only (opacity fixed at 1, i.e. opaque, as in Akinsanmi et al. 2020):
r_out    Uniform(1.05, 4)          outer ring edge, planet radii
r_in_frac Uniform(0, 0.95)         inner edge = 1 + r_in_frac (r_out - 1)
ring_inc Uniform(0, 89) deg        0 = face-on
ring_pa  Uniform(-90, 90) deg

Run:  python run_inference.py [target ...]
"""

import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import exoringpy as er
from exoringpy import bayes

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
LONG_CADENCE = 29.4244 / 60 / 24

SETTINGS = {
    # a_star: from Kepler's third law (HIP 41378: M=1.22, R=1.30; Kepler-51: catalogue values give
    # 57.5-61.5, so we centre on 59.5 with a 5% width that spans both).
    "hip41378f": {"a_star": 230.0, "supersample": 5, "bin_minutes": None},
    "kepler51b": {"a_star": 59.5, "supersample": 7, "bin_minutes": 5.0},
}
N_PROCESSES = 15


def load(key):
    d = np.load(HERE / "data" / f"{key}.npz")
    meta = json.loads((HERE / "data" / f"{key}.json").read_text())
    t, f, e = d["time"], d["flux"], d["err"]
    width = SETTINGS[key]["bin_minutes"]
    if width:
        edges = np.arange(t.min(), t.max() + width / 1440, width / 1440)
        idx = np.digitize(t, edges)
        w = 1 / e**2
        tb, fb, eb = [], [], []
        for k in np.unique(idx):
            m = idx == k
            tb.append(np.sum(w[m] * t[m]) / w[m].sum())
            fb.append(np.sum(w[m] * f[m]) / w[m].sum())
            eb.append(1 / np.sqrt(w[m].sum()))
        t, f, e = map(np.array, (tb, fb, eb))
    return t, f, e, meta


def priors_for(key, ringed):
    a = SETTINGS[key]["a_star"]
    p = {
        "t0": bayes.Uniform(-0.02, 0.02),
        "b": bayes.Uniform(0.0, 1.0),
        "a": bayes.Normal(a, 0.05 * a, 0.5 * a, 2 * a),
        "q1": bayes.Uniform(0.0, 1.0),
        "q2": bayes.Uniform(0.0, 1.0),
        "rp": bayes.Uniform(0.01, 0.2),
    }
    if ringed:
        p.update({
            "r_out": bayes.Uniform(1.05, 4.0),
            "r_in_frac": bayes.Uniform(0.0, 0.95),
            "ring_inc": bayes.Uniform(0.0, 89.0),
            "ring_pa": bayes.Uniform(-90.0, 90.0),
        })
    return p


def base_model(key, meta, ringed):
    return er.TransitModel(
        star=er.Star(coefficients=tuple(meta["ld"])),
        planet=er.Planet(meta["rp"] * (0.6 if ringed else 1.0)),
        orbit=er.Orbit(period=meta["period"], semi_major_axis=SETTINGS[key]["a_star"], impact_parameter=meta["b"]),
        rings=er.RingSystem(1.2, 2.5, 70, 0, opacity=1.0) if ringed else None,
        supersample=SETTINGS[key]["supersample"], exposure_time=LONG_CADENCE, n_vertices=128,
    )


def run(key, ringed, pool):
    name = f"{key}_{'rings' if ringed else 'sphere'}"
    t, f, e, meta = load(key)
    post = bayes.Posterior(base_model(key, meta, ringed), t, f, e, priors_for(key, ringed))
    print(f"[{name}] {t.size} data points, {post.ndim} parameters", flush=True)

    start = time.time()
    nested = post.nested(n_live=500 if ringed else 300, pool=pool, queue_size=N_PROCESSES, dlogz=0.05)
    nested.save(RESULTS / f"{name}_nested.npz")
    print(f"[{name}] nested sampling: ln Z = {nested.log_z:.2f} +/- {nested.log_z_err:.2f}, "
          f"max ln L = {nested.max_log_like:.2f}, {nested.n_calls} calls, {time.time() - start:.0f} s", flush=True)

    start = time.time()
    rng = np.random.default_rng(1)
    n_walkers = 40
    init = nested.samples[rng.choice(len(nested.samples), n_walkers, replace=False)]
    mcmc = post.sample(n_walkers=n_walkers, n_steps=4000 if ringed else 3000, start=init, pool=pool)
    mcmc.save(RESULTS / f"{name}_mcmc.npz")
    tau = mcmc.autocorr_time()
    print(f"[{name}] MCMC: acceptance {mcmc.acceptance:.2f}, autocorrelation times {np.round(tau, 0)}, "
          f"{time.time() - start:.0f} s", flush=True)
    print(mcmc.summary(), flush=True)


if __name__ == "__main__":
    # Arguments: targets ("kepler51b") or single runs ("kepler51b:rings", "hip41378f:sphere").
    jobs = []
    for arg in sys.argv[1:] or list(SETTINGS):
        key, _, which = arg.partition(":")
        jobs += [(key, r) for r in (False, True) if not which or which == ("rings" if r else "sphere")]
    with Pool(N_PROCESSES) as pool:
        for key, ringed in jobs:
            run(key, ringed, pool)
