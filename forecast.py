"""Precision needed to tell the small-planet ringed solution from a puffy sphere with one 1-minute-cadence transit.

For draws from the small-planet ring mode, simulate a noise-free 1-minute light curve of one transit and ask
how small the white noise per point must be for the sphere to be rejected at Delta chi^2 = 25 ("5 sigma", the
same one-parameter convention as v1; with four extra ring parameters, 5 sigma strictly needs Delta chi^2 ~ 37,
so these thresholds are, if anything, optimistic). Three versions:

  fixed_pair   v1 method: the ringed draw minus a random sphere draw, no refitting.
               sigma = sqrt(sum diff^2) / 5.
  refit_free   The sphere (t0, b, a/R*, q1, q2, rp) is refitted to the ringed curve, within the prior bounds.
               sigma = sqrt(min sum diff^2) / 5.
  refit_tight  As refit_free, but with independent knowledge of the star: Gaussian priors on a/R* (2%) and on
               the quadratic limb-darkening coefficients u1, u2 (+/-0.05), centred on the ringed draw's values.
               sigma solves  min_phi [ sum diff^2 / sigma^2 + prior penalty ] = 25.

Also reports the significance (sqrt(Delta chi^2)) of one transit at reference noise levels per 1-min point.
The light curves are noise-free ("Asimov") data, so the numbers are expected, not simulated, significances.

Run after run_inference.py (or with SUPERPUFF_RUN=v1 on the published samples):  python forecast.py
Environment: FORECAST_DRAWS (default 40), FORECAST_PROCESSES (default 8).
"""

import json
import math
import os
import sys
import warnings
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares

from exoringpy import bayes

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_inference as R  # noqa: E402

N_DRAWS = int(os.environ.get("FORECAST_DRAWS", 40))
N_PROCESSES = int(os.environ.get("FORECAST_PROCESSES", 8))
THRESHOLD = 25.0                      # Delta chi^2 for "5 sigma"
REFERENCE_PPM = (100, 200, 300, 500)  # noise per 1-min point at which significances are reported
TIGHT_A_FRAC, TIGHT_U_SD = 0.02, 0.05
ONE_MIN = 1 / 1440
SPHERE = ("t0", "b", "a", "q1", "q2", "rp")

_ctx = {}  # per-process state, filled by _init


def _init(key):
    post_s, (t, f, e, meta) = R.make_posterior(key, False)
    post_r, _ = R.make_posterior(key, True)
    half = 0.75 * meta["duration_h"] / 24  # 1.5 x the half-duration: all points that can differ
    t1 = np.arange(-half, half, ONE_MIN)
    lo = np.array([post_s.priors[n].low for n in SPHERE])
    hi = np.array([post_s.priors[n].high for n in SPHERE])
    _ctx.update(key=key, post_s=post_s, post_r=post_r, t1=t1, lo=lo, hi=hi)


def _curve(post, theta_by_name):
    theta = [theta_by_name.get(n, 1e-4) for n in post.names]  # noise parameters do not affect the model
    model = replace(post.build(theta), exposure_time=ONE_MIN, supersample=3)
    return model.light_curve(_ctx["t1"])


def _sphere(phi):
    return _curve(_ctx["post_s"], dict(zip(SPHERE, phi)))


def _u(phi):
    return np.array(bayes.kipping_to_quadratic(phi[3], phi[4]))


def _fit(ring, starts, sigma=None, truth=None):
    """Least-squares sphere fit to the ringed curve. With sigma and truth: include the tight priors.
    Returns (phi, objective), where objective = sum diff^2 (free) or chi^2 incl. priors (tight)."""
    lo, hi = _ctx["lo"], _ctx["hi"]

    def resid(phi):
        d = ring - _sphere(phi)
        if sigma is None:
            return d * 1e6  # ppm, for conditioning
        prior = [(phi[2] - truth["a"]) / (TIGHT_A_FRAC * truth["a"]), *((_u(phi) - truth["u"]) / TIGHT_U_SD)]
        return np.concatenate([d / sigma, prior])

    scale = np.array([1e-3, 0.05, 0.01 * starts[0][2], 0.03, 0.03, 0.002])
    best = None
    for x0 in starts:
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        res = least_squares(resid, x0, bounds=(lo, hi), x_scale=scale, max_nfev=400)
        if best is None or res.cost < best.cost:
            best = res
    obj = 2 * best.cost / (1e12 if sigma is None else 1)
    return best.x, obj


def _one(args):
    theta_r, theta_s_random = args
    post_r, post_s = _ctx["post_r"], _ctx["post_s"]
    tr = dict(zip(post_r.names, theta_r))
    ring = _curve(post_r, tr)

    # fixed pair (v1)
    sphere_draw = _curve(post_s, dict(zip(post_s.names, theta_s_random)))
    ss_fixed = float(np.sum((ring - sphere_draw) ** 2))

    # free refit: start from the ring's own geometry with a depth-matched radius, and from the sphere draw
    rp_eq = math.sqrt(max(1 - ring.min(), 1e-6))
    starts = [np.array([tr["t0"], tr["b"], tr["a"], tr["q1"], tr["q2"], rp_eq]),
              np.array([dict(zip(post_s.names, theta_s_random))[n] for n in SPHERE])]
    phi_free, ss_free = _fit(ring, starts)

    # tight refit: solve for the sigma at which Delta chi^2 = THRESHOLD
    truth = {"a": tr["a"], "u": _u([0, 0, 0, tr["q1"], tr["q2"]])}
    warm = [phi_free, starts[0]]

    def dchi2(sigma):
        return _fit(ring, warm, sigma, truth)[1]

    lo_s, hi_s = 1e-6, 1e-2
    g = lambda log_s: dchi2(math.exp(log_s)) - THRESHOLD
    if g(math.log(hi_s)) > 0:
        sigma_tight = hi_s
    elif g(math.log(lo_s)) < 0:
        sigma_tight = lo_s
    else:
        sigma_tight = math.exp(brentq(g, math.log(lo_s), math.log(hi_s), xtol=0.02))

    sig = {}
    for ppm in REFERENCE_PPM:
        s = ppm * 1e-6
        sig[ppm] = {"fixed_pair": math.sqrt(ss_fixed) / s, "refit_free": math.sqrt(ss_free) / s,
                    "refit_tight": math.sqrt(max(dchi2(s), 0.0))}
    return {"fixed_pair": math.sqrt(ss_fixed) / 5 * 1e6, "refit_free": math.sqrt(ss_free) / 5 * 1e6,
            "refit_tight": sigma_tight * 1e6, "peak_ppm": float(np.abs(ring - sphere_draw).max() * 1e6),
            "peak_after_refit_ppm": float(np.abs(ring - _sphere(phi_free)).max() * 1e6),
            "significance": sig, "rp_refit": float(phi_free[5]), "rp_ring": tr["rp"]}


def pct(x):
    return np.percentile(np.asarray(x, dtype=float), [16, 50, 84]).round(1).tolist()


def forecast(key):
    post_r, _ = R.make_posterior(key, True)
    nest_r = bayes.NestedResult.load(R.result_path(key, True))
    nest_s = bayes.NestedResult.load(R.result_path(key, False))
    rs = nest_r.samples
    small = rs[rs[:, list(nest_r.names).index("rp")] < R.SMALL_MODE_CUT[key]]
    rng = np.random.default_rng(2)
    jobs = [(small[rng.integers(len(small))], nest_s.samples[rng.integers(len(nest_s.samples))])
            for _ in range(N_DRAWS)]
    with Pool(N_PROCESSES, initializer=_init, initargs=(key,)) as pool:
        rows = pool.map(_one, jobs)

    out = {"run": R.RUN_NAME, "n_draws": N_DRAWS, "small_mode_fraction": len(small) / len(rs),
           "small_mode_cut_rp": R.SMALL_MODE_CUT[key], "threshold_delta_chi2": THRESHOLD,
           "tight_priors": {"a_frac": TIGHT_A_FRAC, "u_sd": TIGHT_U_SD},
           "noise_for_5sigma_1min_ppm_16_50_84": {m: pct([r[m] for r in rows])
                                                  for m in ("fixed_pair", "refit_free", "refit_tight")},
           "peak_difference_ppm_16_50_84": {"fixed_pair": pct([r["peak_ppm"] for r in rows]),
                                            "after_refit": pct([r["peak_after_refit_ppm"] for r in rows])},
           "significance_one_transit_16_50_84": {
               f"{ppm}ppm": {m: pct([r["significance"][ppm][m] for r in rows])
                             for m in ("fixed_pair", "refit_free", "refit_tight")} for ppm in REFERENCE_PPM},
           "draws": rows}
    print(key, json.dumps({k: v for k, v in out.items() if k != "draws"}, indent=1), flush=True)
    return out


if __name__ == "__main__":
    targets = sys.argv[1:] or list(R.SETTINGS)
    path = R.RESULTS / "forecast_refit.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for key in targets:
        results[key] = forecast(key)
        path.write_text(json.dumps(results, indent=2))
    print("wrote", path)
