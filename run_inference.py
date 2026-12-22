"""Bayesian comparison of 'puffy sphere' vs. 'smaller planet + opaque rings' for each super-puff.

For each target and each model:
1. Nested sampling (dynesty) -> Bayesian evidence ln Z and a global map of the posterior.
2. MCMC (emcee), started from nested-sampling draws -> cross-check of the posterior.

Runs
----
Choose one with the environment variable SUPERPUFF_RUN (default "sc_jitter"):

  v1         The published analysis: long-cadence data only (data/<key>.npz), white noise with
             fixed per-transit errors, Kepler-51 b stacked and binned to 5 min. Results in results/.
  lc_jitter  The v1 data and binning, plus one free white-noise jitter (the v1 fits leave chi^2/N ~ 1.4).
             Results in results/lc_jitter/.
  sc_jitter  Short cadence wherever it exists (data/<key>_sc.npz from `prepare_data.py`), plus a free
             white-noise jitter for each data set. Results in results/sc_jitter/.
  sc_gp      As sc_jitter, plus correlated noise: an exponential-kernel (Ornstein-Uhlenbeck) Gaussian
             process for each transit, evaluated exactly in O(N) with a Kalman filter. One amplitude per
             data set, one shared timescale. Results in results/sc_gp/.

analyze.py, forecast.py and make_rnaas_figure.py read the same variable, so set it once per shell.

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
noise (sc_jitter, sc_gp; one per data set, e.g. K2-C18-SC):
jit_<set>    LogUniform(1e-6, 2e-3)   added in quadrature to each point's error
gp_amp_<set> LogUniform(1e-6, 2e-3)   GP amplitude (sc_gp only)
gp_tau       LogUniform(10 min, 1 d)  GP timescale (sc_gp only)

Run:  python run_inference.py [target ...]     e.g.  SUPERPUFF_RUN=sc_gp python run_inference.py kepler51b:rings
"""

import json
import math
import os
import sys
import time
import warnings
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import exoringpy as er
from exoringpy import bayes
from exoringpy.fitting import set_params

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
LONG_CADENCE = 29.4244 / 60 / 24

RUNS = {
    "v1": {"data_suffix": "", "noise": "white", "stack_bin": True, "results": "results", "figures": "figures"},
    "lc_jitter": {"data_suffix": "", "noise": "jitter", "stack_bin": True, "results": "results/lc_jitter",
                  "figures": "figures/lc_jitter"},
    "sc_jitter": {"data_suffix": "_sc", "noise": "jitter", "results": "results/sc_jitter", "figures": "figures/sc_jitter"},
    "sc_gp": {"data_suffix": "_sc", "noise": "gp", "results": "results/sc_gp", "figures": "figures/sc_gp"},
}
RUN_NAME = os.environ.get("SUPERPUFF_RUN", "sc_jitter")
if RUN_NAME not in RUNS:
    raise SystemExit(f"SUPERPUFF_RUN must be one of {sorted(RUNS)}, not {RUN_NAME!r}")
RUN = RUNS[RUN_NAME]
RESULTS = HERE / RUN["results"]
FIGURES = HERE / RUN["figures"]

SETTINGS = {
    # a_star: from Kepler's third law (HIP 41378: M=1.22, R=1.30; Kepler-51: catalogue values give
    # 57.5-61.5, so we centre on 59.5 with a 5% width that spans both).
    # supersample: sub-exposures for long-cadence points (short-cadence points use 1).
    # stack_bin_minutes: v1 and lc_jitter only. Bins the stacked transits (fine for white noise and jitter;
    #   the bin's jitter factor keeps the jitter exact).
    # sc_bin_minutes: bins short-cadence data within each transit (keeps time order, so GP-safe).
    "hip41378f": {"a_star": 230.0, "supersample": 5, "stack_bin_minutes": None, "sc_bin_minutes": 2.0},
    "kepler51b": {"a_star": 59.5, "supersample": 7, "stack_bin_minutes": 5.0, "sc_bin_minutes": 2.0},
}
# rp/R* below this value = the small-planet ring mode (the one that restores ordinary densities).
SMALL_MODE_CUT = {"hip41378f": 0.055, "kepler51b": 0.06}
N_PROCESSES = int(os.environ.get("SUPERPUFF_PROCESSES", 15))
SKIP_MCMC = os.environ.get("SUPERPUFF_SKIP_MCMC") == "1"  # the MCMC is only a cross-check

JITTER_PRIOR = (1e-6, 2e-3)
GP_AMP_PRIOR = (1e-6, 2e-3)
GP_TAU_PRIOR = (10 / 1440, 1.0)


# ------------------------------------------------------------------------------------------ data


def _bin(t, f, e, edges):
    """Inverse-variance bins. Also returns each bin's jitter factor sum(w^2)/sum(w)^2, so that a jitter s
    added to every raw point adds s^2 * factor to the bin's variance."""
    idx = np.digitize(t, edges)
    out = []
    for k in np.unique(idx):
        m = idx == k
        w = 1 / e[m] ** 2
        out.append((np.sum(w * t[m]) / w.sum(), np.sum(w * f[m]) / w.sum(), 1 / np.sqrt(w.sum()),
                    np.sum(w**2) / w.sum() ** 2))
    return [np.array(c) for c in zip(*out)]


def load_full(key):
    """Data for the current run as a dict of equal-length arrays, plus the metadata."""
    d = np.load(HERE / "data" / f"{key}{RUN['data_suffix']}.npz")
    meta = json.loads((HERE / "data" / f"{key}{RUN['data_suffix']}.json").read_text())
    t, f, e, epoch = d["time"], d["flux"], d["err"], d["epoch"]
    n = t.size
    exptime = d["exptime"] if "exptime" in d else np.full(n, LONG_CADENCE)
    group = d["group"] if "group" in d else np.zeros(n, dtype=int)
    meta.setdefault("groups", ["all"])
    s = SETTINGS[key]

    if RUN.get("stack_bin") and s["stack_bin_minutes"]:  # v1 binning (white noise or jitter only)
        width = s["stack_bin_minutes"] / 1440
        t, f, e, factor = _bin(t, f, e, np.arange(t.min(), t.max() + width, width))
        return {"t": t, "f": f, "e": e, "factor": factor, "exptime": np.full(t.size, LONG_CADENCE),
                "group": np.zeros(t.size, dtype=int), "epoch": np.full(t.size, -999)}, meta

    cols = {k: [] for k in ("t", "f", "e", "factor", "exptime", "group", "epoch")}
    width = (s["sc_bin_minutes"] or 0) / 1440
    for g in np.unique(group):
        for ep in np.unique(epoch[group == g]):
            m = (group == g) & (epoch == ep)
            o = np.argsort(t[m])
            tt, ff, ee, xx = t[m][o], f[m][o], e[m][o], exptime[m][o]
            if width and xx[0] < 5 / 1440:  # short cadence: bin within this transit
                tt, ff, ee, fac = _bin(tt, ff, ee, np.arange(tt.min(), tt.max() + width, width))
                xx = np.full(tt.size, width)
            else:
                fac = np.ones(tt.size)
            for k, v in zip(cols, (tt, ff, ee, fac, xx, np.full(tt.size, g), np.full(tt.size, ep))):
                cols[k].append(v)
    return {k: np.concatenate(v) for k, v in cols.items()}, meta


def load(key):
    """(time, flux, err, meta): the interface the analysis scripts use for plotting."""
    d, meta = load_full(key)
    return d["t"], d["f"], d["e"], meta


# --------------------------------------------------------------------------------------- posterior


class NoisyPosterior(bayes.Posterior):
    """bayes.Posterior with mixed cadences and optional jitter / correlated-noise parameters.

    With noise="white" and a single cadence it gives exactly the same likelihood as bayes.Posterior.
    Noise parameters are named jit_<set>, gp_amp_<set> and gp_tau; build() ignores them.
    """

    def __init__(self, model, data, priors, noise, group_names, long_supersample):
        super().__init__(model, data["t"], data["f"], data["e"], priors)
        self.noise = noise
        self.factor = np.asarray(data["factor"], dtype=float)
        self.model_names = tuple(n for n in self.names if not n.startswith(("jit_", "gp_")))
        self.cadences = []  # (indices, exposure model settings)
        for x in np.unique(data["exptime"]):
            idx = np.flatnonzero(data["exptime"] == x)
            ss = long_supersample if x > 10 / 1440 else 1
            self.cadences.append((idx, float(x), int(ss)))
        self.group_index = {name: np.flatnonzero(data["group"] == g) for g, name in enumerate(group_names)
                            if np.any(data["group"] == g)}
        # GP segments: each transit of each data set, in time order (load_full already sorted them).
        self.segments = []
        for g, name in enumerate(group_names):
            for ep in np.unique(data["epoch"][data["group"] == g]):
                idx = np.flatnonzero((data["group"] == g) & (data["epoch"] == ep))
                self.segments.append((name, idx, np.diff(self.time[idx])))

    def build(self, theta):
        values = {n: float(v) for n, v in zip(self.names, theta) if n in self.model_names}
        if "q1" in values or "q2" in values:
            q1, q2 = values.pop("q1"), values.pop("q2")
            values["star.coefficients.0"], values["star.coefficients.1"] = bayes.kipping_to_quadratic(q1, q2)
        if "r_in_frac" in values:
            frac = values.pop("r_in_frac")
            r_out = values.get("r_out", values.get("rings.outer_radius", self.model.rings.outer_radius))
            values["rings.inner_radius"] = 1.0 + frac * (r_out - 1.0)
        return set_params(self.model, values)

    def predict(self, theta, model=None):
        """Model flux at every data point, each integrated over its own exposure."""
        model = self.build(theta) if model is None else model
        out = np.empty(self.time.size)
        for idx, exptime, ss in self.cadences:
            out[idx] = replace(model, exposure_time=exptime, supersample=ss).light_curve(self.time[idx])
        return out

    def display(self, theta):
        """A model for plotting smooth curves, integrated over the most common exposure in the data."""
        idx, exptime, ss = max(self.cadences, key=lambda c: c[0].size)
        return replace(self.build(theta), exposure_time=exptime, supersample=ss)

    def variances(self, theta):
        var = self.flux_err**2
        if self.noise == "white":
            return var
        values = dict(zip(self.names, theta))
        var = var.copy()
        for name, idx in self.group_index.items():
            var[idx] += values[f"jit_{name}"] ** 2 * self.factor[idx]
        return var

    def log_likelihood(self, theta):
        try:
            model = self.build(theta)
            resid = self.flux - self.predict(theta, model)
        except ValueError:
            return -math.inf
        if self.noise == "white":
            r = resid / self.flux_err
            return float(self._norm - 0.5 * np.dot(r, r))
        var = self.variances(theta)
        if self.noise == "jitter":
            return float(-0.5 * np.sum(resid**2 / var + np.log(2 * np.pi * var)))
        values = dict(zip(self.names, theta))
        tau = values["gp_tau"]
        total = 0.0
        for name, idx, dt in self.segments:
            total += _ou_kalman_loglike(resid[idx], var[idx], dt, values[f"gp_amp_{name}"], tau)
        return float(total)


def _ou_kalman_loglike(y, white_var, dt, amp, tau):
    """Exact log-likelihood of y = OU(amp, tau) + white noise, with a scalar Kalman filter (O(N))."""
    phi = np.exp(-dt / tau)
    q = amp**2 * (1 - phi**2)
    y, r, phi, q = y.tolist(), white_var.tolist(), phi.tolist(), q.tolist()
    m, p = 0.0, amp**2
    s = p + r[0]
    ll = -0.5 * (y[0] ** 2 / s + math.log(2 * math.pi * s))
    k = p / s
    m, p = k * y[0], (1 - k) * p
    for i in range(1, len(y)):
        m *= phi[i - 1]
        p = phi[i - 1] ** 2 * p + q[i - 1]
        s = p + r[i]
        innov = y[i] - m
        ll -= 0.5 * (innov * innov / s + math.log(2 * math.pi * s))
        k = p / s
        m += k * innov
        p *= 1 - k
    return ll


def priors_for(key, ringed, group_names=()):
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
    if RUN["noise"] in ("jitter", "gp"):
        for name in group_names:
            p[f"jit_{name}"] = bayes.LogUniform(*JITTER_PRIOR)
    if RUN["noise"] == "gp":
        for name in group_names:
            p[f"gp_amp_{name}"] = bayes.LogUniform(*GP_AMP_PRIOR)
        p["gp_tau"] = bayes.LogUniform(*GP_TAU_PRIOR)
    return p


def base_model(key, meta, ringed):
    return er.TransitModel(
        star=er.Star(coefficients=tuple(meta["ld"])),
        planet=er.Planet(meta["rp"] * (0.6 if ringed else 1.0)),
        orbit=er.Orbit(period=meta["period"], semi_major_axis=SETTINGS[key]["a_star"], impact_parameter=meta["b"]),
        rings=er.RingSystem(1.2, 2.5, 70, 0, opacity=1.0) if ringed else None,
        supersample=SETTINGS[key]["supersample"], exposure_time=LONG_CADENCE, n_vertices=128,
    )


def make_posterior(key, ringed):
    """The posterior for this run, and the data it was built from: (posterior, (t, f, e, meta))."""
    data, meta = load_full(key)
    present = [name for g, name in enumerate(meta["groups"]) if np.any(data["group"] == g)]
    post = NoisyPosterior(base_model(key, meta, ringed), data, priors_for(key, ringed, present), RUN["noise"],
                          meta["groups"], SETTINGS[key]["supersample"])
    return post, (data["t"], data["f"], data["e"], meta)


def result_path(key, ringed, kind="nested"):
    return RESULTS / f"{key}_{'rings' if ringed else 'sphere'}_{kind}.npz"


# --------------------------------------------------------------------------------------------- run


def run(key, ringed, pool):
    name = f"{key}_{'rings' if ringed else 'sphere'}"
    post, (t, f, e, meta) = make_posterior(key, ringed)
    n_noise = post.ndim - len(post.model_names)
    print(f"[{RUN_NAME}:{name}] {t.size} data points, {post.ndim} parameters ({n_noise} noise), "
          f"cadences (min): {[round(c[1] * 1440, 2) for c in post.cadences]}", flush=True)

    start = time.time()
    n_live = (500 if ringed else 300) + 50 * n_noise
    nested = post.nested(n_live=n_live, pool=pool, queue_size=N_PROCESSES, dlogz=0.05)
    nested.save(result_path(key, ringed))
    print(f"[{RUN_NAME}:{name}] nested sampling: ln Z = {nested.log_z:.2f} +/- {nested.log_z_err:.2f}, "
          f"max ln L = {nested.max_log_like:.2f}, {nested.n_calls} calls, {time.time() - start:.0f} s", flush=True)

    # Goodness of fit at the maximum-likelihood point, with and without the fitted noise terms.
    resid = post.flux - post.predict(nested.best)
    chi2_raw = float(np.sum((resid / post.flux_err) ** 2))
    chi2_inflated = float(np.sum(resid**2 / post.variances(nested.best)))
    print(f"[{RUN_NAME}:{name}] best fit: chi2 = {chi2_raw:.1f} with the quoted errors, {chi2_inflated:.1f} "
          f"with fitted jitter, for {t.size} points", flush=True)

    if SKIP_MCMC:
        return
    start = time.time()
    rng = np.random.default_rng(1)
    n_walkers = max(40, 2 * post.ndim + 2)
    init = nested.samples[rng.choice(len(nested.samples), n_walkers, replace=False)]
    mcmc = post.sample(n_walkers=n_walkers, n_steps=4000 if ringed else 3000, start=init, pool=pool)
    mcmc.save(result_path(key, ringed, "mcmc"))
    tau = mcmc.autocorr_time()
    print(f"[{RUN_NAME}:{name}] MCMC: acceptance {mcmc.acceptance:.2f}, autocorrelation times {np.round(tau, 0)}, "
          f"{time.time() - start:.0f} s", flush=True)
    print(mcmc.summary(), flush=True)


if __name__ == "__main__":
    # Arguments: targets ("kepler51b") or single runs ("kepler51b:rings", "hip41378f:sphere").
    RESULTS.mkdir(parents=True, exist_ok=True)
    jobs = []
    for arg in sys.argv[1:] or list(SETTINGS):
        key, _, which = arg.partition(":")
        jobs += [(key, r) for r in (False, True) if not which or which == ("rings" if r else "sphere")]
    with Pool(N_PROCESSES) as pool:
        for key, ringed in jobs:
            run(key, ringed, pool)
