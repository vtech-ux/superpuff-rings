"""Precision needed to tell the dominant ringed solution from the puffy sphere with one 1-minute-cadence transit.

For posterior draws of the small-planet ringed mode and of the sphere, compute the per-point noise (1-min cadence)
at which one transit separates the pair at 5 sigma: sigma = sqrt(sum(diff^2)) / 5.
"""
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
from exoringpy import bayes
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_inference as R  # noqa: E402

CUT = {"hip41378f": 0.055, "kepler51b": 0.06}  # rp/R* below this = small-planet ring mode
out = {}
rng = np.random.default_rng(2)
for key in R.SETTINGS:
    t, f, e, meta = R.load(key)
    nest = {r: bayes.NestedResult.load(R.RESULTS / f"{key}_{'rings' if r else 'sphere'}_nested.npz") for r in (0, 1)}
    post = {r: bayes.Posterior(R.base_model(key, meta, bool(r)), t, f, e, R.priors_for(key, bool(r))) for r in (0, 1)}
    rs = nest[1].samples
    small = rs[rs[:, list(nest[1].names).index("rp")] < CUT[key]]
    t1 = np.arange(t.min(), t.max(), 1 / 1440)
    fine = lambda m: replace(m, supersample=1, exposure_time=0.0)
    sig, peak = [], []
    for _ in range(200):
        d = fine(post[1].build(small[rng.integers(len(small))])).light_curve(t1) - \
            fine(post[0].build(nest[0].samples[rng.integers(len(nest[0].samples))])).light_curve(t1)
        sig.append(np.sqrt(np.sum(d**2)) / 5 * 1e6)
        peak.append(np.abs(d).max() * 1e6)
    out[key] = {"small_mode_fraction": len(small) / len(rs),
                "noise_5sigma_1min_ppm_percentiles_16_50_84": np.percentile(sig, [16, 50, 84]).tolist(),
                "peak_difference_ppm_percentiles_16_50_84": np.percentile(peak, [16, 50, 84]).tolist()}
    print(key, json.dumps(out[key]))
(R.RESULTS / "forecast.json").write_text(json.dumps(out, indent=2))
