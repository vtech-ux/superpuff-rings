"""How much does ln K change if the error bars are inflated so that chi^2/N ~ 1?

Reweights the saved v1 nested-sampling posterior samples. With every variance
multiplied by s, ln L' = c - chi^2 / (2 s) - (N/2) ln s, and
Z' / Z = E_posterior[L' / L]. Uses every saved sample. White noise only:
correlated noise is not tested.

    SUPERPUFF_RUN=v1 python reweight_errors.py      -> results/reweight_errors.json
"""
import json
import os
from multiprocessing import Pool

import numpy as np
from scipy.special import logsumexp

os.environ.setdefault("SUPERPUFF_RUN", "v1")
import run_inference as R  # noqa: E402

INFLATION = 1.4  # variance factor; brings the best-fit chi^2/N from ~1.3-1.4 to ~1
_post = None


def _init(key, ringed):
    global _post
    _post, _ = R.make_posterior(key, ringed)


def _ll(theta):
    return _post.log_likelihood(theta)


def reweight(key, ringed, processes):
    _, (t, f, e, meta) = R.make_posterior(key, ringed)
    r = np.load(R.result_path(key, ringed, "nested"), allow_pickle=True)
    samples = r["samples"]
    with Pool(processes, initializer=_init, initargs=(key, ringed)) as pool:
        ll = np.array(pool.map(_ll, list(samples), chunksize=64))
    n = len(t)
    c = -0.5 * np.sum(np.log(2 * np.pi * np.asarray(e) ** 2))
    chi2 = -2 * (ll - c)
    ll_new = c - 0.5 * chi2 / INFLATION - 0.5 * n * np.log(INFLATION)
    d_lnz = logsumexp(ll_new - ll) - np.log(len(ll))
    return {"log_z": float(r["log_z"]), "log_z_inflated": float(r["log_z"]) + float(d_lnz),
            "chi2_min_over_n": float(chi2.min() / n), "n_samples": int(len(ll))}


def main():
    processes = int(os.environ.get("SUPERPUFF_PROCESSES", 15))
    out = {"inflation": INFLATION}
    for key in ("hip41378f", "kepler51b"):
        res = {m: reweight(key, m == "rings", processes) for m in ("sphere", "rings")}
        res["ln_K"] = res["rings"]["log_z"] - res["sphere"]["log_z"]
        res["ln_K_inflated"] = res["rings"]["log_z_inflated"] - res["sphere"]["log_z_inflated"]
        out[key] = res
        print(f"{key}: ln K {res['ln_K']:.2f} -> {res['ln_K_inflated']:.2f}", flush=True)
    with open(os.path.join(R.RESULTS, "reweight_errors.json"), "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
