"""Analyse the inference results: evidence, densities, ring physics and future observability.

Run after run_inference.py:  python analyze.py
Writes results/summary.json and figures/*.png
"""

import json
import math
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import corner
import matplotlib.pyplot as plt
import numpy as np

import exoringpy as er
from exoringpy import bayes, plotting

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_inference as R  # noqa: E402

FIG = R.FIGURES
FIG.mkdir(parents=True, exist_ok=True)
R_SUN_IN_R_EARTH = 109.08
M_EARTH_G = 5.972e27
R_EARTH_CM = 6.371e8

# Stellar radius (R_sun, with an assumed 3% uncertainty), effective temperature, and published masses.
SYSTEMS = {
    "hip41378f": {"r_star": 1.30, "teff": 6290, "masses": [
        ("Santerne et al. 2019", 12.0, 3.0), ("Grouffal et al. 2026", 25.0, 5.0)]},
    "kepler51b": {"r_star": 0.94, "teff": 6018, "masses": [
        ("Masuda et al. 2024 (solution 1)", 3.5, 2.1), ("Masuda et al. 2024 (solution 2)", 6.7, 2.8),
        ("Libby-Roberts et al. 2020", 3.69, 1.7)]},
}
RING_PARTICLE_DENSITY = {"ice": 0.92, "rock": 3.0}  # g/cm^3
PARTICLE_DENSITY_GRID = (0.92, 1.5, 2.0, 2.5, 3.0)  # g/cm^3, for the Roche test of the small-planet mode
ROCHE_COEFF = 2.456  # fluid Roche limit: a_R = 2.456 R_p (rho_p / rho_particle)^(1/3)


def posterior_models(key, ringed, mcmc, n=1):
    return R.make_posterior(key, ringed)


def density(rp_ratio, r_star, mass, mass_sd, rng):
    n = rp_ratio.size
    rs = r_star * (1 + 0.03 * rng.standard_normal(n))
    m = mass + mass_sd * rng.standard_normal(n)
    m = np.where(m > 0.1, m, np.nan)  # drop unphysical draws
    r_earth = rp_ratio * rs * R_SUN_IN_R_EARTH
    rho = m * M_EARTH_G / (4 / 3 * math.pi * (r_earth * R_EARTH_CM) ** 3)
    return r_earth, rho


def pct(x):
    x = x[np.isfinite(x)]
    lo, med, hi = np.percentile(x, [16, 50, 84])
    return {"median": float(med), "minus": float(med - lo), "plus": float(hi - med)}


def analyse(key):
    sys_info = SYSTEMS[key]
    rng = np.random.default_rng(0)
    out = {"target": key}
    res = {}
    for ringed in (False, True):
        mpath = R.result_path(key, ringed, "mcmc")
        res[ringed] = {
            "nested": bayes.NestedResult.load(R.result_path(key, ringed)),
            "mcmc": bayes.MCMCResult.load(mpath) if mpath.exists() else None,
        }
    post_s, (t, f, e, meta) = posterior_models(key, False, res[False]["mcmc"])
    post_r, _ = posterior_models(key, True, res[True]["mcmc"])
    out["label"] = meta["label"]

    # ---------------------------------------------------------------- model comparison
    zs, zr = res[False]["nested"], res[True]["nested"]
    out["ln_Z_sphere"], out["ln_Z_rings"] = zs.log_z, zr.log_z
    out["ln_Z_err"] = math.hypot(zs.log_z_err, zr.log_z_err)
    out["ln_K_rings_vs_sphere"] = zr.log_z - zs.log_z
    out["verdict"] = bayes.bayes_factor_verdict(zr.log_z, zs.log_z).replace("model A", "rings").replace("model B", "the sphere")
    out["max_lnL_sphere"], out["max_lnL_rings"] = zs.max_log_like, zr.max_log_like
    out["delta_chi2"] = 2 * (zr.max_log_like - zs.max_log_like)
    out["BIC_sphere"], out["BIC_rings"] = zs.bic, zr.bic
    out["n_points"] = int(t.size)
    out["run"] = R.RUN_NAME
    for post, z, label in ((post_s, zs, "sphere"), (post_r, zr, "rings")):
        resid = post.flux - post.predict(z.best)
        out[f"chi2_best_{label}"] = float(np.sum((resid / post.flux_err) ** 2))
        out[f"chi2_best_{label}_with_fitted_noise"] = float(np.sum(resid**2 / post.variances(z.best)))

    # ---------------------------------------------------------------- MCMC cross-check (posteriors come from nested sampling)
    for ringed, label in ((False, "sphere"), (True, "rings")):
        m = res[ringed]["mcmc"]
        if m is None:
            continue
        tau = m.autocorr_time()
        out[f"mcmc_{label}"] = {"acceptance": m.acceptance, "max_autocorr_steps": float(np.nanmax(tau)),
                                "n_steps": int(m.chain.shape[0]), "n_walkers": int(m.chain.shape[1]),
                                "steps_over_tau": float(m.chain.shape[0] / np.nanmax(tau)),
                                "rp": pct(m.samples()[:, list(m.names).index("rp")])}

    # ---------------------------------------------------------------- posteriors
    s_samples = res[False]["nested"].samples
    r_samples = res[True]["nested"].samples
    names_r = list(post_r.names)
    rp_s = s_samples[:, post_s.names.index("rp")]
    rp_r = r_samples[:, names_r.index("rp")]
    out["params_sphere"] = {n: pct(s_samples[:, k]) for k, n in enumerate(post_s.names)}
    out["params_rings"] = {n: pct(r_samples[:, k]) for k, n in enumerate(names_r)}
    small_all = rp_r < R.SMALL_MODE_CUT[key]
    out["small_mode_fraction"] = float(small_all.mean())
    out["params_rings_small_mode"] = {n: pct(r_samples[small_all, k]) for k, n in enumerate(names_r)}

    # ---------------------------------------------------------------- density & ring physics
    teq = sys_info["teff"] * math.sqrt(1 / (2 * np.median(r_samples[:, names_r.index("a")])))
    out["T_eq_K"] = teq
    out["densities"] = []
    r_out = r_samples[:, names_r.index("r_out")]
    for ref, mass, sd in sys_info["masses"]:
        rs_e, rho_s = density(rp_s, sys_info["r_star"], mass, sd, rng)
        rr_e, rho_r = density(rp_r, sys_info["r_star"], mass, sd, rng)
        entry = {"mass_ref": ref, "mass": mass, "mass_sd": sd,
                 "radius_sphere_Rearth": pct(rs_e), "density_sphere": pct(rho_s),
                 "radius_ringed_Rearth": pct(rr_e), "density_ringed": pct(rho_r)}
        for material, rho_part in RING_PARTICLE_DENSITY.items():
            roche = ROCHE_COEFF * (rho_r / rho_part) ** (1 / 3)
            ok = np.isfinite(roche)
            entry[f"frac_rings_inside_roche_{material}"] = float(np.mean(r_out[ok] <= roche[ok]))
        # The small-planet mode alone (the one that restores ordinary densities).
        small = rp_r < R.SMALL_MODE_CUT[key]
        entry["small_mode_radius_Rearth"] = pct(rr_e[small])
        entry["small_mode_density"] = pct(rho_r[small])
        entry["small_mode_frac_rings_inside_roche"] = {
            str(rho_part): float(np.mean((r_out <= ROCHE_COEFF * (rho_r / rho_part) ** (1 / 3))[small & np.isfinite(rho_r)]))
            for rho_part in PARTICLE_DENSITY_GRID}
        out["densities"].append(entry)

    # ---------------------------------------------------------------- what would distinguish them?
    best_s = post_s.build(zs.best)
    best_r = post_r.build(zr.best)
    show_s, show_r = post_s.display(zs.best), post_r.display(zr.best)  # smooth curves for plotting
    tt = np.linspace(t.min(), t.max(), 4000)
    from dataclasses import replace

    fine = lambda m: replace(m, supersample=1, exposure_time=0.0)  # 1-minute cadence: no smearing
    t1 = np.arange(t.min(), t.max(), 1 / 1440)
    diff_1min = fine(best_r).light_curve(t1) - fine(best_s).light_curve(t1)
    out["max_model_difference_ppm_1min"] = float(np.abs(diff_1min).max() * 1e6)
    # Noise per 1-minute point at which a single transit separates the best fits at 5 sigma.
    out["noise_for_5sigma_per_transit_ppm_1min"] = float(math.sqrt(np.sum(diff_1min**2)) / 5 * 1e6)

    # ---------------------------------------------------------------- figures
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    hrs = t * 24
    axes[0].errorbar(hrs, f, yerr=e, fmt="o", ms=2.5, color=plotting.TEXT_2, alpha=0.45, elinewidth=0.5, label="Data")
    axes[0].plot(tt * 24, show_s.light_curve(tt), color=plotting.PLAIN, linewidth=2, label="Best puffy sphere")
    axes[0].plot(tt * 24, show_r.light_curve(tt), color=plotting.RINGED, linewidth=2, linestyle="--", label="Best ringed planet")
    axes[0].set_ylabel("Relative flux")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].set_title(f"{meta['label']}: {meta['n_transits']} transits", loc="left", fontsize=10)
    for ax, model, color, label in ((axes[1], post_s.predict(zs.best), plotting.PLAIN, "Sphere"),
                                    (axes[2], post_r.predict(zr.best), plotting.RINGED, "Rings")):
        ax.errorbar(hrs, (f - model) * 1e6, yerr=e * 1e6, fmt="o", ms=2.5, color=color, alpha=0.6, elinewidth=0.5)
        ax.axhline(0, color=plotting.TEXT_2, linewidth=0.8)
        ax.set_ylabel(f"{label} residual\n(ppm)")
    axes[2].set_xlabel("Hours from mid-transit")
    for ax in axes:
        plotting._style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG / f"{key}_fits.png", dpi=150)
    plt.close(fig)

    labels = {"rp": "Rp/R*", "b": "b", "r_out": "r_out (Rp)", "ring_inc": "ring inc (deg)", "ring_pa": "ring PA (deg)", "a": "a/R*"}
    keep = [names_r.index(n) for n in labels]
    fig = corner.corner(r_samples[:, keep], labels=list(labels.values()), color=plotting.RINGED,
                        quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt=".3g", title_kwargs={"fontsize": 9})
    fig.suptitle(f"{meta['label']}: ringed-planet posterior", x=0.02, ha="left", fontsize=11)
    fig.savefig(FIG / f"{key}_corner_rings.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot((t1 - 0) * 24, diff_1min * 1e6, color=plotting.RINGED, linewidth=2)
    ax.axhline(0, color=plotting.TEXT_2, linewidth=0.8)
    ax.set_xlabel("Hours from mid-transit")
    ax.set_ylabel("Ringed − sphere\n(ppm)")
    ax.set_title(f"{meta['label']}: where the two best-fit models differ", loc="left", fontsize=10)
    plotting._style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG / f"{key}_model_difference.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for samples, color, label in ((rp_s, plotting.PLAIN, "Puffy sphere"), (rp_r, plotting.RINGED, "Ringed planet")):
        r_e = samples * sys_info["r_star"] * R_SUN_IN_R_EARTH
        ax.hist(r_e, bins=60, density=True, histtype="stepfilled", alpha=0.35, color=color)
        ax.hist(r_e, bins=60, density=True, histtype="step", linewidth=2, color=color, label=label)
    ax.set_xlabel("Planet radius (Earth radii)")
    ax.set_ylabel("Posterior density")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"{meta['label']}: how big is the planet itself?", loc="left", fontsize=10)
    plotting._style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG / f"{key}_radius_posterior.png", dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    summary = [analyse(k) for k in R.SETTINGS]
    (R.RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    for s in summary:
        print(f"\n=== {s['label']} ({s['n_points']} points)")
        print(f"ln Z: sphere {s['ln_Z_sphere']:.2f}, rings {s['ln_Z_rings']:.2f} (+/- {s['ln_Z_err']:.2f})  ->  {s['verdict']}")
        print(f"best-fit delta chi2 (rings better by) {s['delta_chi2']:.2f}; BIC sphere {s['BIC_sphere']:.1f} rings {s['BIC_rings']:.1f}")
        print(f"T_eq ~ {s['T_eq_K']:.0f} K; max model difference {s['max_model_difference_ppm_1min']:.0f} ppm; "
              f"5-sigma per transit needs <= {s['noise_for_5sigma_per_transit_ppm_1min']:.0f} ppm per 1-min point")
        for k in ("sphere", "rings"):
            if "mcmc_" + k in s:
                print(f"MCMC {k}: {s['mcmc_' + k]}")
        print("nested rp sphere", s["params_sphere"]["rp"], "rings", s["params_rings"]["rp"])
        for d in s["densities"]:
            print(f"  mass {d['mass']} ({d['mass_ref']}): sphere R={d['radius_sphere_Rearth']['median']:.2f} Re, "
                  f"rho={d['density_sphere']['median']:.3f}; ringed R={d['radius_ringed_Rearth']['median']:.2f} Re, "
                  f"rho={d['density_ringed']['median']:.3f} g/cc; rings inside Roche: ice {d['frac_rings_inside_roche_ice']:.2f}, "
                  f"rock {d['frac_rings_inside_roche_rock']:.2f}")
        print("ring params:", {k: round(v['median'], 3) for k, v in s["params_rings"].items()})
