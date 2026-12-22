# Are super-puffs ringed? HIP 41378 f and Kepler-51 b

This repository contains the analysis code, data and results for the research note *Refitting Hides the Rings: Testing Ringed Super-puff Models for HIP 41378 f and Kepler-51 b*.

Archived on Zenodo: [10.5281/zenodo.25545673](https://doi.org/10.5281/zenodo.25545673).

It is a Bayesian comparison of two explanations for two very-low-density planets. One is a puffy, ringless sphere. The other is a smaller planet with opaque rings. Light curves are computed with [ExoRingPy](https://pypi.org/project/exoringpy/) ([docs](https://exoringpy.vercel.app/)).

| Target | Data | ln K (rings / sphere) | Ringed-mode planet radius |
|---|---|---|---|
| HIP 41378 f | K2 C5 + C18, 2 transits | −1.93 ± 0.33 | 4.2 R⊕ (80% of posterior) |
| Kepler-51 b | Kepler Q1–17, 29 transits | −1.80 ± 0.31 | 3.3 R⊕ (83% of posterior) |

For both planets the data mildly favour the sphere. The best fits leave χ²/N ≈ 1.3–1.4. Inflating the errors so χ²/N ≈ 1 gives ln K = −1.82 for both planets (`reweight_errors.py`), but correlated noise is not tested. For Kepler-51 b the small-planet ringed solution needs rings beyond the Roche limit. For HIP 41378 f the verdict depends on mass and particle density: at 25 M⊕ the rings fit inside the limit if the particles are less dense than about 2 g cm⁻³, but at 12 M⊕ almost none fit for particles of 1.5 g cm⁻³.

The forecast asks how precise a single 1-minute-cadence transit must be to separate the models at 5σ:

| Noise per 1-min point for 5σ | HIP 41378 f | Kepler-51 b |
|---|---|---|
| Fixed posterior draws | ~200 ppm | ~300 ppm |
| Sphere refitted to the ringed curve | ~40 ppm | ~190 ppm |

A refitted sphere absorbs much of the ring signature, so comparisons between fixed models overstate how easily photometry can rule out rings.

![Summary figure](figures/rnaas_figure.png)

## Reproduce

The note's results come from the `v1` run: long-cadence data with white noise. Set `SUPERPUFF_RUN=v1` for every script.

```bash
pip install -r requirements.txt               # pins exoringpy==0.1.0, the version used for these results
export SUPERPUFF_RUN=v1                       # PowerShell: $env:SUPERPUFF_RUN = "v1"
python prepare_data.py --cadence long         # download, detrend and stack the Kepler/K2 light curves
python run_inference.py                       # nested sampling + MCMC (many hours; uses 15 processes)
python analyze.py                             # evidence, densities, Roche limits, figures
python forecast.py                            # refit forecast -> results/forecast_refit.json (slow)
python make_rnaas_figure.py                   # the summary figure
python reweight_errors.py                     # ln K with inflated error bars -> results/reweight_errors.json
```

The repository already contains every sampling output and the forecast results. You can skip `run_inference.py` and `forecast.py` and run `analyze.py`, `make_rnaas_figure.py` and `reweight_errors.py` directly.

`run_inference.py` also supports likelihoods with a jitter term (`lc_jitter`, `sc_jitter`) and a Gaussian-process term (`sc_gp`). The `sc_*` runs need short-cadence data from `python prepare_data.py --cadence best`. The note does not use these runs.

## Contents

| Path | What it holds |
|---|---|
| `data/` | detrended, stacked light curves (`.npz`) and their metadata (`.json`) |
| `results/` | nested-sampling and MCMC samples, `summary.json`, `forecast_refit.json` (the forecast used in the note), the older `forecast.json`, run logs |
| `figures/` | all plots, including `rnaas_figure.pdf` |
| `rnaas/` | the research note (AASTeX) and its figure |

## Notes

- Posteriors and evidences come from nested sampling with dynesty. The ringed model's MCMC mixed poorly on its multimodal posterior, so the MCMC runs serve only as a cross-check for the sphere model. The Kepler-51 b ringed MCMC was not run.
- Kepler and K2 data come from MAST through lightkurve.

## License

MIT
