# Are super-puffs ringed? HIP 41378 f and Kepler-51 b

This repository contains the analysis code, data and results for the research note *Rings or Puffy Spheres? Bayesian Evidence from Kepler and K2 Photometry of HIP 41378 f and Kepler-51 b*.

It is a Bayesian comparison of two explanations for two very-low-density planets. One is a puffy, ringless sphere. The other is a smaller planet with opaque rings. Light curves are computed with [ExoRingPy](https://pypi.org/project/exoringpy/) ([docs](https://exoringpy.vercel.app/)).

| Target | Data | ln K (rings / sphere) | Ringed-mode planet radius |
|---|---|---|---|
| HIP 41378 f | K2 C5 + C18, 2 transits | −1.93 ± 0.33 | 4.3 R⊕ (80% of posterior) |
| Kepler-51 b | Kepler Q1–17, 29 transits | −1.80 ± 0.31 | 3.4 R⊕ (83% of posterior) |

For both planets the data mildly favour the sphere. The ringed solutions that restore normal densities need rocky rings reaching beyond the Roche limit. The two models differ mostly in short features at ingress and egress, which 30-minute exposures smear out. A single 1-minute-cadence transit with about 190 ppm per point (HIP 41378 f) or 300 ppm per point (Kepler-51 b) would separate them at 5σ.

![Summary figure](figures/rnaas_figure.png)

## Reproduce

```bash
pip install -r requirements.txt      # pins exoringpy==0.1.0, the version used for these results
python prepare_data.py               # download, detrend and stack the Kepler/K2 light curves
python run_inference.py              # nested sampling + MCMC (many hours; uses 15 processes)
python analyze.py                    # evidence, densities, Roche limits, figures
python forecast.py                   # photometric precision needed to decide
python make_rnaas_figure.py          # the summary figure
```

The repository already contains every sampling output, so you can skip `run_inference.py` and run the last three scripts directly.

## Contents

| Path | What it holds |
|---|---|
| `data/` | detrended, stacked light curves (`.npz`) and their metadata (`.json`) |
| `results/` | nested-sampling and MCMC samples, `summary.json`, `forecast.json`, run logs |
| `figures/` | all plots, including `rnaas_figure.pdf` |
| `rnaas/` | the research note (AASTeX) and its figure |

## Notes

- Posteriors and evidences come from nested sampling with dynesty. The ringed model's MCMC mixed poorly on its multimodal posterior, so the MCMC runs serve only as a cross-check for the sphere model. The Kepler-51 b ringed MCMC was not run.
- Kepler and K2 data come from MAST through lightkurve.

## License

MIT
