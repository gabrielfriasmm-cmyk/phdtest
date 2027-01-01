# Hybrid CO retrieval: a learning project

Turns an infrared satellite spectrum (IASI, 2143 to 2181 cm⁻¹) into a carbon monoxide profile, using optimal estimation and a neural network together.

**Start here.** Both notebooks explain every step in plain language, and GitHub shows them with all their figures, so you can read them without installing anything.

1. [Part 1: build it](notebooks/hybrid_co_retrieval.ipynb), on simulated spectra
2. [Part 2: real IASI spectra](notebooks/real_iasi_spectra.ipynb), over the September 2024 Amazon fires

> **Part 1 uses simulated data.** The absorption lines are real (HITRAN2020). The atmospheres and "measurements" are invented, and the same physics makes and inverts them. The scores are therefore optimistic and say nothing yet about real IASI data.

## The idea

```
spectrum ──> neural network ──> first guess ──> one physics step ──> check ──> answer, error bar,
                                                                      │        averaging kernel
                                                                      └─ fails: full optimal estimation
```

The network only chooses where the search starts. The prior never changes, so the spectrum is not counted twice.

## Results on 2000 real IASI spectra

One night, 18 channels, compared with TROPOMI from the afternoon before.

| | Gap to full OE, in error bars (typical / 95 %) | Column / TROPOMI, sea | Column / TROPOMI, land |
|---|---|---|---|
| Network alone | 0.30 / 0.84 | 0.99 | 0.59 |
| **Hybrid** | **0.04 / 0.49** | **1.01** | **0.63** |
| Full OE | reference | 1.01 | 0.66 |

The spectra are fitted to within the noise. Over heavy smoke the columns are about 40 % too low. Most of that is expected, because thermal infrared sees little of the air near the ground. This is a learning project, not a validated product.

## Results on 500 simulated scenes

| Method | Typical gap to full OE (error bars) | Worst gap | Time per scene |
|---|---|---|---|
| Network alone | 0.36 | 1.98 | 0.02 ms (in a batch) |
| Prior + one physics step | 0.27 | 7.97 | 17 ms |
| **Hybrid** | **0.03** | **0.24** | **24 ms** |
| Full OE, loose stopping rule | 0.002 | 0.13 | 41 ms |
| Full OE | reference | reference | 50 ms |

Known weaknesses, both shown in the notebook: strong fire plumes near the ground are underestimated by every method, and a partial cloud can pass all the checks unnoticed.

## Run it

```
pip install -r requirements.txt
jupyter notebook notebooks/hybrid_co_retrieval.ipynb
python -m pytest            # checks the physics and the mathematics
```

The first run downloads about 90 MB of line data and builds a table, which takes a few minutes. After that the notebook takes about four minutes on four cores.

## Read the code in this order

1. `co_retrieval/spectroscopy.py`: absorption lines to cross-sections
2. `co_retrieval/atmosphere.py`: layers, prior, invented scenes
3. `co_retrieval/forward.py`: atmosphere to spectrum, and the Jacobian
4. `co_retrieval/oe.py`: optimal estimation
5. `co_retrieval/ml.py`: PCA and the neural network
6. `co_retrieval/hybrid.py`: the two together
7. `co_retrieval/real_forward.py` and `real_data.py`: what changes for real spectra

## Data sources

`sample/amazon_2024-09-05.npz` is rebuilt by `tools/build_sample.py` from: IASI spectra in the [NOAA-NASA Joint Archive](https://psl.noaa.gov/data/nnja_obs/) (Frolov et al., 2026, [doi:10.1175/BAMS-D-25-0157.1](https://doi.org/10.1175/BAMS-D-25-0157.1), CC BY 4.0, subset extracted here), the NOAA GDAS analysis, and TROPOMI CO (contains modified Copernicus Sentinel data, 2024). HITRAN2020 line data and the MT_CKD water vapour continuum (AER) are downloaded at run time.
