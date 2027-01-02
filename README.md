# Hybrid CO retrieval: a learning project

Turns an infrared satellite spectrum (IASI, 2143 to 2181 cm⁻¹) into a carbon monoxide profile, using optimal estimation and a neural network together.

**Start here.** The notebooks explain every step in plain language, and GitHub shows them with all their figures, so you can read them without installing anything.

1. [Part 1: build it](notebooks/hybrid_co_retrieval.ipynb), on simulated spectra
2. [Part 2: real IASI spectra](notebooks/real_iasi_spectra.ipynb), over the September 2024 Amazon fires
3. [Part 3: find the faults and fix them](notebooks/improving_the_retrieval.ipynb), tested worldwide on four days of 2026
4. [Part 4: look by day](notebooks/day_and_night.ipynb), where warm ground makes heavy smoke read much closer to TROPOMI
5. [Part 5: how wrong can we be?](notebooks/error_budget.ipynb), a full error budget
6. [Part 6: catching clouds](notebooks/catching_clouds.ipynb), which keeps about four times as many spectra
7. [Part 7: much faster](notebooks/much_faster.ipynb), with the same physics and the same answers
8. [Part 8: a first look at other gases](notebooks/other_gases.ipynb): ammonia shows up over the Amazon by day, formic acid does not

> **Part 1 uses simulated data.** The absorption lines are real (HITRAN2020). The atmospheres and "measurements" are invented, and the same physics makes and inverts them. The scores are therefore optimistic and say nothing yet about real IASI data.

## The idea

```
spectrum ──> neural network ──> first guess ──> one physics step ──> check ──> answer, error bar,
                                                                      │        averaging kernel
                                                                      └─ fails: full optimal estimation
```

The network only chooses where the search starts. The prior never changes, so the spectrum is not counted twice.

## Results on real IASI spectra

Night-time, cloud-screened, 18 channels, compared with TROPOMI. Values are the median column divided by TROPOMI's, from the latest version (two priors, emissivity tilt).

| Day | Sea | Land | Correlation |
|---|---|---|---|
| 8 January 2026, worldwide | 1.00 | 1.00 | 0.88 |
| 8 April 2026, worldwide | 0.98 | 0.95 | 0.90 |
| 8 July 2026, worldwide | 1.00 | 0.95 | 0.82 |
| 8 October 2026, worldwide | 1.00 | 0.96 | 0.95 |
| 5 September 2024, Amazon fires | 1.02 | 0.75 | 0.86 |

**Main weakness:** at night, heavy Amazon smoke reads about a third too low (41 % before Part 3). In the morning, with warmer ground, smoke reads closer on five of six dates over the Amazon and southern Africa (median 0.69 to 1.01 of TROPOMI, against 0.51 to 1.02 at night). It is still about 30 % low on one date. Over 1,200 smoky scenes near Indonesia in October 2026 it reads 8 % too low, where NOAA's operational infrared retrieval, NUCAPS, reads 29 % too low. Cold night-time ground makes the lowest layers invisible or even reverses their signal. **Speed:** about 1.2 ms per spectrum on one core, against 38 ms for the original full method. Choosing 262 of 17,000 wavenumbers gives a factor of about 17, and the network another factor of about 2. **Clouds:** a flag made from the retrieval itself keeps about half of all night spectra, against 12 to 15 % with the camera rule, at nearly the same quality. Low, warm cloud can still slip through. **Error budget:** about 11 to 14 % for one spectrum and 22 % in night-time smoke. Averages cannot be trusted to better than about 5 %, mainly because of CO line widths and strengths. The hybrid stays within about 0.2 error bars of the full method for 95 % of spectra. This is a learning project, not a validated product.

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
8. `co_retrieval/two_beliefs.py`: "normal air" and "smoke" priors, and the emissivity tilt
9. `co_retrieval/error_budget.py`: mistakes made on purpose, to see what they do
10. `co_retrieval/fast_forward.py`: the same physics at far fewer wavenumbers
11. `co_retrieval/other_gases.py`: an index that looks for ammonia

## Data sources

`sample/amazon_2024-09-05.npz` is rebuilt by `tools/build_sample.py` from: IASI spectra in the [NOAA-NASA Joint Archive](https://psl.noaa.gov/data/nnja_obs/) (Frolov et al., 2026, [doi:10.1175/BAMS-D-25-0157.1](https://doi.org/10.1175/BAMS-D-25-0157.1), CC BY 4.0, subset extracted here), the NOAA GDAS analysis, and TROPOMI CO (contains modified Copernicus Sentinel data, 2024 to 2026). The `day_*.npz` files and `smoke_202610.npz` (a random 1,200 scenes with TROPOMI above 4e18 and a NUCAPS match, from four days run with `--smoke`) come from `tools/build_days.py`, which adds NOAA's NUCAPS product from [NOAA open data](https://registry.opendata.aws/noaa-jpss/). The `allsky_*` files come from `tools/build_days.py --allsky`. The `amazon_day_*`, `amazon_night_*` and `africa_*` files come from `tools/build_pairs.py`, and so does `other_gases.npz` (run with `--allsky --wide`, clear land scenes only, seven dates joined). HITRAN2020 line data and the MT_CKD water vapour continuum (AER) are downloaded at run time.
