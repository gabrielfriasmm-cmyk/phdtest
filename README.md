# Hybrid CO retrieval: a learning project

Turns a simulated infrared satellite spectrum (IASI-like, 2143 to 2181 cm⁻¹) into a carbon monoxide profile, using optimal estimation and a neural network together.

**Start here:** [notebooks/hybrid_co_retrieval.ipynb](notebooks/hybrid_co_retrieval.ipynb). It explains every step in plain language, and GitHub shows it with all its figures, so you can read it without installing anything.

> **Simulated data.** The absorption lines are real (HITRAN2020). The atmospheres and "measurements" are invented, and the same physics makes and inverts them. The scores are therefore optimistic and say nothing yet about real IASI data.

## The idea

```
spectrum ──> neural network ──> first guess ──> one physics step ──> check ──> answer, error bar,
                                                                      │        averaging kernel
                                                                      └─ fails: full optimal estimation
```

The network only chooses where the search starts. The prior never changes, so the spectrum is not counted twice.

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
