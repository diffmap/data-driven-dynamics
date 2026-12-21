# Dynamic mode decomposition with control (DMDc)

_Bramburger, Chapter 2: a linear model of the Silverbox circuit from a delay embedding._

---

## Key question

How much of a nonlinear circuit can the best linear model explain?

## Method map

```mermaid
flowchart LR
    accTitle: DMDc Workflow
    accDescr: Silverbox data becomes a delay state, DMDc fits a linear map, validation picks the SVD rank, and the model is simulated on 3 test sets.
    data[Silverbox u and y] --> delay[Delay state: 10 output lags and 10 input lags]
    delay --> svd[Truncated SVD of the stacked data]
    svd --> ab[Linear map A and input matrix B]
    ab --> eig[Eigenvalues: frequency and damping]
    ab --> sim[Free-run simulation on the test sets]
```

![DMDc simulation error on the arrow test set](figures/portfolio_figure.png)

*Figure 1: The simulation error grows with the input amplitude. A linear model cannot represent the cubic spring.*

## Key findings

| Model | Multisine (mV) | Arrow full (mV) | Arrow no extrapolation (mV) |
|---|---|---|---|
| DMDc, rank 11 | 7.01 | 14.5 | 6.63 |
| LTI ARX, Champneys et al. (2024) | 6.95 | 14.2 | 6.59 |

- The validation set selects rank 11 of 20.
- DMDc agrees with the published linear ARX result within 3%. Both are least-squares linear models with the same lags.
- The eigenvalues show one dominant resonance at 69.5 Hz with a damping ratio of 0.048.

## Files

- `dmd.py` fits DMDc with a truncated SVD and converts the eigenvalues to frequency and damping.
- `test_dmd.py` checks the fit on a known linear system and compares the eigenvalues with `pydmd`.
- `dmd.ipynb` selects the rank, analyzes the eigenvalues, and writes `figures/` and `tables/`.
- `report.tex` and `report.pdf` give the write-up.

## Run

```bash
conda activate qmodel
python -m pytest dmd
```
