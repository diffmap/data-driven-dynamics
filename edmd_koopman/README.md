# Extended DMD and the Koopman operator (EDMD)

_Bramburger, Chapter 2: a linear model in lifted coordinates for the Silverbox circuit, and where it fails._

---

## Key question

Can a linear model in lifted coordinates represent a nonlinear circuit well enough for linear control?

## Method map

```mermaid
flowchart LR
    accTitle: EDMD Workflow
    accDescr: The delay state is lifted with Gaussian RBFs, EDMD fits a linear map in the lifted space, and 2 predictors are tested.
    data[Silverbox delay state] --> lift[Dictionary: 1, state, 200 Gaussian RBFs]
    lift --> fit[Least squares: A and B]
    fit --> eig[Lifted eigenvalues: mode and harmonic]
    fit --> lin[Linear predictor: lift once]
    fit --> relift[Re-lift predictor: lift at each step]
```

![EDMD simulation error on the arrow test set](figures/portfolio_figure.png)

*Figure 1: The linear predictor (blue) has the same error as DMD. Re-lifting at each step (orange) reduces it by about 7 times on the arrow.*

## Key findings

| Model | Linear in the lifted state? | Multisine (mV) | Arrow full (mV) | Arrow no extrapolation (mV) |
|---|---|---|---|---|
| EDMD linear predictor, 200 RBFs | Yes | 7.12 | 15.0 | 6.67 |
| EDMD re-lift, 200 RBFs | No | 0.81 | 2.08 | 0.62 |
| DMDc, rank 11 (`../dmd`) | Yes | 7.01 | 14.5 | 6.63 |

- A polynomial dictionary is not closed. Its largest eigenvalue has a size of 1.50, and the linear predictor diverges.
- The lifted model has the 69.4 Hz mode and a mode at 138.4 Hz, which is within 0.3% of the second harmonic.
- The linear predictor gives no gain over DMD on the test sets. The accuracy comes back only when the model is no longer linear.

## Files

- `edmd.py` contains the RBF dictionary, the EDMD fit, and the 2 predictors.
- `test_edmd.py` checks the dictionary and checks that both predictors are exact on a linear system.
- `edmd.ipynb` shows the closure problem, selects the number of centers, analyzes the eigenvalues, and writes `figures/` and `tables/`.
- `report.tex` and `report.pdf` give the write-up.

## Run

```bash
conda activate qmodel
python -m pytest edmd_koopman
```
