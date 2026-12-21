# Autoencoder Koopman model

_Bramburger, Chapter 6: an autoencoder that learns coordinates in which the Silverbox dynamics are linear, with an input term._

---

## Key question

Can learned coordinates make a linear model of a nonlinear circuit better than fixed coordinates (DMD, EDMD)?

## Method map

```mermaid
flowchart LR
    accTitle: Autoencoder Koopman Workflow
    accDescr: The encoder lifts the output window to a latent state, the latent state evolves linearly with the input, and the decoder returns the output.
    window[Output window: 10 lags] --> enc[Encoder E]
    enc --> latent[Latent state g]
    latent --> lin["g next = K g + B v"]
    input[Input window v] --> lin
    lin --> dec[Decoder D]
    dec --> y[Predicted output]
```

![Autoencoder Koopman simulation error on the arrow test set](figures/portfolio_figure.png)

*Figure 1: The simulation error of the linear latent model on the arrow test set.*

## Key findings

| Model (linear in its state) | Coordinates | Multisine (mV) | Arrow full (mV) | Arrow no extrapolation (mV) |
|---|---|---|---|---|
| Autoencoder Koopman, m = 32 | 32 (learned) | 4.61 | 10.35 | 4.35 |
| EDMD linear predictor (`../edmd_koopman`) | 211 (fixed RBFs) | 7.12 | 15.0 | 6.67 |
| DMDc (`../dmd`) | 10 (delay state) | 7.01 | 14.5 | 6.63 |

- Learned coordinates give 31% to 35% less error than EDMD with fixed RBFs.
- The 3 seeds agree within 2%. The latent dimension matters little (median validation RMSE 4.03, 3.91, and 3.88 mV for m = 8, 16, and 32).
- The dominant mode of K is at 69.4 Hz with a damping ratio of 0.047, the same as in DMD.
- The nonlinear maps (SINDy map, MLP NARX) are still 7 to 8 times more accurate. The latent model is the most accurate model in this project that is linear in its state.

## Check on an exact Koopman system

`exact_koopman.py` trains the same kind of model on $x_{k+1} = 0.9x_k$, $y_{k+1} = 0.8y_k + 0.5x_k^2$. This system has the exact
Koopman eigenfunctions $x$ ($\lambda = 0.9$), $x^2$ ($\lambda = 0.81$), and $y - 50x^2$ ($\lambda = 0.8$).

- With a linear decoder and 3 latent coordinates, the eigenvalues are identifiable. The 5 seeds give real eigenvalues within 0.002 of the exact values, and the eigenfunctions match to within 0.3% in L2. The L2 error hides an 11% error in the $y$ coefficient of $\varphi_{0.8}$, because the $x^2$ term dominates the norm.
- The modes of the close pair (0.8, 0.81) are ill-conditioned. The $y$-mode of $\lambda_{0.81}$ is $0.5/(\lambda_{0.81} - \lambda_{0.8})$, so a learned gap of 0.0078 gives 63.9 in place of 50 (28% error).
- With a nonlinear decoder, the eigenvalues are not identifiable. $\mathrm{sign}(\varphi)|\varphi|^p$ is also an eigenfunction, with the eigenvalue $\lambda^p$. The Silverbox model has a nonlinear decoder, so its spectrum is one of many valid spectra.

![Learned and exact Koopman eigenfunctions](figures/exact_eigenfunctions.png)

## Files

- `deep_koopman.py` contains the batched autoencoder, the 3-part loss, the training, and the linear latent simulation.
- `test_deep_koopman.py` checks training on a linear system and checks that the simulation uses only the first window and the input. It also checks that each batched member matches its extracted network.
- `deep_koopman.ipynb` selects the latent dimension and the seed, analyzes the eigenvalues of K, and writes `figures/` and `tables/`. It takes about 20 minutes on a laptop GPU (RTX 3050).
- `exact_koopman.py`, `test_exact_koopman.py`, and `exact_koopman.ipynb` contain the check on the exact Koopman system. The notebook trains 10 networks in about 10 minutes on a laptop GPU (RTX 3050) and writes `figures/exact_*`. The test takes about 90 seconds on a CPU.
- `report.tex` and `report.pdf` give the write-up.

## Run

```bash
conda activate qmodel
python -m pytest autoencoder_koopman
```
