# The central bank as a controller

_Brunton and Kutz, linear control and data-driven control: LQR, Kalman filtering, MPC at the zero lower bound, and data-driven identification on a model of US inflation and output. Part 2 adds a hybrid New Keynesian model with the Fed's dual mandate, the Lucas critique, and global and neural solutions at the zero lower bound._

---

> **All control results come from simulation.** The plant of part 1 is the published model of Rudebusch and Svensson (1999).
> The plant of part 2 is a hybrid New Keynesian model estimated on FRED data. No policy rule was tested on the real economy.

## Key question

How well can a central bank control inflation and output with a model that it learns from about 250 quarters of data?
Part 2: what changes when people expect future policy?

## Method map

```mermaid
flowchart LR
    accTitle: Monetary Control Workflow
    accDescr: The published model is the plant. LQR, Kalman filtering and MPC design policies. Structured OLS, DMDc and SINDYc identify models from data, and 3 tests verify them.
    plant[Published model: 9 states, rate as input] --> lqr[LQR optimal rule]
    lqr --> lqg[Kalman filter for a noisy output gap]
    lqr --> mpc[MPC with the zero lower bound]
    fred[FRED: inflation, output gap, funds rate] --> ident[Structured OLS, DMDc, SINDYc]
    ident --> mc[Known-truth Monte Carlo]
    ident --> oos[Forecasts for 2010 to 2019]
    ident --> robust[Robustness across plants]
```

![Recession at the zero lower bound](figures/portfolio_figure.png)

*Figure 1: A recession with the rate at the zero lower bound. MPC (green) and the clipped LQR rule (orange) give the same path in this model.*

## Key findings

| Question | Result |
|---|---|
| Does the LQR reproduce the paper? | Yes. Loss 11.04 against the published 11.08. All 4 checked cases agree within 0.6%. |
| Optimal rule against the Taylor rule | Loss 11.04 against 17.31. The Taylor rule is 57% worse. |
| Output gap measured with 2 pp of noise | The noisy rule loses 57%. With a Kalman filter, the loss is 14%. |
| MPC at the zero lower bound | Same path as the clipped LQR rule (difference below 1e-6 pp). The model has no expectations. |
| Known truth, 250 quarters | Rules designed on structured OLS: 0% unstable. Rules designed on DMDc and SINDYc: 41% unstable. |
| Closed-loop identification | Without policy shocks, DMDc is unstable in 74% of runs. |
| Forecasts for 2010 to 2019 | Inflation: close to a VAR(2). Output gap: worse than a random walk (0.95 pp against 0.39 pp). |
| Robustness | The optimal rule loses at most 16% on 4 other plants. The Taylor rule loses 45% to 112%. |

## Part 2: hybrid New Keynesian model (`new_keynesian.ipynb`)

$$\pi_t = \gamma E_t\pi_{t+1} + (1-\gamma)\pi_{t-1} + \kappa x_t + u_t, \qquad x_t = \mu E_t x_{t+1} + (1-\mu)x_{t-1} - \sigma(i_t - E_t\pi_{t+1} - r^n_t)$$

The loss is the dual mandate: PCE inflation, and the unemployment gap (`UNRATE` minus `NROU`) through Okun's law ($\omega = 0.536$).

| Question | Method | Result |
|---|---|---|
| How forward-looking is US inflation (1987 to 2007)? | Maximum likelihood, Kalman filter, QZ | $\gamma = 0.68$, $\mu = 0.82$. Very flat Phillips curve ($\kappa \approx 0.01$). The data do not identify $\sigma$. |
| What is commitment worth? | Discretion (Söderlind), commitment (QZ on the first-order conditions) | Discretion loses 9.7% (balanced approach) to 21.5% (welfare weight). The best simple rule loses 6.8% to 10.8%. |
| Does the mandate weight matter? | Balanced approach against welfare weight | The welfare weight gives 4 times the unemployment-gap volatility (0.31 against 1.22). |
| Lucas critique | DMDc + LQR rules in economies with weight $w$ on expectations | For $w \ge 0.75$, every designed rule violates the Taylor principle (long-run inflation response about 0) and has no stable solution. |
| Forward guidance at the bound | Commitment as one quadratic program (cvxpy) | The rate stays at the bound 4 quarters longer. The bound raises the loss by 85%. |
| The risk of the bound | Time iteration on a grid (PyTorch interpolation on the GPU) | With no shock today, the rate is at the bound and inflation is 0.52 points below target (deflation bias). |
| Neural solvers | Residual minimization against neural time iteration | Residual minimization finds wrong solutions (errors larger than the solution). Neural time iteration matches the grid within 1.6%. |
| The estimated rule at the bound | Time iteration, 5 states | No bounded solution: a deflation spiral, as in part 1. |

Limits: the size of the natural-rate shocks depends on $\sigma$, which the data do not identify. With $\sigma = 0.03$, the model puts the rate at the bound in 57% of quarters; the US rate was near zero in 23% of quarters since 1987.

## Files

- `rs_model.py` contains the plant, the LQR, the Taylor rule, the exact loss from the Lyapunov equation, and the simulation.
- `lqg.py` contains the steady-state Kalman filter and the loss simulation with a noisy output gap.
- `mpc.py` contains MPC with the zero lower bound (`cvxpy`, Clarabel solver).
- `estimation.py` contains the FRED data, structured OLS, DMDc (from `../dmd`), SINDYc (from `../sindy`), the data simulation, and the forecasts.
- `test_control.py` checks the LQR against Table 5.3 of the paper, and the LQR and Kalman gains against `python-control`. It also checks MPC against the LQR and the structured OLS against a long simulated sample.
- `economic_policy_control.ipynb` runs part 1 and writes `figures/` and `tables/`.
- `nk_model.py` contains the hybrid New Keynesian model, the QZ solver (Klein 2000), and the closed-loop loss.
- `nk_estimation.py` contains the PCE data, Okun's law, and maximum likelihood with the Kalman filter.
- `nk_policy.py` contains discretion, commitment, the DMDc fit, the LQR rule, and the best simple rule.
- `zlb.py` contains optimal commitment at the zero lower bound as one quadratic program.
- `global_solution.py` contains time iteration on a grid for discretion (2 states) and for the rule (5 states), with multilinear interpolation in PyTorch.
- `neural_solver.py` contains the neural solvers: residual minimization and neural time iteration.
- `test_nk.py` checks QZ against the model equations, the Taylor principle, discretion against the closed form, commitment against the targeting rule, the QP and both global solvers against the linear solution, both neural solvers, and maximum likelihood against simulated data.
- `new_keynesian.ipynb` runs part 2 and writes `figures/nk_*` and `tables/nk_*`. It takes about 22 minutes on a laptop GPU (RTX 3050).
- `report.tex` and `report.pdf` give the write-up.

## Data

Run `python -m qmcore.data update fred` first. The `macro_quarterly` group of the `fred` source has `GDPC1`, `GDPPOT`, `GDPCTPI`, `FEDFUNDS`, `PCEPI`, `UNRATE`, and `NROU`.

## Run

```bash
conda activate qmodel
python -m pytest economic_policy_control
```

The folder is not named `control/`. That name would hide the `control` library (`python-control`) when the folder is on `sys.path`.
