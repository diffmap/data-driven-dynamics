# Sparse identification of nonlinear dynamics (SINDy)

_Bramburger, Chapter 3: the Duffing equation of the Silverbox circuit from data, and a sparse delay map._

---

## Key question

Can a sparse regression find the physical equation of a circuit, and how accurate is that equation?

## Method map

```mermaid
flowchart LR
    accTitle: SINDy Workflow
    accDescr: Silverbox data feeds 2 forms of SINDy. The continuous form finds the Duffing equation. The map form gives the best simulation accuracy.
    data[Silverbox u and y] --> deriv[5-point derivatives]
    deriv --> ode[STLSQ on 11 terms in x, v, u]
    ode --> duffing[Duffing equation: 5 terms]
    data --> delay[Delay state]
    delay --> map[STLSQ on 41 lag terms]
    map --> sim[Free-run simulation on the test sets]
    duffing --> sim
```

![Simulation error of both SINDy models on the arrow test set](figures/portfolio_figure.png)

*Figure 1: The 5-term Duffing equation (blue) and the 28-term map (orange) on the arrow test set.*

## Key findings

The identified equation is

$$\ddot{y} = c_0 + c_1 y + c_2 \dot{y} + c_3 u + c_7 y^3,$$

with a natural frequency of 68.3 Hz, a damping ratio of 0.048, and a hardening cubic spring. DMD gives 69.5 Hz and 0.048.

| Model | Terms | Multisine (mV) | Arrow full (mV) | Arrow no extrapolation (mV) |
|---|---|---|---|---|
| SINDy map | 28 | 0.69 | 0.75 | 0.56 |
| SINDy ODE (Duffing) | 5 | 5.00 | 6.27 | 3.87 |
| Polynomial NARX, Champneys et al. (2024) | not given | 0.64 | 2.25 | 0.57 |
| LTI ARX, Champneys et al. (2024) | 20 | 6.95 | 14.2 | 6.59 |

- The derivative estimate decides the continuous-time result. A 3-point stencil gives 21.8 mV on validation, and a 5-point stencil gives 4.8 mV.

## Files

- `sindy.py` contains STLSQ, the 2 libraries, the RK4 simulation of the equation, and the Duffing parameters.
- `test_sindy.py` recovers a simulated Duffing equation and compares STLSQ with `pysindy`.
- `sindy.ipynb` selects the thresholds, analyzes the equation, and writes `figures/` and `tables/`.
- `report.tex` and `report.pdf` give the write-up.

## Run

```bash
conda activate qmodel
python -m pytest sindy
```
