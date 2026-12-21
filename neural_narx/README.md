# Neural network one-step map (MLP NARX)

_Bramburger, Chapter 5: a neural network one-step map of the Silverbox circuit, and how the training horizon affects free-run simulation._

---

## Key question

Does a neural network that learns the nonlinear function beat the hand-built libraries, and how must it be trained?

## Method map

```mermaid
flowchart LR
    accTitle: MLP NARX Workflow
    accDescr: The delay state feeds a linear term plus an MLP. Training uses rollouts of 1, 8, or 32 steps with 5 seeds each, and the selected network is simulated on the test sets.
    delay[Delay state: 10 output and 10 input lags] --> net[Linear term + MLP 2 x 64 tanh]
    net --> roll[Rollout loss over H steps]
    roll --> seeds[5 seeds per horizon, batched on the GPU]
    seeds --> sim[Free-run simulation on the test sets]
```

![MLP NARX simulation error on the arrow test set](figures/portfolio_figure.png)

*Figure 1: The worst one-step seed and the selected 32-step network on the arrow test set.*

## Key findings

| Horizon H | Median validation (mV) | Worst seed (mV) | Seeds above 5 mV |
|---|---|---|---|
| 1 | 0.55 | 161 | 1 of 5 |
| 8 | 0.59 | 66.5 | 1 of 5 |
| 32 | 0.47 | 0.56 | 0 of 5 |

| Model | Multisine (mV) | Arrow full (mV) | Arrow no extrapolation (mV) |
|---|---|---|---|
| MLP NARX, H = 32 | 0.55 | 2.47 | 0.52 |
| MLP NARX, Champneys et al. (2024) | 2.80 | 5.18 | 2.40 |
| LSTM, Champneys et al. (2024) | 1.50 | 2.68 | 0.96 |

- The training horizon controls reliability, not typical accuracy.
- The network is the most accurate model of this project on the multisine test, but the SINDy map extrapolates better (0.75 mV on the arrow).

## Files

- `narx.py` contains the network, the rollout loss, and the batched training of several seeds.
- `test_narx.py` checks the rollout loss, the training on a linear system, and that each batched member matches its extracted network.
- `narx.ipynb` compares the horizons, selects the network, and writes `figures/` and `tables/`. It takes about 13 minutes on a laptop GPU (RTX 3050).
- `report.tex` and `report.pdf` give the write-up.

## Run

```bash
conda activate qmodel
python -m pytest neural_narx
```
