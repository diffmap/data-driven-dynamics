# Data-Driven Methods for Dynamical Systems

_This repo contains my work with the assist of AI on implementing methods for learning/approximating dynamical systems_

---

## 1. Motivation

With the advent of AI, modeling systems has shifted towards deep learning methods focused on problems that resemble the regression type

$$
x_t\longmapsto x_{t+1}.
$$
with, 
$$
\min_\theta \frac1N\sum_{i=1}^N
\|y_i-f_\theta(x_i)\|^2.
$$

I came across methods involving diff eqs (DEs) and control which is interesting because it gives a perspective to inform decisions.

The first section covers the methods while the last is application of control on economic policy 

([Section 5](#5-control-application-monetary-policy); folder [`economic_policy_control/`](economic_policy_control/)).

Everything comes from Bramburger's Data-Driven Methods for Dynamical Systems and Steve Brunton's Data-Driven Control with Machine Learning

## 2. Methods

| Method | Model | Folder |
|---|---|---|
| Dynamic mode decomposition with control (DMDc) | A linear map on a delay embedding, from a truncated SVD | [`dmd/`](dmd/) |
| Sparse identification of nonlinear dynamics (SINDy) | A sparse combination of candidate terms, found by sequentially thresholded least squares (STLSQ): a continuous-time equation and a discrete-time map | [`sindy/`](sindy/) |
| Extended DMD (EDMD) and the Koopman operator | A linear map on Gaussian radial basis functions (RBFs) with k-means centers | [`edmd_koopman/`](edmd_koopman/) |
| Neural network one-step map (MLP NARX) | A linear term plus a multilayer perceptron (2 hidden layers of 64 tanh units), trained on multi-step rollouts | [`neural_narx/`](neural_narx/) |
| Autoencoder Koopman model | An encoder to a latent state, linear latent dynamics with an input term, and a decoder | [`autoencoder_koopman/`](autoencoder_koopman/) |



## 3. Simulation and experimentation

### 3.1 The Experiment

To compare the methods on one system, we used the [Silverbox](https://sites.google.com/view/nonlinear-benchmark/benchmarks/silverbox) library.
Silverbox is an electronic circuit that implements a Duffing oscillator, a mass-spring-damper with a cubic (hardening) spring:

$$\ddot{x} + d\dot{x} + kx + k_3x^3 = u.$$

The input $u$ is a voltage, and the output $y$ is the displacement $x$, measured as a voltage. The sample time is 1.638 ms.
For the purpose of this repo it seems to be a good benchmark for nonlinear system identification, so published results exist for comparison ([Champneys et al. 2024](https://arxiv.org/abs/2405.10779)).

### 3.2 Data

| Record | Samples | Use |
|---|---|---|
| Training | 52,049 (the first 80% of the training record) | Fit each model |
| Validation | 13,013 (the last 20%) | Choose every setting: ranks, thresholds, dictionary sizes, training horizons, and random seeds |
| Test: multisine | 21,688 | Final test, inside the training amplitude |
| Test: arrow, full | 40,475 | Final test. The amplitude grows past the largest training amplitude, so this set also tests extrapolation. |
| Test: arrow, no extrapolation | 32,000 | Final test, the part of the arrow inside the training amplitude |

We used each test set once, after all choices were fixed on the validation set.

### 3.3 Shared state and metric

All 5 methods use the same state: the last 10 outputs and the last 10 inputs (the order that Champneys et al. select by AIC).
The metric is the RMSE of a free-run simulation in mV. The model receives the first 50 measured outputs, and after that it uses only its own predictions.
Free-run simulation is harder than one-step prediction, because errors feed back into the state.

### 3.4 Verification

With the help of AI we created code and used established scientific computing libraries to verify our numbers.

Each folder has tests that compare our code with an independent result:

- DMDc against `pydmd`.
- STLSQ against `pysindy`, and recovery of known Duffing coefficients from simulated data.
- The neural networks against known linear systems.
- The LQR and Kalman gains against `python-control`, and the optimal policy against Table 5.3 of Rudebusch and Svensson (1999).

## 4. Results

### 4.1 Accuracy

The 5 methods are not 5 independent competitors. They form 3 approaches, and inside each approach, one method extends another:

- **Linear models (Koopman approach).** Find coordinates in which the dynamics are linear. DMDc uses the delay state as it is. EDMD adds a fixed dictionary of nonlinear functions. The autoencoder Koopman model learns the dictionary.
- **Sparse regression (SINDy).** Select a few terms from a library of candidates. The continuous-time version looks for the physical equation. The discrete-time map aims at prediction.
- **Neural network (MLP NARX).** Learn the nonlinear one-step map directly, with no structure.

For each method, we ask 2 questions. **Does it succeed on Silverbox?** That is, does it do what it is designed to do. **Is it reliable?** That is, does it give the same result for different random seeds and nearby settings, without a divergent simulation.
"Arrow full" tests extrapolation past the training amplitude (Section 3.2).

![Free-run simulation RMSE of all methods](figures/portfolio_figure.png)

*Figure 1: The test RMSE of each method on the 3 Silverbox test sets (logarithmic scale).*

For comparison, Champneys et al. (2024, Table 3) report 6.95 mV (multisine) and 14.2 mV (arrow full) for a linear ARX model, 0.64 and 2.25 mV for a polynomial NARX model, and 0.30 and 0.60 mV for the best result (GP NARX). No model of this project beats the best published result.

**Linear models: a floor of about 7 mV, which only learned coordinates lower.**

- **DMDc succeeds as a baseline.** Rank 11 gives 7.01 mV, within 1% of the published linear ARX model (6.95 mV). It is closed-form and has 1 setting (the rank), so it is reliable. It finds the dominant mode at 69.45 Hz with a damping ratio of 0.048.
- **EDMD does not improve on DMDc.** With 200 Gaussian RBFs, the linear predictor gives 7.12 mV, the same as DMDc. It is not reliable: a polynomial dictionary gives an unstable model (largest eigenvalue magnitude 1.504), and 400 RBFs give a divergent simulation.
  The re-lift predictor lifts the measured state again at each step and gives 0.81 mV. But it is then a nonlinear map, not a linear model, and its simulation diverges with 400 RBFs.
- **The autoencoder Koopman model partly succeeds.** It gives 4.61 mV, 34% less error than DMDc, so learned coordinates help where fixed RBFs do not. It is reliable: 3 seeds agree within 2%, and 8, 16, and 32 latent coordinates give 4.03, 3.91, and 3.88 mV on validation.
  But it has 8 times the error of the nonlinear models. Its dominant mode (69.4 Hz, damping ratio 0.047) is the DMDc mode.
- **A probable reason for the floor:** the hardening spring makes the frequency of the Duffing oscillator change with the amplitude. A linear model has fixed eigenvalues, so it has 1 frequency for all amplitudes. We did not test this reason.

**Sparse regression: succeeds, if the library contains the correct terms.**

- **The SINDy equation succeeds as model discovery.** STLSQ keeps 5 terms, $[1, x, \dot{x}, u, x^3]$: the Duffing equation, with 68.3 Hz, a damping ratio of 0.048, and a hardening spring ($k_3/k = 3.39$). It agrees with the DMDc mode.
  Its accuracy (5.00 mV) is only moderate. It is partly reliable: it depends on the estimate of the derivatives. A 3-point stencil gives 21.8 mV on validation, and a 5-point stencil gives 4.84 mV. With more measurement noise, this risk increases.
- **The SINDy map is the best all-round model on this system.** A library of 41 terms (a constant, the 20 lags, and the squares and cubes of the output lags) with a threshold of $3 \times 10^{-5}$ keeps 28 terms.
  It gives 0.69 mV, and it extrapolates best: 0.75 mV on the full arrow, 3 times less than the MLP NARX. Its cubic terms continue the physics past the training range. It is deterministic and fits in 0.2 s.
  It succeeds here because the library contains the cubic term of the true system. With a wrong library, this result does not transfer.

**Neural network: the most accurate inside the training range, and reliable only with a rollout loss.**

- **The MLP NARX gives the lowest multisine error (0.55 mV).** It beats the published MLP NARX (2.80 mV) and LSTM (1.50 mV). It extrapolates worse than the SINDy map (2.47 mV on the full arrow), because the tanh units saturate.
- **Its reliability depends on the training loss.** We trained 5 random seeds for each training horizon. With a 1-step loss, the median validation RMSE is 0.55 mV, but the worst seed gives 161 mV: 1 seed in 5 fails in free-run simulation.
  With an 8-step loss, the median is 0.59 mV and the worst seed gives 66.5 mV. With a 32-step rollout loss, the median is 0.47 mV, the worst seed gives 0.56 mV, and all 5 seeds succeed.

## 5. Control application: monetary policy

The folder [`economic_policy_control/`](economic_policy_control/) treats the central bank as a controller.
**All control results come from simulation of published or estimated models. We did not test any policy rule on the real economy.**

### 5.1 The control problem

The Federal Reserve sets 1 input, the federal funds rate $i_t$, each quarter. It wants to keep 2 outputs near their targets: inflation $\pi_t$, and the output gap $y_t$ (the percent difference between GDP and potential GDP).
The objective is a quadratic loss,

$$L = E\sum_t \beta^t \left[\pi_t^2 + \lambda\, y_t^2 + \nu\,(i_t - i_{t-1})^2\right],$$

where all variables are deviations from their targets. $\lambda$ is the weight on output, and $\nu = 0.5$ penalizes large changes of the rate.
This is the standard LQ problem of Brunton and Kutz, with 2 differences from an engineering plant. First, we cannot do experiments on the economy, so the model must come from about 250 quarters of observational data.
Second, the rate cannot go below a lower bound (the zero lower bound), so the input is constrained.

We use 2 models of the economy. The first model is a linear state-space system, so it is the plant of a textbook control problem. The second model adds expectations, which change what a controller is.

### 5.2 Model 1: the Rudebusch–Svensson model

$$\pi_{t+1} = \alpha_1\pi_t + \alpha_2\pi_{t-1} + \alpha_3\pi_{t-2} + \alpha_4\pi_{t-3} + \alpha_y y_t + \varepsilon_{t+1}$$
$$y_{t+1} = \beta_1 y_t + \beta_2 y_{t-1} - \beta_r(\bar\imath_t - \bar\pi_t) + \eta_{t+1}$$

Inflation depends on its own 4 lags and on the output gap (a Phillips curve). The output gap depends on its own 2 lags and on the real interest rate (an IS curve). The bars are 4-quarter averages.
The rate affects output after 1 quarter, and output affects inflation after 1 more quarter, so policy acts on inflation with a lag of 2 quarters.

**Why this model.** Rudebusch and Svensson (1999) estimated it by OLS on US data (1961 to 1996), and it is a standard model for the study of policy rules.
It is backward-looking: every variable depends only on the past. Thus it is a linear system $X_{t+1} = AX_t + Bi_t + v_{t+1}$ with 9 states (4 lags of inflation, 2 lags of the output gap, and 3 lags of the rate), and LQR, Kalman filtering, and MPC apply directly.
The paper also publishes the optimal policy and its loss, so we can check our controller against a known answer. As in the paper, the loss uses 4-quarter inflation $\bar\pi_t$, $\lambda = 1$, and $\beta \to 1$.

**Controllers.**

- **LQR.** The optimal rule is $i_t = -KX_t$, from the discrete Riccati equation. Our LQR reproduces the published loss within 0.6% (11.04 against 11.08). It has a 36% lower loss than the Taylor rule ($i = 1.5\pi + 0.5y$), which is the benchmark rule of central banks.
- **Kalman filter (LQG).** The output gap is measured with error. With 2 percentage points of noise, the LQR rule on the noisy measurement loses 57% more than with perfect data. A Kalman filter estimates the state, and the LQR rule acts on the estimate (the separation principle). The extra loss falls to 14%.
- **MPC with the zero lower bound.** At each quarter, MPC solves a quadratic program over a finite horizon, with the bound as a constraint and the LQR value function as the terminal cost. In a deep recession, MPC gives the same path as the LQR rule clipped at the bound (the difference is below $10^{-6}$ points). The reason is that the model has no expectations, so a promise about future rates has no effect today.
- **Data-driven control.** We simulate 250 quarters from the true model, fit a model to the data, design the LQR rule on the fit, and apply it to the true model. Rules designed on unrestricted DMDc and SINDYc fits make the true economy unstable in 41% of samples. Rules designed on a fit with the structure of the true model (structured OLS) are never unstable.
  With 250 quarters, the data cannot determine the 9 x 10 unrestricted DMDc matrix accurately, and an LQR rule that is optimal for a wrong model can destabilize the true one.

### 5.3 Model 2: a hybrid New Keynesian model

Model 1 has a weakness that matters for control. People and firms in the real economy form expectations about future policy, and a change of the policy rule changes those expectations.
A model estimated under one rule then gives wrong predictions under another rule (the Lucas critique). This is why central banks use New Keynesian (DSGE) models, in which expectations are part of the dynamics.

$$\pi_t = \gamma E_t\pi_{t+1} + (1-\gamma)\pi_{t-1} + \kappa x_t + u_t$$
$$x_t = \mu E_t x_{t+1} + (1-\mu)x_{t-1} - \sigma(i_t - E_t\pi_{t+1} - r^n_t)$$

$x_t$ is the output gap, $u_t$ is a cost-push shock, and $r^n_t$ is the natural-rate shock (the real rate at which the output gap is zero). Both shocks are AR(1).

**Why this model.** A purely forward-looking model ($\gamma = \mu = 1$) cannot explain the persistence of US inflation. The hybrid model adds lags, with weights $1-\gamma$ and $1-\mu$, as in Galí and Gertler (1999).
The data decide how forward-looking the economy is. $\gamma = 1$ gives the textbook New Keynesian model, and $\gamma = 0$ gives a backward-looking model similar to model 1.

**Estimation.** We estimate the model by maximum likelihood, with a Kalman filter for the likelihood and the QZ method (Klein 2000) for the solution, on FRED data for 1987 to 2007. This sample has 1 policy regime and no zero lower bound.
Inflation is about two-thirds forward-looking ($\gamma = 0.68$, $\mu = 0.82$), and the Phillips curve is very flat ($\kappa \approx 0.01$).
The data do not identify $\sigma$, the effect of the real rate on output. We fix $\sigma = 0.03$, the largest value that a likelihood-ratio test does not reject.

**The dual mandate.** The Federal Reserve has 2 goals: stable prices and maximum employment. We measure employment by the unemployment gap (`UNRATE` minus `NROU`), and we convert it to the output gap with Okun's law, $\tilde u_t = -0.536\,x_t$.
We compare 2 weights: the balanced approach of the Fed (equal weights on inflation and the unemployment gap), and the welfare weight that the micro-foundations of the model give, which is much smaller.

**Controllers.** With expectations, the rate today depends on what people expect the bank to do later. Thus the controller is a policy that the public knows, not only a gain on the state.

- **Discretion.** The bank re-optimizes each quarter and cannot bind its future choices. We compute it as the fixed point of Söderlind (1999).
- **Commitment.** The bank chooses a plan once and keeps it. The Lagrange multipliers of the forward-looking equations become extra states, and we solve the system with QZ.
- **Simple rules.** The Taylor rule, the rule estimated from the data, and the best simple rule $i_t = f_\pi\pi_t + f_x x_t + f_i i_{t-1}$, found by Nelder-Mead.
- **DMDc + LQR.** The data-driven controller of model 1, applied to this model, to test the Lucas critique.
- **Zero lower bound.** A linear solution cannot represent the bound. For commitment after 1 large shock, we solve the full path as 1 quadratic program. For discretion with random shocks, we use time iteration on a grid (global solution), and a neural network trained by time iteration.

**Results.**

- **Commitment is worth 10% to 22% of the loss.** Discretion loses 9.7% (balanced approach) and 21.5% (welfare weight) more than commitment. The best simple rule loses 6.8% and 10.8%. The Taylor rule loses 237% and 218%.
- **The mandate weight matters.** The welfare weight gives 4 times the volatility of the unemployment gap of the balanced approach (standard deviation 1.22 against 0.31 under commitment).
- **The Lucas critique makes data-driven control fail.** When the weight on expectations ($\gamma = \mu$) is 0.75 or more, every DMDc + LQR rule has a long-run inflation response of about 0. It violates the Taylor principle, and the model has no unique stable solution.
- **Forward guidance at the bound.** Under commitment, the rate stays at the bound 4 quarters longer than the shock requires. The promise of a later boom raises expected inflation during the recession. The bound raises the loss by 85%.
- **The risk of the bound changes policy today.** Under discretion, with no shock today, the rate is at the bound and inflation is 0.52 points below target (a deflation bias). The estimated shocks are large, so this result probably overstates the effect: the model puts the rate at the bound in 57% of quarters, and the US rate was near zero in 23% of quarters since 1987.
- **Neural solvers.** A network trained by time iteration matches the grid solution within 1.6%. A network trained by residual minimization converges to a wrong solution.

The [folder README](economic_policy_control/README.md) and [`report.pdf`](economic_policy_control/report.pdf) give the details and the verification tests.

## 6. Limitations

- Silverbox has low measurement noise. With more noise, SINDy and its derivative estimates are likely to lose more accuracy than the other methods.
- The neural network results depend on the random seed. We report the spread over 3 to 5 seeds.
- The control results depend on the models. In part 2, the size of the natural-rate shocks depends on a parameter that the data do not identify.

## 7. Reproducing the results

```bash
conda activate qmodel
pip install -e "../quantitative modeling"   # qmcore, run from this folder
pip install -e .                             # data_driven_dynamics, run from this folder
python -m qmcore.data update fred            # FRED data for economic_policy_control
python -m pytest .                           # all tests
```

Run the notebook in each method folder before `compare_methods.ipynb`, which reads their `tables/test_rmse.csv`.

The repository does not include the figure PDFs. Run the notebook in a method folder before you compile its `report.tex` with `latexmk -pdf report.tex`.

| Notebook | Run time |
|---|---|
| `neural_narx/narx.ipynb` | About 13 minutes on a laptop GPU (RTX 3050) |
| `autoencoder_koopman/deep_koopman.ipynb` | About 20 minutes on the same GPU |
| `economic_policy_control/new_keynesian.ipynb` | About 22 minutes on the same GPU |
| `compare_methods.ipynb` | About 2 minutes. It retrains each model once for the cost table. |
| The other notebooks | Less than 10 minutes each on a CPU |

## 8. Project structure

| Path | Contents |
|---|---|
| [`dmd/`](dmd/), [`sindy/`](sindy/), [`edmd_koopman/`](edmd_koopman/), [`neural_narx/`](neural_narx/), [`autoencoder_koopman/`](autoencoder_koopman/) | One method each: the code, the tests, a notebook, a report (`report.pdf`), and a README |
| [`economic_policy_control/`](economic_policy_control/) | The control application: 2 notebooks, the code, the tests, and a report |
| [`compare_methods.ipynb`](compare_methods.ipynb) | The comparison of accuracy (Section 4), and the measured compute cost and Big O scaling of each method |
| [`shared/`](shared/) | The Silverbox loader, the delay state, the free-run simulation, and the batched network layers |


Changes from the books:

- Silverbox has an input, so each method uses its version with control. Most of the Bramburger examples have no input.
- The neural networks use PyTorch. The book uses TensorFlow.
- We wrote the methods in NumPy, SciPy, PyTorch, and cvxpy. We use `pydmd`, `pysindy`, and `python-control` only in the tests, to check our code.

## 9. References

- J. J. Bramburger, *Data-Driven Methods for Dynamic Systems*, SIAM, 2024.
- S. L. Brunton and J. N. Kutz, *Data-Driven Science and Engineering*, Cambridge University Press.
- M. D. Champneys et al., "Baseline results for selected nonlinear system identification benchmarks", arXiv:2405.10779, 2024.
- J. L. Proctor, S. L. Brunton, and J. N. Kutz, "Dynamic mode decomposition with control", *SIAM Journal on Applied Dynamical Systems*, 15, 2016.
- S. L. Brunton, J. L. Proctor, and J. N. Kutz, "Discovering governing equations from data by sparse identification of nonlinear dynamical systems", *PNAS*, 113, 2016.
- B. Lusch, J. N. Kutz, and S. L. Brunton, "Deep learning for universal linear embeddings of nonlinear dynamics", *Nature Communications*, 9, 2018.
- G. D. Rudebusch and L. E. O. Svensson, "Policy rules for inflation targeting", in J. B. Taylor (ed.), *Monetary Policy Rules*, University of Chicago Press, 1999.
