# MH6832 Assignment 1: Portfolio optimization in a binomial market

## 1. Overview

This repository contains the code, figures and result tables for MH6832 Assignment 1. We design a
binomial market with 10 independent stocks, a finite wealth grid with two absorbing exits (Low and
High), and a menu of six dollar portfolios. An investor maximises the expected discounted sum of
weekly CARA utilities until the first exit. The same finite MDP is solved by three methods:

| Task | Script | Method | Report item |
|---|---|---|---|
| 1 | `task1_value_iteration.py` | Synchronous value iteration under the known law | Figure 1 (`figures/value_iteration.pdf`) |
| 2 | `task2_policy_iteration.py` | Policy iteration with exact evaluation; compared with Task 1 | Figure 2 (`figures/policy_iteration.pdf`), Table 1 (`results/table1.csv`) |
| 3 | `task3_mc_control.py` | First-visit Monte Carlo control: exploring starts and two epsilon-greedy runs | Figure 3 (`figures/exploration_sensitivity.pdf`), Table 2 (`results/table2.csv`) |

`market.py` holds the shared model (parameters, exact transition model, projection, sampler,
policy evaluation and validation of every constraint of the brief).

## 2. Model

**Market** (`d = 10`, weekly returns independent across stocks and weeks):

| Stock | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | S10 |
|---|---|---|---|---|---|---|---|---|---|---|
| r+ | 0.02 | 0.03 | 0.04 | 0.05 | 0.06 | 0.08 | 0.10 | 0.12 | 0.15 | 0.20 |
| r- | -0.02 | -0.025 | -0.035 | -0.045 | -0.055 | -0.07 | -0.09 | -0.11 | -0.14 | -0.18 |
| p | 0.53 | 0.54 | 0.55 | 0.555 | 0.56 | 0.565 | 0.57 | 0.575 | 0.58 | 0.585 |

**Wealth grid**: `L = 20`, `H = 60`, step 2, `G = {20, 22, ..., 58}` (m = 20 points), `x0 = 40`,
state space `X = G ∪ {Low, High}`. Projection: `Phi(y) = Low` if `y < L`, the largest grid point
`<= y` if `L <= y < H`, and `High` if `y >= H` (y is rounded to 9 decimals before flooring).

**Portfolio menu D** (dollar amounts; uninvested cash earns 0):

| Portfolio | Holdings | Cost b(a) | E[a.Z] | SD(a.Z) |
|---|---|---|---|---|
| P1 | $10 S5 + $10 S6 | 20 | 0.2415 | 0.9375 |
| P2 | $15 S1 + $15 S2 | 30 | 0.0885 | 0.5087 |
| P3 | $10 S3 + $10 S4 + $10 S5 | 30 | 0.2338 | 0.8294 |
| P4 | $20 S7 + $20 S8 | 40 | 0.8110 | 2.9513 |
| P5 | $20 S9 + $20 S10 | 40 | 1.4100 | 4.7135 |
| P6 | $15 S6 + $15 S7 + $15 S8 | 45 | 0.8295 | 2.4787 |

Feasible actions `A(x) = {a in D : b(a) <= x}` (77 feasible (x, a) pairs).

**Preferences**: `U(y) = 1 - exp(-alpha y)` with `alpha = 0.03` (`alpha * x0 = 1.2`), discount
`gamma = 0.9`. The reward `R_{t+1} = U(Y_{t+1})` uses pre-projection wealth and includes the exit
trade; terminal values are 0. Since `r- > -1`, `Y > 0`, so rewards lie in (0, 1) and
`0 <= v <= 1/(1 - gamma) = 10`.

**Why these choices.** Volatility and up/down asymmetry increase from S1 to S10, so the menu spans
low- to high-risk positions; the cheapest portfolio (P1, cost 20) is affordable at every grid point
including L; P4 versus P1 at `x0` shows the risk-return trade-off (higher mean 0.811 > 0.241 and
higher SD 2.95 > 0.94); High is reachable from `x0`, e.g. holding P5 through four all-up weeks
gives 40 -> 46 -> 52 -> 58 -> High (probability about 0.013); and one all-down week strictly
lowers the state for every feasible action, so m consecutive all-down weeks force an exit.

## 3. Requirements & setup

Python >= 3.10 (tested with Python 3.13). Only `numpy` and `matplotlib` are used.

**macOS / Linux**

```bash
git clone https://github.com/Julie-Duan/MH6832_Assignment1.git
cd MH6832_Assignment1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/Julie-Duan/MH6832_Assignment1.git
cd MH6832_Assignment1
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

After activation, `python` refers to the virtual environment's interpreter, so the commands below
work on every platform. All later commands are run from the repository root with the virtual
environment active.

## 4. How to reproduce

Run from the repository root. Each script is self-contained (it recomputes everything it needs) and
writes into `figures/` and `results/`, creating them if necessary (the committed copies are
overwritten). Timings are approximate and depend on the machine. The scripts can be run in any
order; each one is independent of the others' output files.

**Market summary and validation** (optional, a few seconds):

```bash
python market.py
```

Prints the stock and portfolio tables, all validation checks (PASS/FAIL), the High-reaching path and
the episode-length pilot; writes `results/market_summary.json`.

**Task 1: value iteration** (a few seconds):

```bash
python task1_value_iteration.py
```

Writes `figures/value_iteration.pdf` and `results/task1.json`. Last printed line (Figure 1 caption):
`Final v(x0)=6.216564, greedy portfolio at x0 = P4 ($20 S7 + $20 S8), eta=1e-10, K=192 sweeps`.

**Task 2: policy iteration** (a few seconds):

```bash
python task2_policy_iteration.py
```

Writes `figures/policy_iteration.pdf`, `results/table1.csv`, `results/table1_full.csv` and
`results/task2.json`. Prints `v(x0)` per round (`5.985853 -> 6.100179 -> 6.216564`), Table 1,
the maximum difference to value iteration (`7.169e-10 <= 9.0e-10`) and the differing actions (none).

**Task 3: first-visit Monte Carlo control** (about 1–2 minutes; three runs of 50,000 episodes):

```bash
python task3_mc_control.py
```

Writes `figures/exploration_sensitivity.pdf`, `results/checkpoints.csv`, `results/table2.csv` and
`results/task3.json`. Prints the gap at every checkpoint, the Figure 3 caption text (greedy portfolio
at `x0` at the first and last checkpoints) and Table 2 with the exact cross-check.

## 5. Settings for reproducibility

| Item | Value |
|---|---|
| Random numbers | `numpy.random.default_rng(seed)` only; one generator per run, used for both returns and actions |
| VI tolerance eta | `1e-10`, synchronous sweeps from `v0 = 0` |
| PI initial policy | most expensive feasible portfolio (largest b(a); smallest index among equal costs) |
| PI evaluation | exact linear solve of `(I - gamma P_pi) v = r_pi` |
| PI tie tolerance | switch only if `max_a q(x,a) > q(x, pi(x)) + 1e-10` |
| Greedy tie rule (global) | argmax with the smallest portfolio index (P1 < P2 < ... < P6) |
| MC seeds | exploring starts: 1; epsilon = 0.05: 2; epsilon = 0.20: 3 |
| MC initial values / policies | `q_hat = 0`; ES: P1 everywhere; epsilon-greedy around P1 everywhere |
| Exploring-start distribution mu | uniform over all 77 feasible (x, a) pairs with x in G |
| Epsilon-greedy runs | start at `x0`, epsilon-greedy from the first action; epsilon in {0.05, 0.20} |
| Training budget | 50,000 episodes per run, each simulated to exit |
| Checkpoints | n in {100, 1000, 5000, 20000, 50000} |
| Checkpoint evaluation | ES: greedy deterministic policy; epsilon runs: actual epsilon-greedy policy |
| Table 2 test | 10,000 fresh episodes from `x0` per policy; seeds 2026 (ES greedy), 2027 (epsilon = 0.05) |

## 6. Expected key results

All runs are deterministic (fixed seeds), so a rerun reproduces every number below and every
point in the three figures. Raw floats in `results/` may differ from the committed files only in
the last one or two digits (about 1e-14) across machines because of floating-point rounding in the
linear algebra; all reported values, policies and figures are unchanged.

| Quantity | Value |
|---|---|
| v*(x0) (policy iteration benchmark) | 6.216564 |
| Greedy portfolio at x0 | P4 ($20 S7 + $20 S8) |
| Optimal policy | x = 20-28: P1; 30-38: P3; 40-54: P4; 56-58: P3 |
| VI sweeps (eta = 1e-10) | 192 |
| PI policies | 3 (j = 0, 1, 2): 5.985853, 6.100179, 6.216564 |
| max_x \|v_VI(x) - v_PI(x)\| | 7.17e-10 (bound gamma eta / (1 - gamma) = 9e-10); no differing actions |

Table 1 (`results/table1.csv`):

| Wealth | Initial | After first improvement | Final |
|---|---|---|---|
| 20 | P1 | P1 | P1 |
| 30 | P2 | P3 | P3 |
| 40 | P4 | P4 | P4 |
| 50 | P6 | P2 | P4 |
| 56 | P6 | P2 | P3 |

Figure 3 gaps `v*(x0) - v_{pi_n}(x0)` (`results/checkpoints.csv`):

| Run | n = 100 | 1,000 | 5,000 | 20,000 | 50,000 | g(x0) first / last |
|---|---|---|---|---|---|---|
| Exploring starts (greedy) | 0.3576 | 0.0811 | 0.0283 | 0.0148 | 0.0139 | P1 / P4 |
| epsilon = 0.05 | 0.1726 | 0.1171 | 0.0791 | 0.0465 | 0.0348 | P5 / P4 |
| epsilon = 0.20 | 0.1861 | 0.1240 | 0.0996 | 0.0811 | 0.0811 | P4 / P4 |

Table 2 (`results/table2.csv`, 10,000 fresh episodes from x0; exact values in brackets):

| Policy | Fraction Y < L | Fraction Y >= H | Mean tau (weeks) |
|---|---|---|---|
| Greedy after exploring starts | 1.0000 [1.0000] | 0.0000 [0.0000] | 38.10, SE 0.36 [38.56] |
| epsilon-greedy (epsilon = 0.05) | 0.9971 [0.9970] | 0.0029 [0.0030] | 34.18, SE 0.24 [34.45] |

The greedy policies essentially never take the upper exit: rewards are always positive, so reaching
High ends the reward stream early, and near H the policies de-risk (optimal policy: P3 at 56-58;
the tested exploring-starts policy: P2 at 56 and P1 at 58, whose maximum one-week gains of $0.75 and
$1.40 cannot reach 60). The exact upper-exit probability of the tested ES policy from x0 is 0.
For the 0.05-greedy policy, High exits come only from exploratory choices near H: P5 at 54
(S9 and S10 both up gives Y = 61) contributes most, with smaller contributions from P4 at 56-58
(S7 and S8 both up gives Y = 60.40 from 56) and P6; the exact upper-exit probability is 0.0030.

## 7. Repository structure

```
MH6832_Assignment1/
├── README.md
├── requirements.txt
├── market.py                 # shared parameters, exact model, projection, sampler, evaluation, validation
├── task1_value_iteration.py  # -> figures/value_iteration.pdf, results/task1.json
├── task2_policy_iteration.py # -> figures/policy_iteration.pdf, results/task2.json, results/table1*.csv
├── task3_mc_control.py       # -> figures/exploration_sensitivity.pdf, results/task3.json,
│                             #    results/table2.csv, results/checkpoints.csv
├── figures/                  # generated figures (committed)
└── results/                  # generated data (committed); market_summary.json from market.py
```

## 8. Data used for training in Task 3

Task 3 learns only from sampled returns: `MarketEnv.step` draws the 10 up/down moves with the
run's generator and returns the next state and the reward `U(Y)`; it never reads the transition
matrix `P` or the expected rewards `r`. The known law (exact enumeration of the 2^10 = 1024
outcomes) is used only to evaluate frozen policies at checkpoints, to compute the benchmark
`v*(x0)` by policy iteration, and to cross-check the simulated Table 2 values.
