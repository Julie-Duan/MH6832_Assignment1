"""Shared binomial market model for MH6832 Assignment 1.

This module contains
  * all fixed model parameters (market, wealth grid, portfolio menu, preferences),
  * the exact finite MDP built by enumerating all 2^d up/down outcomes,
  * the grid projection Phi_G and the CARA utility,
  * exact policy evaluation and the global greedy tie rule,
  * a sampling environment (MarketEnv) used for Monte Carlo training in Task 3,
  * exact exit statistics from absorbing Markov chain theory,
  * validation of every constraint in the assignment brief.

Running ``python market.py`` prints a market summary, runs all validation
checks, pilots the episode lengths and writes results/market_summary.json.
"""

from __future__ import annotations

import csv
import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Output locations (relative to this file, created on demand)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"


def ensure_dirs() -> None:
    """Create the figures/ and results/ directories if they do not exist."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1.1 Market: d = 10 independent binomial stocks
# ---------------------------------------------------------------------------
STOCK_NAMES = [f"S{i}" for i in range(1, 11)]
R_UP = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20])
R_DOWN = np.array([-0.02, -0.025, -0.035, -0.045, -0.055, -0.07, -0.09, -0.11, -0.14, -0.18])
P_UP = np.array([0.53, 0.54, 0.55, 0.555, 0.56, 0.565, 0.57, 0.575, 0.58, 0.585])
D = len(STOCK_NAMES)

# ---------------------------------------------------------------------------
# 1.2 Wealth grid G = {20, 22, ..., 58}, X = G u {Low, High}
# ---------------------------------------------------------------------------
L = 20.0
H = 60.0
STEP = 2.0
X0 = 40.0
GRID = L + STEP * np.arange(int(round((H - L) / STEP)))
M = len(GRID)
LOW = M  # state index of the absorbing state Low
HIGH = M + 1  # state index of the absorbing state High
STATE_NAMES = [f"{g:g}" for g in GRID] + ["Low", "High"]

# ---------------------------------------------------------------------------
# 1.3 Portfolio menu D (dollar amounts per stock)
# ---------------------------------------------------------------------------
PORTFOLIO_NAMES = [f"P{j}" for j in range(1, 7)]
_PORTFOLIO_HOLDINGS = [
    {"S5": 10, "S6": 10},
    {"S1": 15, "S2": 15},
    {"S3": 10, "S4": 10, "S5": 10},
    {"S7": 20, "S8": 20},
    {"S9": 20, "S10": 20},
    {"S6": 15, "S7": 15, "S8": 15},
]
PORTFOLIOS = np.zeros((len(_PORTFOLIO_HOLDINGS), D))
for _j, _hold in enumerate(_PORTFOLIO_HOLDINGS):
    for _stock, _amount in _hold.items():
        PORTFOLIOS[_j, STOCK_NAMES.index(_stock)] = _amount
N_ACTIONS = PORTFOLIOS.shape[0]
COSTS = PORTFOLIOS.sum(axis=1)
PORTFOLIO_LABELS = [
    f"{name}: " + " + ".join(f"${amt:g} {stk}" for stk, amt in hold.items())
    for name, hold in zip(PORTFOLIO_NAMES, _PORTFOLIO_HOLDINGS)
]

# ---------------------------------------------------------------------------
# 1.4 Preferences
# ---------------------------------------------------------------------------
ALPHA = 0.03
GAMMA = 0.9

# Global tolerance for "strict improvement" decisions.
TIE_TOL = 1e-10


def portfolio_label(a_idx: int) -> str:
    """Readable label such as 'P4 ($20 S7 + $20 S8)'."""
    name, rest = PORTFOLIO_LABELS[a_idx].split(": ", 1)
    return f"{name} ({rest})"


# ---------------------------------------------------------------------------
# Projection and utility
# ---------------------------------------------------------------------------
def project(y: float) -> int:
    """Grid projection Phi_G(y) returning a state index.

    0..M-1 are grid points, M is Low and M+1 is High. The value is rounded to
    9 decimals first so that e.g. 41.9999999999 is mapped to 42, not 40.
    """
    y = float(np.round(y, 9))
    if y < L:
        return LOW
    if y >= H:
        return HIGH
    return min(int(math.floor((y - L) / STEP)), M - 1)


def project_array(y: np.ndarray) -> np.ndarray:
    """Vectorised version of :func:`project` (identical rounding rule)."""
    y = np.round(np.asarray(y, dtype=float), 9)
    idx = np.minimum(np.floor((y - L) / STEP), M - 1)
    out = np.where(y < L, LOW, np.where(y >= H, HIGH, idx))
    return out.astype(int)


def utility(y):
    """CARA utility U(y) = 1 - exp(-alpha * y)."""
    return 1.0 - np.exp(-ALPHA * np.asarray(y, dtype=float))


# ---------------------------------------------------------------------------
# Exact model (known law; used by Tasks 1-2 and for evaluation in Task 3)
# ---------------------------------------------------------------------------
@dataclass
class Model:
    G: np.ndarray  # (m,) grid points
    m: int  # number of grid points
    n_actions: int  # |D|
    x0_idx: int  # index of x0 in G
    gamma: float
    cost: np.ndarray  # (|D|,) b(a)
    feasible: np.ndarray  # (m, |D|) bool, b(a) <= x
    r: np.ndarray  # (m, |D|) E[U(Y)], nan where infeasible
    P: np.ndarray  # (m, |D|, m+2) transition probabilities, 0 where infeasible
    outcome_up: np.ndarray  # (2^d, d) bool, up/down pattern of each outcome
    outcome_prob: np.ndarray  # (2^d,) probability of each outcome
    Z: np.ndarray  # (2^d, d) return vector of each outcome
    gains: np.ndarray  # (2^d, |D|) dollar gain a.Z of each portfolio
    Y: np.ndarray  # (m, |D|, 2^d) pre-projection wealth for each outcome
    next_state: np.ndarray  # (m, |D|, 2^d) Phi_G(Y) for each outcome


def build_model() -> Model:
    """Enumerate all 2^d outcomes and build r(x, a) and P(s' | x, a)."""
    n_out = 2**D
    outs = ((np.arange(n_out)[:, None] >> np.arange(D)) & 1).astype(bool)
    prob = np.prod(np.where(outs, P_UP, 1.0 - P_UP), axis=1)
    Z = np.where(outs, R_UP, R_DOWN)
    gains = Z @ PORTFOLIOS.T  # (n_out, |D|)

    feasible = COSTS[None, :] <= GRID[:, None] + 1e-12
    Y = GRID[:, None, None] + gains.T[None, :, :]  # (m, |D|, n_out)
    nxt = project_array(Y)
    rew = utility(Y)

    r = np.full((M, N_ACTIONS), np.nan)
    P = np.zeros((M, N_ACTIONS, M + 2))
    for x in range(M):
        for a in range(N_ACTIONS):
            if not feasible[x, a]:
                continue
            r[x, a] = float(np.dot(prob, rew[x, a]))
            P[x, a] = np.bincount(nxt[x, a], weights=prob, minlength=M + 2)

    x0_idx = int(np.argmin(np.abs(GRID - X0)))
    return Model(
        G=GRID.copy(), m=M, n_actions=N_ACTIONS, x0_idx=x0_idx, gamma=GAMMA,
        cost=COSTS.copy(), feasible=feasible, r=r, P=P, outcome_up=outs,
        outcome_prob=prob, Z=Z, gains=gains, Y=Y, next_state=nxt,
    )


# ---------------------------------------------------------------------------
# Value functions, policies and the global tie rule
# ---------------------------------------------------------------------------
def q_from_v(model: Model, v: np.ndarray) -> np.ndarray:
    """q(x, a) = r(x, a) + gamma * sum_s' P(s'|x, a) v(s'); -inf if infeasible.

    v is the m-vector on the grid; terminal values are fixed at zero.
    """
    v_full = np.concatenate([v, [0.0, 0.0]])
    q = np.where(model.feasible, model.r, 0.0) + model.gamma * (model.P @ v_full)
    return np.where(model.feasible, q, -np.inf)


def greedy_from_q(q_row, feasible_row, current=None, tol: float = TIE_TOL) -> int:
    """Global tie rule.

    Returns the argmax over feasible actions, taking the smallest portfolio
    index among exact ties. If ``current`` is given and its value is within
    ``tol`` of the maximum, the current action is kept.
    """
    vals = np.where(feasible_row, q_row, -np.inf)
    best = int(np.argmax(vals))  # np.argmax returns the first (smallest) index
    if current is not None and feasible_row[current] and vals[current] >= vals[best] - tol:
        return int(current)
    return best


def greedy_policy(model: Model, q: np.ndarray) -> np.ndarray:
    """Deterministic greedy action per grid point under the tie rule."""
    return np.array([greedy_from_q(q[x], model.feasible[x]) for x in range(model.m)])


def deterministic_policy_matrix(model: Model, actions) -> np.ndarray:
    """One-hot (m, |D|) policy matrix from an action index per state."""
    pi = np.zeros((model.m, model.n_actions))
    pi[np.arange(model.m), np.asarray(actions, dtype=int)] = 1.0
    assert np.all(pi[~model.feasible] == 0.0), "policy selects an infeasible action"
    return pi


def epsilon_greedy_matrix(model: Model, greedy_actions, eps: float) -> np.ndarray:
    """pi(a|x) = eps/|A(x)| + (1-eps) 1{a = g(x)} on feasible actions."""
    n_feas = model.feasible.sum(axis=1, keepdims=True)
    pi = np.where(model.feasible, eps / n_feas, 0.0)
    pi[np.arange(model.m), np.asarray(greedy_actions, dtype=int)] += 1.0 - eps
    return pi


def uniform_policy_matrix(model: Model) -> np.ndarray:
    """Uniformly random policy over feasible actions."""
    return model.feasible / model.feasible.sum(axis=1, keepdims=True)


def _policy_kernel(model: Model, pi: np.ndarray):
    pi = np.asarray(pi, dtype=float)
    assert pi.shape == (model.m, model.n_actions)
    assert np.all(pi[~model.feasible] == 0.0), "policy puts mass on infeasible actions"
    assert np.allclose(pi.sum(axis=1), 1.0)
    r_pi = np.sum(pi * np.where(model.feasible, model.r, 0.0), axis=1)
    P_pi = np.einsum("xa,xas->xs", pi, model.P)
    return r_pi, P_pi


def evaluate_policy(model: Model, pi: np.ndarray) -> np.ndarray:
    """Exact evaluation: solve (I - gamma P_pi) v = r_pi on the grid."""
    r_pi, P_pi = _policy_kernel(model, pi)
    A = np.eye(model.m) - model.gamma * P_pi[:, : model.m]
    return np.linalg.solve(A, r_pi)


def exit_stats_exact(model: Model, pi: np.ndarray, start_idx: int | None = None) -> dict:
    """Exact exit probabilities and moments of tau via N = (I - Q)^{-1}."""
    if start_idx is None:
        start_idx = model.x0_idx
    _, P_pi = _policy_kernel(model, pi)
    Q = P_pi[:, : model.m]
    R_abs = P_pi[:, model.m :]
    N = np.linalg.inv(np.eye(model.m) - Q)
    B = N @ R_abs  # absorption probabilities (Low, High)
    t = N @ np.ones(model.m)  # expected steps to absorption
    var_t = (2.0 * N - np.eye(model.m)) @ t - t**2
    return {
        "p_low": float(B[start_idx, 0]),
        "p_high": float(B[start_idx, 1]),
        "mean_tau": float(t[start_idx]),
        "sd_tau": float(math.sqrt(max(var_t[start_idx], 0.0))),
        "mean_tau_all": t,
        "p_low_all": B[:, 0],
        "p_high_all": B[:, 1],
    }


def pilot_episode_lengths(model: Model, optimal_actions=None) -> dict:
    """Exact E[tau] from x0 (and its maximum over the grid) for pilot policies."""
    policies = {
        "always_P1": deterministic_policy_matrix(model, np.zeros(model.m, dtype=int)),
        "uniform_random": uniform_policy_matrix(model),
    }
    if optimal_actions is not None:
        policies["optimal"] = deterministic_policy_matrix(model, optimal_actions)
    out = {}
    for name, pi in policies.items():
        st = exit_stats_exact(model, pi)
        worst = int(np.argmax(st["mean_tau_all"]))
        out[name] = {
            "mean_tau_from_x0": st["mean_tau"],
            "sd_tau_from_x0": st["sd_tau"],
            "p_low_from_x0": st["p_low"],
            "p_high_from_x0": st["p_high"],
            "max_mean_tau_over_grid": float(st["mean_tau_all"][worst]),
            "argmax_wealth": float(model.G[worst]),
        }
    return out


# ---------------------------------------------------------------------------
# Sampling environment (Task 3). It never reads model.P or model.r.
# ---------------------------------------------------------------------------
class MarketEnv:
    """Simulates one week of returns; only uses the primitive market parameters."""

    def __init__(self) -> None:
        self.r_up = R_UP.copy()
        self.r_down = R_DOWN.copy()
        self.p_up = P_UP.copy()
        self.portfolios = PORTFOLIOS.copy()
        self.grid = GRID.copy()
        self.m = M
        self.n_actions = N_ACTIONS
        self.x0_idx = int(np.argmin(np.abs(GRID - X0)))
        # Feasibility only depends on prices of the actions, not on the law.
        self.feasible = COSTS[None, :] <= GRID[:, None] + 1e-12
        self.feasible_actions = [np.flatnonzero(self.feasible[x]) for x in range(M)]

    def step(self, x_idx: int, a_idx: int, rng: np.random.Generator):
        """Returns (next_state, reward=U(Y), done, Y)."""
        assert self.feasible[x_idx, a_idx], "infeasible action"
        up = rng.random(D) < self.p_up
        z = np.where(up, self.r_up, self.r_down)
        y = float(self.grid[x_idx] + self.portfolios[a_idx] @ z)
        s_next = project(y)
        reward = 1.0 - math.exp(-ALPHA * y)
        return s_next, reward, s_next >= self.m, y


# ---------------------------------------------------------------------------
# Validation of the assignment constraints
# ---------------------------------------------------------------------------
def portfolio_moments():
    """Analytic E[a.Z] and SD(a.Z) per portfolio (independent stocks)."""
    mu = P_UP * R_UP + (1.0 - P_UP) * R_DOWN
    var = P_UP * (1.0 - P_UP) * (R_UP - R_DOWN) ** 2
    return PORTFOLIOS @ mu, np.sqrt((PORTFOLIOS**2) @ var)


def high_path_all_up(model: Model, a_idx: int = 4):
    """Path from x0 when every stock goes up each week and portfolio a_idx is held."""
    x = model.x0_idx
    path = [STATE_NAMES[x]]
    prob = 1.0
    up_prob = float(np.prod(P_UP[PORTFOLIOS[a_idx] > 0]))
    while x < model.m:
        if not model.feasible[x, a_idx]:
            return path, 0.0, False
        y = model.G[x] + PORTFOLIOS[a_idx] @ R_UP
        x = project(y)
        prob *= up_prob
        path.append(STATE_NAMES[x])
    return path, prob, x == HIGH


def validate(model: Model, verbose: bool = True) -> list[dict]:
    """Check every constraint of the brief; print PASS/FAIL and assert all pass."""
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        if verbose:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))

    check("d >= 10", D >= 10, f"d = {D}")
    check("all r+ > 0", bool(np.all(R_UP > 0)))
    check("all r- in (-1, 0)", bool(np.all((R_DOWN > -1) & (R_DOWN < 0))))
    check("p pairwise distinct and in (0, 1)",
          len(set(P_UP.tolist())) == D and bool(np.all((P_UP > 0) & (P_UP < 1))))
    check("L < x0 < H", L < X0 < H, f"L={L:g}, x0={X0:g}, H={H:g}")
    check("x0 in G", bool(np.any(np.isclose(GRID, X0))))
    check("G subset of [L, H), g0 = L, strictly increasing",
          bool(GRID[0] == L and GRID[-1] < H and np.all(np.diff(GRID) > 0)),
          f"m = {M}, G = {{{GRID[0]:g}, ..., {GRID[-1]:g}}}")
    check("min b(a) <= L", bool(COSTS.min() <= L), f"min b = {COSTS.min():g}")
    check("no zero portfolio and all amounts nonnegative",
          bool(np.all(PORTFOLIOS >= 0) and np.all(COSTS > 0)))

    mean, sd = portfolio_moments()
    check("analytic moments match enumeration",
          bool(np.allclose(mean, model.outcome_prob @ model.gains)
               and np.allclose(sd**2, model.outcome_prob @ (model.gains - mean) ** 2)))
    feas0 = np.flatnonzero(model.feasible[model.x0_idx])
    pairs = [(PORTFOLIO_NAMES[a], PORTFOLIO_NAMES[b]) for a in feas0 for b in feas0
             if mean[a] > mean[b] and sd[a] > sd[b]]
    check("nontrivial menu at x0 (E and Var both larger)",
          ("P4", "P1") in pairs, "pairs (a, b): " + ", ".join(f"{a}>{b}" for a, b in pairs))

    # BFS on the graph of all feasible transitions.
    seen = {model.x0_idx}
    queue = deque([model.x0_idx])
    while queue:
        s = queue.popleft()
        if s >= model.m:
            continue
        for s2 in np.flatnonzero(model.P[s].sum(axis=0) > 0):
            if int(s2) not in seen:
                seen.add(int(s2))
                queue.append(int(s2))
    path, prob, ok = high_path_all_up(model, 4)
    check("High reachable from x0 (BFS)", HIGH in seen)
    check("High reachable via all-up weeks with P5", ok,
          " -> ".join(path) + f", probability {prob:.4g}")

    all_down = np.all(~model.outcome_up, axis=1)
    k_down = int(np.flatnonzero(all_down)[0])
    ok = True
    for x in range(model.m):
        for a in np.flatnonzero(model.feasible[x]):
            s = int(model.next_state[x, a, k_down])
            ok &= (s == LOW) or (s < x)
    check("all-down week strictly lowers the state (m all-down weeks force exit)", ok)

    row_sums = model.P.sum(axis=2)[model.feasible]
    check("each P[x, a, :] sums to 1 (tol 1e-12)",
          bool(np.max(np.abs(row_sums - 1.0)) <= 1e-12),
          f"max error = {np.max(np.abs(row_sums - 1.0)):.2e}")
    check("Y > 0 for every outcome, so rewards lie in (0, 1)",
          bool(np.all(model.Y[model.feasible] > 0)))
    check("number of feasible (x, a) pairs", True, str(int(model.feasible.sum())))

    assert all(c["passed"] for c in checks), "some validation checks failed"
    return checks


# ---------------------------------------------------------------------------
# Small I/O helpers shared by the task scripts
# ---------------------------------------------------------------------------
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def save_json(path: Path, obj) -> None:
    ensure_dirs()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(obj), f, indent=2)
        f.write("\n")


def save_csv(path: Path, header: list[str], rows: list[list]) -> None:
    ensure_dirs()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            w.writerow(row)


def setup_matplotlib():
    """Common figure style: font size 9, PDF without timestamps."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    return plt


PDF_METADATA = {"CreationDate": None, "Creator": None, "Producer": None}


# ---------------------------------------------------------------------------
# Script entry point: market summary
# ---------------------------------------------------------------------------
def main() -> None:
    from task2_policy_iteration import run_policy_iteration  # local import avoids a cycle

    model = build_model()
    mean, sd = portfolio_moments()
    stock_mu = P_UP * R_UP + (1 - P_UP) * R_DOWN
    stock_sd = np.sqrt(P_UP * (1 - P_UP)) * (R_UP - R_DOWN)

    print("Stocks (weekly):")
    print(f"  {'stock':>5} {'r+':>7} {'r-':>7} {'p':>6} {'E[Z]':>8} {'SD[Z]':>8}")
    stocks = []
    for i, s in enumerate(STOCK_NAMES):
        print(f"  {s:>5} {R_UP[i]:7.3f} {R_DOWN[i]:7.3f} {P_UP[i]:6.3f} {stock_mu[i]:8.5f} {stock_sd[i]:8.5f}")
        stocks.append({"stock": s, "r_up": R_UP[i], "r_down": R_DOWN[i], "p_up": P_UP[i],
                       "mean_return": stock_mu[i], "sd_return": stock_sd[i]})

    print("\nPortfolios (dollar gain a.Z per week):")
    print(f"  {'label':<32} {'b(a)':>5} {'E[a.Z]':>8} {'SD(a.Z)':>8} {'all-up':>8} {'all-down':>9}")
    ports = []
    for j in range(N_ACTIONS):
        up = float(PORTFOLIOS[j] @ R_UP)
        dn = float(PORTFOLIOS[j] @ R_DOWN)
        print(f"  {PORTFOLIO_LABELS[j]:<32} {COSTS[j]:5.0f} {mean[j]:8.4f} {sd[j]:8.4f} {up:8.3f} {dn:9.3f}")
        ports.append({"name": PORTFOLIO_NAMES[j], "label": PORTFOLIO_LABELS[j], "cost": COSTS[j],
                      "mean_gain": mean[j], "sd_gain": sd[j], "all_up_gain": up, "all_down_gain": dn})

    print("\nValidation:")
    checks = validate(model)

    pi_res = run_policy_iteration(model)
    pilot = pilot_episode_lengths(model, pi_res["final_policy"])
    print("\nEpisode-length pilot (exact, from x0):")
    for name, st in pilot.items():
        print(f"  {name:<15} E[tau] = {st['mean_tau_from_x0']:7.3f} weeks, "
              f"max over grid = {st['max_mean_tau_over_grid']:7.3f} (x = {st['argmax_wealth']:g})")

    path, prob, _ = high_path_all_up(model, 4)
    summary = {
        "stocks": stocks,
        "grid": {"L": L, "H": H, "step": STEP, "x0": X0, "m": M, "G": GRID},
        "alpha": ALPHA, "gamma": GAMMA, "alpha_x0": ALPHA * X0,
        "portfolios": ports,
        "feasible_pairs": int(model.feasible.sum()),
        "risk_return_pair_at_x0": {"a": "P4", "b": "P1",
                                   "mean": [mean[3], mean[0]], "sd": [sd[3], sd[0]]},
        "high_path_all_up_P5": {"path": path, "probability": prob},
        "validation": checks,
        "episode_length_pilot": pilot,
    }
    save_json(RES_DIR / "market_summary.json", summary)
    print(f"\nSaved {RES_DIR.relative_to(ROOT) / 'market_summary.json'}")


if __name__ == "__main__":
    main()
