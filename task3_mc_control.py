"""Task 3: first-visit Monte Carlo control (exploring starts and on-policy epsilon-greedy).

Training uses sampled returns only (MarketEnv); the known law is used only to
evaluate frozen policies at checkpoints and to cross-check Table 2.

Outputs
  figures/exploration_sensitivity.pdf  optimality gap against training episodes
  results/checkpoints.csv              run, n, gap, v_pi_x0, greedy_at_x0
  results/table2.csv                   exit outcomes on fresh test episodes
  results/task3.json                   all settings and results
"""

from __future__ import annotations

import numpy as np

from market import (
    FIG_DIR, GAMMA, PDF_METADATA, PORTFOLIO_NAMES, RES_DIR, ROOT, L, H, MarketEnv,
    build_model, deterministic_policy_matrix, ensure_dirs, epsilon_greedy_matrix,
    evaluate_policy, exit_stats_exact, greedy_from_q, pilot_episode_lengths, save_csv,
    save_json, setup_matplotlib,
)
from task2_policy_iteration import run_policy_iteration

# ---------------------------------------------------------------------------
# Experiment settings (all seeds are fixed constants)
# ---------------------------------------------------------------------------
SEED_ES = 1
SEED_EPS_SMALL = 2
SEED_EPS_LARGE = 3
EPS_SMALL = 0.05
EPS_LARGE = 0.20
N_EPISODES = 50_000
CHECKPOINTS = [100, 1_000, 5_000, 20_000, 50_000]
N_TEST = 10_000
SEED_TEST_ES = 2026
SEED_TEST_EPS = 2027
TABLE2_EPS = EPS_SMALL

RUNS = [
    {"key": "es", "label": "Exploring starts (greedy)", "method": "es", "eps": None, "seed": SEED_ES},
    {"key": "eps_0.05", "label": r"$\varepsilon$-greedy, $\varepsilon$=0.05", "method": "eps",
     "eps": EPS_SMALL, "seed": SEED_EPS_SMALL},
    {"key": "eps_0.20", "label": r"$\varepsilon$-greedy, $\varepsilon$=0.20", "method": "eps",
     "eps": EPS_LARGE, "seed": SEED_EPS_LARGE},
]


def choose_eps_greedy(env: MarketEnv, x: int, greedy_a: int, eps: float, rng) -> int:
    """With prob. 1-eps take g(x); otherwise draw uniformly from A(x) (may return g(x))."""
    if rng.random() < eps:
        feas = env.feasible_actions[x]
        return int(feas[rng.integers(len(feas))])
    return int(greedy_a)


def run_mc_control(env: MarketEnv, model, method: str, eps: float | None, seed: int,
                   n_episodes: int, checkpoints: list[int]) -> dict:
    """First-visit MC control with sample-mean updates (Algorithms 4 and 5).

    ``model`` is used only to evaluate the frozen policy at checkpoints.
    """
    rng = np.random.default_rng(seed)
    m, n_a = env.m, env.n_actions
    q_hat = np.zeros((m, n_a))
    counts = np.zeros((m, n_a), dtype=np.int64)
    greedy = np.zeros(m, dtype=int)  # P1 everywhere: greedy action for q_hat = 0 under the tie rule
    es_pairs = [(x, int(a)) for x in range(m) for a in env.feasible_actions[x]]
    lengths = np.zeros(n_episodes, dtype=np.int64)
    ckpt = []
    cp_set = set(checkpoints)

    for n in range(1, n_episodes + 1):
        # ---- generate one episode with the current (frozen) policy ----
        if method == "es":
            x, a = es_pairs[int(rng.integers(len(es_pairs)))]
        else:
            x = env.x0_idx
            a = choose_eps_greedy(env, x, greedy[x], eps, rng)
        states, actions, rewards = [], [], []
        while True:
            x_next, reward, done, _ = env.step(x, a, rng)
            states.append(x)
            actions.append(a)
            rewards.append(reward)
            if done:
                break
            x = x_next
            a = int(greedy[x]) if method == "es" else choose_eps_greedy(env, x, greedy[x], eps, rng)
        tau = len(rewards)
        lengths[n - 1] = tau

        # ---- first-visit sample-mean update and policy improvement ----
        first_visit = {}
        for t in range(tau):
            first_visit.setdefault((states[t], actions[t]), t)
        G = 0.0
        for t in range(tau - 1, -1, -1):
            G = rewards[t] + GAMMA * G
            s, a_t = states[t], actions[t]
            if first_visit[(s, a_t)] == t:
                counts[s, a_t] += 1
                q_hat[s, a_t] += (G - q_hat[s, a_t]) / counts[s, a_t]
                greedy[s] = greedy_from_q(q_hat[s], env.feasible[s])

        # ---- checkpoint: evaluate the frozen policy exactly from x0 ----
        if n in cp_set:
            if method == "es":
                pi = deterministic_policy_matrix(model, greedy)
            else:
                pi = epsilon_greedy_matrix(model, greedy, eps)
            v = evaluate_policy(model, pi)
            ckpt.append({"n": n, "v_pi_x0": float(v[model.x0_idx]),
                         "greedy_at_x0": PORTFOLIO_NAMES[greedy[env.x0_idx]]})

    return {"q_hat": q_hat, "counts": counts, "greedy": greedy.copy(),
            "checkpoints": ckpt, "lengths": lengths}


def test_policy(env: MarketEnv, greedy, eps: float | None, seed: int, n_test: int) -> dict:
    """Run fresh episodes from x0 with a frozen policy (greedy, or eps-greedy if eps given)."""
    rng = np.random.default_rng(seed)
    low = high = 0
    taus = np.zeros(n_test, dtype=np.int64)
    first_action = np.zeros(env.n_actions, dtype=np.int64)
    action_use = np.zeros(env.n_actions, dtype=np.int64)
    for i in range(n_test):
        x = env.x0_idx
        t = 0
        while True:
            a = int(greedy[x]) if eps is None else choose_eps_greedy(env, x, greedy[x], eps, rng)
            if t == 0:
                first_action[a] += 1
            action_use[a] += 1
            x_next, _, done, y = env.step(x, a, rng)
            t += 1
            if done:
                break
            x = x_next
        taus[i] = t
        low += y < L
        high += y >= H
    return {
        "frac_low": low / n_test,
        "frac_high": high / n_test,
        "mean_tau": float(taus.mean()),
        "se_mean_tau": float(taus.std(ddof=1) / np.sqrt(n_test)),
        "max_tau": int(taus.max()),
        "first_action_at_x0": {PORTFOLIO_NAMES[a]: int(c) for a, c in enumerate(first_action)},
        "action_use_frequency": {PORTFOLIO_NAMES[a]: float(c / action_use.sum())
                                 for a, c in enumerate(action_use)},
    }


def main() -> None:
    ensure_dirs()
    model = build_model()  # known law: evaluation only
    env = MarketEnv()  # sampling environment: training and testing

    # Benchmark v*(x0) from converged policy iteration (Task 2).
    pi_res = run_policy_iteration(model)
    v_star = float(pi_res["final_v"][model.x0_idx])
    print(f"Benchmark v*(x0) from policy iteration = {v_star:.6f}")

    results = {}
    for run in RUNS:
        res = run_mc_control(env, model, run["method"], run["eps"], run["seed"],
                             N_EPISODES, CHECKPOINTS)
        for c in res["checkpoints"]:
            c["gap"] = v_star - c["v_pi_x0"]
        results[run["key"]] = res
        print(f"{run['key']:>9}: " + ", ".join(
            f"n={c['n']}: gap={c['gap']:.4f} ({c['greedy_at_x0']})" for c in res["checkpoints"])
            + f" | mean episode length {res['lengths'].mean():.2f}, max {res['lengths'].max()}")

    # Figure 3
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(6, 2.3))
    markers = ["o", "s", "^"]
    all_gaps = []
    for run, mk, col in zip(RUNS, markers, ["C0", "C1", "C2"]):
        cps = results[run["key"]]["checkpoints"]
        gaps = [c["gap"] for c in cps]
        all_gaps += gaps
        ax.plot([c["n"] for c in cps], gaps, marker=mk, ms=4.5, lw=1.3, color=col,
                label=run["label"])
    ax.set_xscale("log")
    if min(all_gaps) > 0:
        from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter

        lo, hi = min(all_gaps) / 1.4, max(all_gaps) * 1.4
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ticks = [t for t in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0] if lo <= t <= hi]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(bottom=0)
    ax.set_xticks(CHECKPOINTS)
    ax.set_xticklabels([f"{n:,}" for n in CHECKPOINTS])
    ax.set_xlabel("Training episodes $n$")
    ax.set_ylabel(r"Gap $v^*(x_0)-v_{\pi_n}(x_0)$")
    ax.grid(True, which="major", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exploration_sensitivity.pdf", metadata=PDF_METADATA)
    plt.close(fig)

    rows = []
    for run in RUNS:
        for c in results[run["key"]]["checkpoints"]:
            rows.append([run["key"], c["n"], repr(c["gap"]), repr(c["v_pi_x0"]), c["greedy_at_x0"]])
    save_csv(RES_DIR / "checkpoints.csv", ["run", "n", "gap", "v_pi_x0", "greedy_at_x0"], rows)

    # Table 2: fresh test episodes from x0
    es_greedy = results["es"]["greedy"]
    eps_key = f"eps_{TABLE2_EPS:.2f}"
    eps_greedy = results[eps_key]["greedy"]
    tests = {
        "es_greedy": test_policy(env, es_greedy, None, SEED_TEST_ES, N_TEST),
        eps_key: test_policy(env, eps_greedy, TABLE2_EPS, SEED_TEST_EPS, N_TEST),
    }
    exact = {
        "es_greedy": exit_stats_exact(model, deterministic_policy_matrix(model, es_greedy)),
        eps_key: exit_stats_exact(model, epsilon_greedy_matrix(model, eps_greedy, TABLE2_EPS)),
        "optimal_pi": exit_stats_exact(model, deterministic_policy_matrix(model, pi_res["final_policy"])),
    }
    exact = {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_all")} for k, v in exact.items()}
    labels = {"es_greedy": "Greedy after exploring starts",
              eps_key: f"epsilon-greedy (epsilon={TABLE2_EPS})"}
    t2_rows = []
    for k in ["es_greedy", eps_key]:
        t = tests[k]
        t2_rows.append([labels[k], repr(t["frac_low"]), repr(t["frac_high"]), repr(t["mean_tau"]),
                        repr(t["se_mean_tau"]), repr(exact[k]["p_low"]), repr(exact[k]["p_high"]),
                        repr(exact[k]["mean_tau"])])
    save_csv(RES_DIR / "table2.csv",
             ["policy", "frac_low", "frac_high", "mean_tau", "se_mean_tau",
              "exact_p_low", "exact_p_high", "exact_mean_tau"], t2_rows)

    pilot = pilot_episode_lengths(model, pi_res["final_policy"])
    save_json(RES_DIR / "task3.json", {
        "benchmark_v_star_x0": v_star,
        "benchmark_source": "converged policy iteration (Task 2), exact evaluation",
        "training_data": "sampled weekly returns from MarketEnv only; the known law is used only to evaluate frozen policies",
        "seeds": {"es": SEED_ES, "eps_0.05": SEED_EPS_SMALL, "eps_0.20": SEED_EPS_LARGE,
                  "test_es": SEED_TEST_ES, "test_eps": SEED_TEST_EPS},
        "epsilons": [EPS_SMALL, EPS_LARGE],
        "episodes_per_run": N_EPISODES,
        "checkpoints": CHECKPOINTS,
        "exploring_start_distribution": "uniform over all feasible (x, a) pairs with x in G, a in A(x)",
        "n_feasible_pairs": int(model.feasible.sum()),
        "initial_policies": {
            "es": "deterministic P1 at every state (greedy for q_hat = 0 under the tie rule)",
            "eps": "epsilon-greedy around greedy action P1 at every state",
        },
        "initial_q_hat": 0.0,
        "tie_rule": "argmax of q_hat over A(x); smallest portfolio index among ties",
        "update": "first-visit sample mean of discounted returns; policy improved at visited states after each episode",
        "checkpoint_evaluation": {"es": "greedy deterministic policy",
                                  "eps": "actual epsilon-greedy policy (exploration retained)"},
        "checkpoint_results": {run["key"]: results[run["key"]]["checkpoints"] for run in RUNS},
        "final_greedy_policies": {run["key"]: [PORTFOLIO_NAMES[a] for a in results[run["key"]]["greedy"]]
                                  for run in RUNS},
        "optimal_policy": [PORTFOLIO_NAMES[a] for a in pi_res["final_policy"]],
        "training_episode_lengths": {run["key"]: {"mean": float(results[run["key"]]["lengths"].mean()),
                                                  "max": int(results[run["key"]]["lengths"].max())}
                                     for run in RUNS},
        "pilot_exact_episode_lengths": pilot,
        "table2": {
            "n_test": N_TEST,
            "epsilon_policy_used": TABLE2_EPS,
            "simulated": tests,
            "exact_cross_check": exact,
        },
    })

    print("Figure 3 caption: " + "; ".join(
        f"{run['key']}: g(x0) = {results[run['key']]['checkpoints'][0]['greedy_at_x0']} at n={CHECKPOINTS[0]}, "
        f"{results[run['key']]['checkpoints'][-1]['greedy_at_x0']} at n={CHECKPOINTS[-1]}" for run in RUNS))
    print(f"Table 2 (N = {N_TEST} fresh episodes from x0):")
    for k in ["es_greedy", eps_key]:
        t, e = tests[k], exact[k]
        print(f"  {labels[k]:<32} low={t['frac_low']:.4f} high={t['frac_high']:.4f} "
              f"mean tau={t['mean_tau']:.2f} (SE {t['se_mean_tau']:.2f}) | exact low={e['p_low']:.4f} "
              f"high={e['p_high']:.4f} tau={e['mean_tau']:.2f}")
        print(f"    first action at x0: {t['first_action_at_x0']}; "
              f"usage: " + ", ".join(f"{a}={f:.3f}" for a, f in t['action_use_frequency'].items()))
    print(f"Saved {(FIG_DIR / 'exploration_sensitivity.pdf').relative_to(ROOT)}, "
          f"{(RES_DIR / 'checkpoints.csv').relative_to(ROOT)}, {(RES_DIR / 'table2.csv').relative_to(ROOT)}, "
          f"{(RES_DIR / 'task3.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
