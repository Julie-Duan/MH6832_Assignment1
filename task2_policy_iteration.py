"""Task 2: policy iteration with exact policy evaluation.

Outputs
  figures/policy_iteration.pdf  v_{pi_j}(x0) against policy round j
  results/table1.csv            portfolios at selected wealth levels
  results/table1_full.csv       same for every grid point
  results/task2.json            settings, values per round and comparison with Task 1
"""

from __future__ import annotations

import numpy as np

from market import (
    FIG_DIR, GAMMA, PDF_METADATA, PORTFOLIO_NAMES, RES_DIR, ROOT, TIE_TOL, build_model,
    deterministic_policy_matrix, ensure_dirs, evaluate_policy, greedy_from_q, q_from_v,
    save_csv, save_json, setup_matplotlib,
)
from task1_value_iteration import ETA, run_value_iteration

TABLE1_WEALTH = [20, 30, 40, 50, 56]
TIE_REPORT_TOL = 1e-8  # q-value gaps below this are reported as ties


def initial_policy(model) -> np.ndarray:
    """Most expensive feasible portfolio; smallest index among equal costs."""
    pol = np.zeros(model.m, dtype=int)
    for x in range(model.m):
        feas = np.flatnonzero(model.feasible[x])
        costs = model.cost[feas]
        pol[x] = int(feas[np.flatnonzero(costs == costs.max())[0]])
    return pol


def run_policy_iteration(model, tol: float = TIE_TOL, max_rounds: int = 1000) -> dict:
    """Exact policy iteration; the current action is kept unless improved by > tol."""
    pol = initial_policy(model)
    policies, values, v_x0 = [], [], []
    for _ in range(max_rounds):
        v = evaluate_policy(model, deterministic_policy_matrix(model, pol))
        policies.append(pol.copy())
        values.append(v)
        v_x0.append(float(v[model.x0_idx]))
        q = q_from_v(model, v)
        new = np.array([greedy_from_q(q[x], model.feasible[x], current=pol[x], tol=tol)
                        for x in range(model.m)])
        if np.array_equal(new, pol):
            break
        pol = new
    else:
        raise RuntimeError("policy iteration did not converge")
    return {
        "policies": policies,
        "values": values,
        "v_x0": np.array(v_x0),
        "final_v": values[-1],
        "final_policy": policies[-1],
        "final_q": q_from_v(model, values[-1]),
        "rounds": len(policies),
    }


def main() -> None:
    ensure_dirs()
    model = build_model()
    res = run_policy_iteration(model)
    vi = run_value_iteration(model, ETA)
    x0 = model.x0_idx

    max_diff = float(np.max(np.abs(vi["v"] - res["final_v"])))
    bound = GAMMA * ETA / (1 - GAMMA)
    differing = []
    for x in np.flatnonzero(vi["greedy"] != res["final_policy"]):
        a_vi, a_pi = int(vi["greedy"][x]), int(res["final_policy"][x])
        gap = float(res["final_q"][x, a_vi] - res["final_q"][x, a_pi])
        differing.append({"wealth": float(model.G[x]), "vi_action": PORTFOLIO_NAMES[a_vi],
                          "pi_action": PORTFOLIO_NAMES[a_pi], "q_gap": gap,
                          "tie": abs(gap) < TIE_REPORT_TOL})

    # Figure 2
    plt = setup_matplotlib()
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(figsize=(6, 2.3))
    j = np.arange(res["rounds"])
    ax.plot(j, res["v_x0"], "o-", color="C1", lw=1.4, ms=5, label=r"$v_{\pi_j}(x_0)$")
    ax.axhline(vi["v"][x0], color="k", ls="--", lw=0.9,
               label=f"value iteration {vi['v'][x0]:.6f}")
    for jj, val in zip(j, res["v_x0"]):
        ax.annotate(f"{val:.5f}", (jj, val), textcoords="offset points", xytext=(6, -10),
                    fontsize=8)
    ax.set_xlabel("Policy round $j$")
    ax.set_ylabel(r"$v_{\pi_j}(x_0)$")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(-0.2, res["rounds"] - 0.6)
    span = max(vi["v"][x0] - res["v_x0"].min(), 1e-6)
    ax.set_ylim(res["v_x0"].min() - 0.25 * span, vi["v"][x0] + 0.1 * span)
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "policy_iteration.pdf", metadata=PDF_METADATA)
    plt.close(fig)

    # Table 1
    pols = res["policies"]
    after_first = pols[1] if len(pols) > 1 else pols[0]
    header = ["wealth", "initial", "after_first_improvement", "final"]

    def row(x):
        return [f"{model.G[x]:g}", PORTFOLIO_NAMES[pols[0][x]],
                PORTFOLIO_NAMES[after_first[x]], PORTFOLIO_NAMES[pols[-1][x]]]

    sel = [int(np.flatnonzero(np.isclose(model.G, w))[0]) for w in TABLE1_WEALTH]
    save_csv(RES_DIR / "table1.csv", header, [row(x) for x in sel])
    save_csv(RES_DIR / "table1_full.csv", header, [row(x) for x in range(model.m)])

    save_json(RES_DIR / "task2.json", {
        "initial_policy": "most expensive feasible portfolio (largest b(a); smallest index among equal costs)",
        "evaluation_method": "exact linear solve",
        "tie_tolerance": TIE_TOL,
        "improvement_rule": "switch only if max_a q(x,a) > q(x,pi(x)) + tol; argmax takes the smallest index",
        "rounds": res["rounds"],
        "v_x0_per_round": res["v_x0"],
        "final_v_x0": float(res["final_v"][x0]),
        "policies_per_round": [[PORTFOLIO_NAMES[a] for a in p] for p in pols],
        "wealth": model.G,
        "final_v": res["final_v"],
        "vi_eta": ETA,
        "vi_sweeps": vi["sweeps"],
        "max_abs_diff_vi_pi": max_diff,
        "vi_error_bound_gamma_eta_over_1_minus_gamma": bound,
        "within_bound": max_diff <= bound,
        "differing_actions_vi_vs_pi": differing,
    })

    print("v(x0) per round: " + " -> ".join(f"{v:.6f}" for v in res["v_x0"]))
    print("Table 1:")
    print("  " + ", ".join(header))
    for x in sel:
        print("  " + ", ".join(row(x)))
    print(f"max_x |v_VI(x) - v_PI(x)| = {max_diff:.3e} <= gamma*eta/(1-gamma) = {bound:.1e}: "
          f"{max_diff <= bound}")
    if differing:
        for d in differing:
            print(f"  x={d['wealth']:g}: VI {d['vi_action']} vs PI {d['pi_action']}, "
                  f"q gap {d['q_gap']:.3e}{' (tie)' if d['tie'] else ''}")
    else:
        print("Differing actions between VI greedy and PI final policy: none")
    print(f"Saved {(FIG_DIR / 'policy_iteration.pdf').relative_to(ROOT)}, "
          f"{(RES_DIR / 'table1.csv').relative_to(ROOT)}, "
          f"{(RES_DIR / 'table1_full.csv').relative_to(ROOT)}, "
          f"{(RES_DIR / 'task2.json').relative_to(ROOT)}")
    print(f"Policy iteration: {res['rounds']} policies (j = 0..{res['rounds'] - 1}), "
          f"final v*(x0)={res['final_v'][x0]:.6f}")


if __name__ == "__main__":
    main()
