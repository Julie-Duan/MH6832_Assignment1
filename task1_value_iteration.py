"""Task 1: synchronous value iteration under the known market law.

Outputs
  figures/value_iteration.pdf  v_k(x0) against sweep k
  results/task1.json           tolerance, sweeps, final values and greedy policy
"""

from __future__ import annotations

import numpy as np

from market import (
    FIG_DIR, GAMMA, PDF_METADATA, PORTFOLIO_LABELS, PORTFOLIO_NAMES, RES_DIR, ROOT,
    build_model, ensure_dirs, greedy_policy, portfolio_label, q_from_v, save_json,
    setup_matplotlib,
)

ETA = 1e-10  # stopping tolerance on max_x |v_{k+1}(x) - v_k(x)|


def run_value_iteration(model, eta: float = ETA, max_sweeps: int = 100_000) -> dict:
    """Synchronous value iteration from v_0 = 0 (terminal values fixed at 0)."""
    v = np.zeros(model.m)
    history = [float(v[model.x0_idx])]  # v_0(x0) = 0
    diffs = []
    for _ in range(max_sweeps):
        q = q_from_v(model, v)
        v_new = q.max(axis=1)
        diff = float(np.max(np.abs(v_new - v)))
        v = v_new
        history.append(float(v[model.x0_idx]))
        diffs.append(diff)
        if diff <= eta:
            break
    else:
        raise RuntimeError("value iteration did not converge")
    q = q_from_v(model, v)
    greedy = greedy_policy(model, q)
    return {
        "eta": eta,
        "sweeps": len(diffs),
        "v": v,
        "q": q,
        "greedy": greedy,
        "history_x0": np.array(history),
        "diffs": np.array(diffs),
        "error_bound": GAMMA * eta / (1.0 - GAMMA),
    }


def main() -> None:
    ensure_dirs()
    model = build_model()
    res = run_value_iteration(model, ETA)
    x0 = model.x0_idx
    a0 = int(res["greedy"][x0])

    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(6, 2.3))
    k = np.arange(len(res["history_x0"]))
    ax.plot(k, res["history_x0"], color="C0", lw=1.4, label=r"$v_k(x_0)$")
    ax.axhline(res["v"][x0], color="k", ls="--", lw=0.9,
               label=f"final value {res['v'][x0]:.6f}")
    ax.set_xlabel("Sweep $k$")
    ax.set_ylabel(r"$v_k(x_0)$")
    ax.set_xlim(0, k[-1])
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "value_iteration.pdf", metadata=PDF_METADATA)
    plt.close(fig)

    save_json(RES_DIR / "task1.json", {
        "eta": ETA,
        "gamma": GAMMA,
        "initial_values": "v_0 = 0 on G; terminal values fixed at 0",
        "update": "synchronous sweeps over all grid points",
        "sweeps": res["sweeps"],
        "final_v_x0": float(res["v"][x0]),
        "greedy_at_x0": {"name": PORTFOLIO_NAMES[a0], "label": PORTFOLIO_LABELS[a0]},
        "error_bound_gamma_eta_over_1_minus_gamma": res["error_bound"],
        "tie_rule": "argmax with the smallest portfolio index among exact ties",
        "wealth": model.G,
        "v": res["v"],
        "greedy_policy": [PORTFOLIO_NAMES[a] for a in res["greedy"]],
        "v_k_x0": res["history_x0"],
    })

    print("Greedy policy: " + ", ".join(
        f"{g:g}:{PORTFOLIO_NAMES[a]}" for g, a in zip(model.G, res["greedy"])))
    print(f"Saved {(FIG_DIR / 'value_iteration.pdf').relative_to(ROOT)} and "
          f"{(RES_DIR / 'task1.json').relative_to(ROOT)}")
    print(f"Final v(x0)={res['v'][x0]:.6f}, greedy portfolio at x0 = {portfolio_label(a0)}, "
          f"eta={ETA:g}, K={res['sweeps']} sweeps")


if __name__ == "__main__":
    main()
