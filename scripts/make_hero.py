"""Generate the hero chart shown in README.md.

Two panels that tell the package's story:
  (1) Sample size vs MDE: the classic power-calc curve every DS needs.
  (2) mSPRT Type-I error under H0 over peeks: the always-valid story,
      with the pre-fix formula (commit fde65dc^) overlaid to show why the fix mattered.

Run:  python scripts/make_hero.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiment_toolkit import msprt_pvalue, sample_size_for_mde

RNG = np.random.default_rng(7)
OUT = Path(__file__).resolve().parents[1] / "docs" / "hero.png"


def sample_size_curve(ax: plt.Axes) -> None:
    baseline = 0.10
    mdes_rel = np.linspace(0.01, 0.10, 50)
    sigma = float(np.sqrt(baseline * (1 - baseline)))
    n_per_arm = np.array(
        [sample_size_for_mde(mde=baseline * m, std_dev=sigma) for m in mdes_rel],
        dtype=float,
    )

    ax.plot(mdes_rel * 100, n_per_arm / 1000, lw=2.2, color="#1f77b4")
    ax.set_xlabel("Minimum detectable effect (% relative)")
    ax.set_ylabel("Sample size per arm (thousands)")
    ax.set_title("Power calculation\nα=0.05, power=0.80, p=10%")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, which="both")


def msprt_pvalue_prefix(
    delta_hat: float,
    sigma: float,
    n_per_arm: int,
    tau: float,
) -> float:
    """msprt_pvalue before the fix, verbatim from
    `git show fde65dc^:src/experiment_toolkit/sequential.py` (fixed in fde65dc).
    The exponent is delta_hat^2 / V instead of delta_hat^2 / (2V)."""
    sigma2 = sigma**2
    prior_scale = n_per_arm * tau**2 / 2
    shrinkage = prior_scale / (sigma2 + prior_scale)

    log_lambda = (
        0.5 * np.log(sigma2 / (sigma2 + prior_scale))
        + (n_per_arm * delta_hat**2) / (2 * sigma2) * shrinkage
    )
    # p = min(1, 1 / Lambda) => -log(p) = min(0, log(Lambda))
    p = float(min(1.0, np.exp(-log_lambda)))
    return p


def msprt_type1(ax: plt.Axes) -> None:
    n_max = 2000
    tau = 1.0
    alpha = 0.05
    ns = np.arange(1, n_max + 1)
    trials = 500

    def simulate(pvalue) -> np.ndarray:
        """Share of null trajectories rejected at or before each n, peeking at every n."""
        first_reject = np.full(trials, n_max + 1)
        for i in range(trials):
            diff = np.cumsum(RNG.normal(size=n_max)) / ns - np.cumsum(RNG.normal(size=n_max)) / ns
            for n in ns:
                if pvalue(float(diff[n - 1]), 1.0, int(n), tau) < alpha:
                    first_reject[i] = n
                    break
        return (first_reject[None, :] <= ns[:, None]).mean(axis=1)

    buggy = simulate(msprt_pvalue_prefix)
    fixed = simulate(msprt_pvalue)

    ax.plot(ns, buggy * 100, lw=2, color="#d62728",
            label=f"Pre-fix formula: {buggy[-1]:.1%} by n={n_max:,}")
    ax.plot(ns, fixed * 100, lw=2, color="#2ca02c",
            label=f"Shipped msprt_pvalue: {fixed[-1]:.1%} by n={n_max:,}")
    ax.axhline(alpha * 100, color="black", ls="--", lw=1, alpha=0.6, label=f"α = {alpha:.0%}")
    ax.set_xlabel("Sample size per arm (peeks)")
    ax.set_ylabel("Cumulative Type-I error (%)")
    ax.set_title(f"mSPRT always-valid control\nType-I under H0, peeking at every n ({trials} runs)")
    ax.legend(loc="center right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, max(buggy.max(), fixed.max(), alpha) * 100 * 1.15)

def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sample_size_curve(axes[0])
    msprt_type1(axes[1])
    fig.suptitle("experiment-toolkit: power calcs and always-valid sequential tests",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
