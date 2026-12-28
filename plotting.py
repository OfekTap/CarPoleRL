from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from config import ResultsParams

RESULTS_DIR = ResultsParams.RESULTS_DIR


def plot_rewards(episodes, mean, std, title: str, out_path: Path) -> Path:
    """Mean evaluation reward with a +/- 1 std envelope."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(episodes, mean, label="mean evaluation reward")
    ax.fill_between(episodes, mean - std, mean + std, alpha=0.3, label="+/- 1 std")
    ax.set_xlabel("training episode")
    ax.set_ylabel("evaluation reward (10 greedy episodes)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_saved(name: str, title: str) -> Path:
    """Plot the curve main.py saved as results/<name>.csv into results/<name>.png."""
    episodes, mean, std = np.loadtxt(RESULTS_DIR / f"{name}.csv", delimiter=",", skiprows=1, unpack=True)
    return plot_rewards(
        episodes, mean, std,
        title=title, out_path=RESULTS_DIR / f"{name}.png",
    )


if __name__ == "__main__":
    # One plot per domain version; skips any version that has not been run yet.
    for name, title in (("domain", "Domain 1"), ("domain2", "Domain 2")):
        if (RESULTS_DIR / f"{name}.csv").exists():
            print(f"saved {plot_saved(name, title)}")
        else:
            print(f"no results for {name} yet ({RESULTS_DIR / f'{name}.csv'})")
