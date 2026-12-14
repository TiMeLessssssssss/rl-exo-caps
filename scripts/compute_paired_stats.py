"""Compute paired bootstrap 95% CIs and standardized effect sizes (dz) for CAPS-SAC vs Vanilla SAC."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    with open(ROOT / "results" / "raw" / "outdoor_eval_per_seed.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(0)
    for suite, lvl in [("noise", 0.0), ("noise", 0.15), ("noise", 0.20), ("dropout", 0.30), ("delay", 2.0)]:
        for metric in ["mean_return", "mean_fluct"]:
            diffs = np.array([
                float(next(r for r in rows if r["suite"] == suite and float(r["level"]) == lvl and r["condition"] == "caps_light" and int(r["seed"]) == k)[metric])
                - float(next(r for r in rows if r["suite"] == suite and float(r["level"]) == lvl and r["condition"] == "baseline" and int(r["seed"]) == k)[metric])
                for k in range(5)
            ])
            boot = diffs[rng.integers(0, 5, (10_000, 5))].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            dz = diffs.mean() / (diffs.std(ddof=1) + 1e-12)
            print(f"{suite:<7} lvl={lvl:<4} {metric:<11}: diff={diffs.mean():8.2f}, 95%CI=[{lo:8.2f}, {hi:8.2f}], dz={dz:5.2f}")


if __name__ == "__main__":
    main()