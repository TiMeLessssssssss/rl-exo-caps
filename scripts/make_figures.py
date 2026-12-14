"""Generate publication-quality 3-way figures (PDF + PNG) and summary tables from raw results."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = [
    ("baseline", "Vanilla SAC", "Vanilla SAC"),
    ("dr_sac", "DR-SAC ($\\sigma=0.05$)", "DR-SAC (sigma=0.05)"),
    ("caps_light", "CAPS-SAC ($\\lambda=0.5$)", "CAPS-SAC (lambda=0.5)"),
]
COLOURS = {"baseline": "#0072B2", "dr_sac": "#009E73", "caps_light": "#D55E00"}
MARKERS = {"baseline": "o", "dr_sac": "^", "caps_light": "s"}


def bootstrap_ci(samples, rng, n_boot=10_000, level=0.95):
    samples = np.asarray(samples, dtype=float)
    idx = rng.integers(0, len(samples), size=(n_boot, len(samples)))
    means = samples[idx].mean(axis=1)
    return np.percentile(means, [50 * (1 - level), 50 * (1 + level)], axis=0)


def smooth(values, window):
    if window <= 1:
        return values
    padded = np.concatenate([np.full(window - 1, values[0]), values])
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def read_training_runs(raw_dir, allowed=("baseline", "dr_sac", "caps_light")):
    grouped = {k: [] for k in allowed}
    skipped = []
    for folder in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        meta_file = folder / "metadata.json"
        if not meta_file.exists():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("status") != "completed" or meta.get("name") not in grouped:
            skipped.append(f"{folder.name} ({meta.get('status')})")
            continue
        with open(folder / "progress.csv", newline="", encoding="utf-8") as f:
            grouped[meta["name"]].append((meta["seed"], list(csv.DictReader(f))))
    return grouped, skipped


def make_learning_curves(raw_dir, fig_dir, res_dir, rng):
    grouped, skipped = read_training_runs(raw_dir)
    metrics = [
        ("eval_return", "Evaluation return", 3, 1.0),
        ("eval_fluct", "Action fluctuation $\\|\\Delta a_t\\|_2$", 3, 1.0),
        ("eval_sm", "FFT smoothness $Sm \\cdot 10^3$", 3, 1000.0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), constrained_layout=True)
    summary_rows = []
    for cond_name, plot_label, plain_label in CONDITIONS:
        runs = sorted(grouped[cond_name], key=lambda x: x[0])
        c = COLOURS[cond_name]
        for ax, (col, ylabel, win, scale) in zip(axes, metrics):
            curves = []
            for _, rows in runs:
                xs = np.array([float(r["env_steps"]) / 1e5 for r in rows if r.get(col, "") != ""])
                ys = np.array([float(r[col]) * scale for r in rows if r.get(col, "") != ""])
                curves.append((xs, ys))
            length = min(len(cu[1]) for cu in curves)
            xs = curves[0][0][:length]
            ys_smooth = np.array([smooth(cu[1][:length], win) for cu in curves])
            ax.plot(xs, ys_smooth.mean(axis=0), color=c, lw=1.6, label=f"{plot_label} ($n={len(runs)}$)")
            lo, hi = bootstrap_ci(ys_smooth, rng)
            ax.fill_between(xs, lo, hi, color=c, alpha=0.20, lw=0)

            final_vals = np.array([cu[1][:length][-5:].mean() for cu in curves])
            f_lo, f_hi = bootstrap_ci(final_vals, rng)
            summary_rows.append({
                "condition": cond_name,
                "label": plain_label,
                "metric": col,
                "seeds": len(final_vals),
                "mean": final_vals.mean(),
                "sd": final_vals.std(ddof=1),
                "ci_low": f_lo,
                "ci_high": f_hi,
            })

    for ax, (_, ylabel, _, _) in zip(axes, metrics):
        ax.set_xlabel("Environment steps ($\\times 10^5$)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, lw=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.09))
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig1_learning_curves.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    with open(res_dir / "summary_training.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("=== Training Final Performance (mean of last 5 evals across n=5 seeds) ===")
    for s in summary_rows:
        print(f"  {s['label']:<24} {s['metric']:<12} mean={s['mean']:8.3f}  sd={s['sd']:7.3f}  95% CI=[{s['ci_low']:.3f}, {s['ci_high']:.3f}]")
    if skipped:
        print(f"  (Excluded non-cohort runs: {', '.join(skipped)})")


def make_outdoor_figures(raw_csv, fig_dir, res_dir, rng):
    with open(raw_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    noise_panels = [
        ("mean_return", "Episode return"),
        ("survival_rate", "Survival rate (%)"),
        ("mean_fluct", "Action fluctuation $\\|\\Delta a_t\\|_2$"),
        ("mean_sm_1e3", "FFT smoothness $Sm \\cdot 10^3$"),
    ]
    summary_outdoor = []
    for suite, levels in [
        ("noise", sorted({float(r["level"]) for r in rows if r["suite"] == "noise"})),
        ("dropout", sorted({float(r["level"]) for r in rows if r["suite"] == "dropout"})),
        ("delay", sorted({float(r["level"]) for r in rows if r["suite"] == "delay"})),
    ]:
        for cond_name, plot_label, plain_label in CONDITIONS:
            for lvl in levels:
                sub = [r for r in rows if r["suite"] == suite and r["condition"] == cond_name and float(r["level"]) == lvl]
                for col in ["mean_return", "mean_length", "survival_rate", "mean_fluct", "mean_sm_1e3", "mean_torque_sq"]:
                    vals = np.array([float(r[col]) * (100.0 if col == "survival_rate" else 1.0) for r in sub])
                    lo, hi = bootstrap_ci(vals, rng)
                    summary_outdoor.append({
                        "suite": suite, "level": lvl, "condition": cond_name, "label": plain_label,
                        "metric": col, "seeds": len(vals), "mean": vals.mean(), "sd": vals.std(ddof=1),
                        "ci_low": lo, "ci_high": hi,
                    })

    # Fig 2: Gaussian Noise sweep
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2), constrained_layout=True)
    axes_flat = axes.ravel()
    for ax, (col, ylabel) in zip(axes_flat, noise_panels):
        for cond_name, plot_label, _ in CONDITIONS:
            sub_s = [s for s in summary_outdoor if s["suite"] == "noise" and s["condition"] == cond_name and s["metric"] == col]
            xs = [s["level"] for s in sub_s]
            ys = [s["mean"] for s in sub_s]
            lo = [s["ci_low"] for s in sub_s]
            hi = [s["ci_high"] for s in sub_s]
            ax.plot(xs, ys, marker=MARKERS[cond_name], ms=4, lw=1.5, color=COLOURS[cond_name], label=plot_label)
            ax.fill_between(xs, lo, hi, color=COLOURS[cond_name], alpha=0.18, lw=0)
        ax.set_xlabel("Sensor noise std $\\sigma$")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, lw=0.5)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05))
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig2_outdoor_noise.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Dropout & Delay
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), constrained_layout=True)
    specs = [
        (axes[0, 0], "dropout", "mean_return", "Dropout probability $p$", "Episode return"),
        (axes[0, 1], "delay", "mean_return", "Observation delay $d$ (steps)", "Episode return"),
        (axes[1, 0], "dropout", "mean_sm_1e3", "Dropout probability $p$", "FFT smoothness $Sm \\cdot 10^3$"),
        (axes[1, 1], "delay", "mean_sm_1e3", "Observation delay $d$ (steps)", "FFT smoothness $Sm \\cdot 10^3$"),
    ]
    for ax, suite, col, xlabel, ylabel in specs:
        for cond_name, plot_label, _ in CONDITIONS:
            sub_s = [s for s in summary_outdoor if s["suite"] == suite and s["condition"] == cond_name and s["metric"] == col]
            xs = [s["level"] for s in sub_s]
            ys = [s["mean"] for s in sub_s]
            lo = [s["ci_low"] for s in sub_s]
            hi = [s["ci_high"] for s in sub_s]
            ax.plot(xs, ys, marker=MARKERS[cond_name], ms=4, lw=1.5, color=COLOURS[cond_name], label=plot_label)
            ax.fill_between(xs, lo, hi, color=COLOURS[cond_name], alpha=0.18, lw=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if suite == "delay":
            ax.set_xticks([0, 1, 2, 3])
        ax.grid(alpha=0.25, lw=0.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05))
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig3_dropout_delay.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    with open(res_dir / "summary_outdoor.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_outdoor[0].keys()))
        writer.writeheader()
        writer.writerows(summary_outdoor)

    print("\n=== Key Outdoor Stress-Test Results (n=5 seeds, 20 episodes/seed) ===")
    key_points = [("noise", 0.0), ("noise", 0.05), ("noise", 0.10), ("noise", 0.15), ("noise", 0.20), ("dropout", 0.30), ("delay", 2.0)]
    for suite, lvl in key_points:
        print(f"--- {suite} = {lvl} ---")
        for cond_name, _, plain_label in CONDITIONS:
            ret = next(s for s in summary_outdoor if s["suite"] == suite and s["level"] == lvl and s["condition"] == cond_name and s["metric"] == "mean_return")
            flu = next(s for s in summary_outdoor if s["suite"] == suite and s["level"] == lvl and s["condition"] == cond_name and s["metric"] == "mean_fluct")
            sm = next(s for s in summary_outdoor if s["suite"] == suite and s["level"] == lvl and s["condition"] == cond_name and s["metric"] == "mean_sm_1e3")
            surv = next(s for s in summary_outdoor if s["suite"] == suite and s["level"] == lvl and s["condition"] == cond_name and s["metric"] == "survival_rate")
            trq = next(s for s in summary_outdoor if s["suite"] == suite and s["level"] == lvl and s["condition"] == cond_name and s["metric"] == "mean_torque_sq")
            print(f"  {plain_label:<22} Ret={ret['mean']:6.1f} [{ret['ci_low']:6.1f},{ret['ci_high']:6.1f}] | "
                  f"Surv={surv['mean']:5.1f}% | Fluct={flu['mean']:.3f} | Sm*1e3={sm['mean']:5.2f} | Trq2={trq['mean']:.2f}")


def main():
    plt.rcParams.update({
        "font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 8.2,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    raw_dir = ROOT / "results" / "raw"
    fig_dir = ROOT / "figures"
    res_dir = ROOT / "results"
    fig_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    make_learning_curves(raw_dir, fig_dir, res_dir, rng)
    outdoor_csv = raw_dir / "outdoor_eval_per_seed.csv"
    if outdoor_csv.exists():
        make_outdoor_figures(outdoor_csv, fig_dir, res_dir, rng)
    print("\nAll 3-way figures written to figures/ (PDF + PNG) and summaries to results/.")


if __name__ == "__main__":
    main()