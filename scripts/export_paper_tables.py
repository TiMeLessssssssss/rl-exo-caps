"""Export exact runtime stats from metadata.json and LaTeX tables from summary CSVs."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    raw_dir = ROOT / "results" / "raw"
    by_cond = {}
    sample_meta = None
    for folder in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        mf = folder / "metadata.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text(encoding="utf-8"))
        if m.get("status") != "completed":
            continue
        sample_meta = m
        by_cond.setdefault(m["name"], []).append(m.get("wall_clock_seconds", 0.0))

    print("=== Hardware & Software Versions ===")
    if sample_meta:
        print("Hardware:", sample_meta.get("hardware"))
        print("Versions:", sample_meta.get("versions"))
    print("\n=== Wall-Clock Compute Time ===")
    total_sec = 0.0
    for name, secs in sorted(by_cond.items()):
        total_sec += sum(secs)
        print(f"  {name:<12} n={len(secs)}  mean={np.mean(secs):.1f}s ({np.mean(secs)/60:.1f} min)  total={sum(secs)/3600:.2f} h")
    print(f"  ALL COMPLETED RUNS TOTAL: {total_sec/3600:.2f} hours")

    # Table I: Training summary
    with open(ROOT / "results" / "summary_training.csv", newline="", encoding="utf-8") as f:
        t_rows = list(csv.DictReader(f))
    t1 = ["\\begin{tabular}{llrrr}", "\\toprule", "Method & Metric & Mean & SD & 95\\% CI \\\\", "\\midrule"]
    metric_map = {"eval_return": "Return", "eval_fluct": "Fluctuation $\\|\\Delta a_t\\|_2$", "eval_sm": "FFT $Sm\\,(\\cdot 10^3)$"}
    for cond in ["baseline", "dr_sac", "caps_light"]:
        sub = [r for r in t_rows if r["condition"] == cond]
        for i, r in enumerate(sub):
            lbl = r["label"].replace("sigma=0.05", "$\\sigma=0.05$").replace("lambda=0.5", "$\\lambda=0.5$") if i == 0 else ""
            scale = 1.0
            fmt = ".1f" if r["metric"] == "eval_return" else ".3f"
            m, sd, lo, hi = float(r["mean"]) * scale, float(r["sd"]) * scale, float(r["ci_low"]) * scale, float(r["ci_high"]) * scale
            t1.append(f"{lbl} & {metric_map[r['metric']]} & ${m:{fmt}}$ & ${sd:{fmt}}$ & $[{lo:{fmt}}, {hi:{fmt}}]$ \\\\")
        if cond != "caps_light":
            t1.append("\\midrule")
    t1 += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "results" / "table1_training.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # Table II: Key outdoor conditions
    with open(ROOT / "results" / "summary_outdoor.csv", newline="", encoding="utf-8") as f:
        o_rows = list(csv.DictReader(f))
    key_conds = [("noise", 0.0, "Clean"), ("noise", 0.10, "Noise $\\sigma=0.10$"), ("noise", 0.15, "Noise $\\sigma=0.15$"),("noise", 0.20, "Noise $\\sigma=0.20$"),
                 ("dropout", 0.30, "Dropout $p=0.30$"), ("delay", 2.0, "Delay $d=2$")]
    t2 = ["\\begin{tabular}{llrrrr}", "\\toprule", "Scenario & Method & Return [95\\% CI] & Surv. (\\%) & $\\|\\Delta a_t\\|_2$ & $Sm \cdot 10^3$ \\\\", "\\midrule"]
    for suite, lvl, sname in key_conds:
        for i, cond in enumerate(["baseline", "dr_sac", "caps_light"]):
            def get_m(mname):
                return next(r for r in o_rows if r["suite"] == suite and float(r["level"]) == lvl and r["condition"] == cond and r["metric"] == mname)
            ret, surv, flu, sm = get_m("mean_return"), get_m("survival_rate"), get_m("mean_fluct"), get_m("mean_sm_1e3")
            sc = sname if i == 0 else ""
            mlbl = ret["label"].replace(" (sigma=0.05)", "").replace(" (lambda=0.5)", "")
            t2.append(f"{sc} & {mlbl} & ${float(ret['mean']):.0f}\\,[{float(ret['ci_low']):.0f},{float(ret['ci_high']):.0f}]$ & "
                      f"${float(surv['mean']):.0f}$ & ${float(flu['mean']):.3f}$ & ${float(sm['mean']):.2f}$ \\\\")
        if (suite, lvl) != ("delay", 2.0):
            t2.append("\\midrule")
    t2 += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "results" / "table2_outdoor.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")
    print("\nWrote results/table1_training.tex and results/table2_outdoor.tex")


if __name__ == "__main__":
    main()