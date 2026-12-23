"""Generate all 4 quantitative figures directly from compact verified JSONs in results/."""
import json
import os
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures_out")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#CBD5E1",
    "grid.linewidth": 0.5,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.edgecolor": "#CBD5E1",
    "legend.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

TEAL = "#0F766E"
TEAL_LIGHT = "#14B8A6"
SLATE = "#334155"
INDIGO = "#1E3A5F"
AMBER = "#D97706"
CORAL = "#DC2626"
PURPLE = "#6D28D9"
GRAY = "#64748B"


def fig_kernel_cost():
    with open(os.path.join(RES, "stage2_fa3_kernel_bench.json")) as f:
        b = json.load(f)["bench"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.2))
    colors = {"512": "#94A3B8", "1024": "#0D9488", "2048": INDIGO, "3072": CORAL}
    for ctx in ["512", "1024", "2048", "3072"]:
        d = b["single_loop_ms"][ctx]
        xs = sorted(int(k) for k in d.keys())
        ys = [d[str(x)] for x in xs]
        ax1.plot(xs, ys, marker="o", markersize=3.8, lw=1.8, color=colors[ctx], label=f"ctx={ctx}")
    ax1.set_title("(a) Single-Loop FA3 Paged Graph Cost")
    ax1.set_xlabel("Active Subset Batch Size (M)")
    ax1.set_ylabel("Latency / Loop (ms)")
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8)

    mcolors = {"32": "#64748B", "48": AMBER, "64": TEAL}
    for B in ["32", "48", "64"]:
        d = b["mixed_step_ms"][B]
        xs = sorted(int(k) for k in d.keys())
        ys = [d[str(x)] for x in xs]
        ax2.plot(xs, ys, marker="s", markersize=4.0, lw=2.0, color=mcolors[B], label=f"B={B}")
    y0, y1 = b["mixed_step_ms"]["64"]["0"], b["mixed_step_ms"]["64"]["1"]
    ax2.annotate(
        f"+{y1-y0:.2f} ms cliff\n(M=0 → M=1)",
        xy=(1, y1), xytext=(11, 14.0),
        fontsize=8, color=CORAL, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )
    ax2.set_title("(b) Mixed-Depth Step Cost (ctx=2048)")
    ax2.set_xlabel("Rows Remaining at Depth 3 (M)")
    ax2.set_ylabel("Total Step Latency (ms)")
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(OUT, "fig_kernel_cost.png"))
    fig.savefig(os.path.join(OUT, "fig_kernel_cost.pdf"))
    plt.close(fig)


def fig_serving_v2():
    with open(os.path.join(RES, "serving_v2_fair_r20_s0_metrics.json")) as f:
        runs = {r["arm"]: r for r in json.load(f)["runs"]}

    order = [
        ("recompute_d3", "Recompute\ndepth 3", "#64748B"),
        ("queue_d3", "Queue\ndepth 3", "#475569"),
        ("adm_mixloop", "Admission\nonly", PURPLE),
        ("swap_grace", "Swap\nto host", AMBER),
        ("static_d2", "Static\ndepth 2", INDIGO),
        ("ours_demote_oldest", "ShedLoop\noldest", TEAL),
        ("ours_demote_rand", "ShedLoop\nrandom", TEAL_LIGHT),
    ]
    labels = [o[1] for o in order]
    cols = [o[2] for o in order]
    okgp = [runs[o[0]]["slos"]["tt2.0_tp35_g2.0"]["correct_goodput_rps"] for o in order]
    accs = [runs[o[0]]["acc"] for o in order]
    gaps = [runs[o[0]]["max_gap_p99_s"] for o in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.4))
    xs = np.arange(len(order))

    bars1 = ax1.bar(xs, okgp, color=cols, width=0.68, edgecolor="#1E293B", linewidth=0.5)
    for rect, acc, gp in zip(bars1, accs, okgp):
        ax1.text(rect.get_x() + rect.get_width() / 2, gp + 0.014, f"{gp:.2f}\n({acc:.0f}%)",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 0.78)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("Correct Goodput (ok req/s)")
    ax1.set_title("(a) Correct Goodput and Live Accuracy")
    ax1.grid(True, axis="y", alpha=0.6)

    bars2 = ax2.bar(xs, gaps, color=cols, width=0.68, edgecolor="#1E293B", linewidth=0.5)
    ax2.set_yscale("log")
    ax2.set_ylim(0.1, 280)
    for rect, g in zip(bars2, gaps):
        lbl = f"{g:.2f}s" if g < 1 else f"{g:.0f}s"
        ax2.text(rect.get_x() + rect.get_width() / 2, g * 1.18, lbl,
                 ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1E293B")
    ax2.axhline(2.0, color=CORAL, ls=":", lw=1.2, label="2 s stall-gap limit")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylabel("p99 Stall Gap (s, log scale)")
    ax2.set_title("(b) Worst-Case Inter-Token Stall Gap")
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.grid(True, axis="y", alpha=0.6)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(OUT, "fig_serving_v2.png"))
    fig.savefig(os.path.join(OUT, "fig_serving_v2.pdf"))
    plt.close(fig)


def fig_length_inflation():
    with open(os.path.join(RES, "cap8192_n300_summary.json")) as f:
        c8 = json.load(f)
    with open(os.path.join(RES, "t0_sweep_ouro14b_n500_metrics.json")) as f:
        t0_fa = json.load(f)["arms"]
    with open(os.path.join(RES, "demote_math500_n500_cap4096_metrics.json")) as f:
        t0_eff = json.load(f)["arms"]
    with open(os.path.join(RES, "gate_ouro26b_n500_metrics.json")) as f:
        g26 = json.load(f)["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.3))

    cats = ["Naive\nPer-Token", "Actual Total\nLoop Work", "Actual KV\nSlot-Steps"]
    vals = [c8["naive_per_token_saving_pct"], c8["actual_work_saving_pct"], c8["actual_kv_slot_step_saving_pct"]]
    evap = [0, 33.33 - c8["actual_work_saving_pct"], 33.33 - c8["actual_kv_slot_step_saving_pct"]]
    xs = np.arange(3)
    ax1.bar(xs, vals, width=0.56, color=[SLATE, TEAL, INDIGO], edgecolor="#1E293B", lw=0.6, label="Realized saving")
    ax1.bar(xs, evap, bottom=vals, width=0.56, color="#FCA5A5", edgecolor=CORAL, lw=0.8, hatch="//", label="Evaporated (1.20× length)")
    for i, (v, e) in enumerate(zip(vals, evap)):
        ax1.text(i, v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)
        if e > 0.5:
            ax1.text(i, v + e + 1.0, f"−{e:.1f} pp\nlost", ha="center", va="bottom", color=CORAL, fontweight="bold", fontsize=7.5)
    ax1.set_ylim(0, 48)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(cats, fontsize=8.8)
    ax1.set_ylabel("Savings vs Depth 3 (%)")
    ax1.set_title("(a) Depth 3→2 Savings Evaporation (cap=8192, n=300)")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.3)
    ax1.grid(True, axis="y", alpha=0.6)

    t_pos = [0, 1, 2, 3, 4, 5]
    t_lbl = ["d=2", "t₀=128", "t₀=256", "t₀=512", "t₀=1024", "d=3"]
    fa_acc = [
        t0_fa["adm_d2"]["acc"], t0_fa["dem_3to2_128"]["acc"], t0_fa["dem_3to2_256"]["acc"],
        t0_fa["dem_3to2_512"]["acc"], t0_fa["dem_3to2_1024"]["acc"], t0_fa["adm_d3"]["acc"],
    ]
    ax2.plot(t_pos, fa_acc, marker="o", lw=2.0, color=TEAL, label="Ouro-1.4B (FA3, n=500)")
    ax2.plot([0, 3, 5], [t0_eff["adm_d2"]["acc"], t0_eff["dem_3to2_512"]["acc"], t0_eff["adm_d3"]["acc"]],
             marker="s", ls="--", lw=1.6, color=INDIGO, label="Ouro-1.4B (EffAttn exact)")
    ax2.plot([0, 3, 5], [g26["adm_d2"]["acc"], g26["dem_3to2_512"]["acc"], g26["adm_d3"]["acc"]],
             marker="^", ls=":", lw=1.8, color=AMBER, label="Ouro-2.6B (FA3, n=500)")
    ax2.set_xticks(t_pos)
    ax2.set_xticklabels(t_lbl, fontsize=8.0)
    ax2.set_ylim(55, 71.5)
    ax2.set_ylabel("MATH-500 Accuracy (%)")
    ax2.set_title("(b) Demotion Step t₀ Sweep (cap=4096)")
    ax2.legend(loc="lower right", fontsize=7.4)
    ax2.grid(True, alpha=0.6)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(OUT, "fig_length_inflation.png"))
    fig.savefig(os.path.join(OUT, "fig_length_inflation.pdf"))
    plt.close(fig)


def fig_burstgpt_pregate():
    with open(os.path.join(RES, "stage0_cpu_pregate.json")) as f:
        d = json.load(f)

    def mean_h(agg, key, field):
        return statistics.mean(r[field] for r in agg[key][1:])

    agg = d["0.7"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.3))

    adm_ks = [f"adm_mixloop@{ah}" for ah in ["0.3", "0.4", "0.5", "0.6", "0.72"]]
    adm_x = [mean_h(agg, k, "slo_pct") for k in adm_ks]
    adm_y = [mean_h(agg, k, "acc") for k in adm_ks]
    ax1.plot(adm_x, adm_y, marker="o", lw=1.8, color=PURPLE, label="Admission-only threshold sweep")
    for k, x, y in zip(adm_ks, adm_x, adm_y):
        tag = k.split("@")[1]
        offs = {"0.3": (4, -10), "0.4": (-14, -11), "0.5": (-2, 6), "0.6": (-12, -11), "0.72": (4, 6)}[tag]
        ax1.annotate(tag, (x, y), xytext=offs, textcoords="offset points", fontsize=6.7, color=PURPLE)

    pts = [
        ("static_d2", "Static depth 2", INDIGO, "s", (-58, 7)),
        ("ours_demote_oldest", "ShedLoop", TEAL, "*", (6, 5)),
        ("swap_grace", "Swap to host", AMBER, "D", (6, -3)),
        ("recompute_d3", "Recompute", GRAY, "v", (-16, 7)),
        ("preempt_readmit_d2", "Preempt\nto d=2", "#0284C7", "^", (-14, -22)),
        ("reject_d3", "Reject\n(drops 23%)", CORAL, "X", (-42, 6)),
    ]
    for key, lbl, col, mk, offs in pts:
        x, y = mean_h(agg, key, "slo_pct"), mean_h(agg, key, "acc")
        sz = 120 if mk == "*" else 48
        ax1.scatter([x], [y], color=col, marker=mk, s=sz, zorder=5, edgecolor="#1E293B", linewidth=0.4)
        ax1.annotate(lbl, (x, y), xytext=offs, textcoords="offset points", fontsize=7.0,
                     color=col, fontweight="bold" if key == "ours_demote_oldest" else "normal")
    ax1.set_xlabel("SLO Attainment (%)")
    ax1.set_ylabel("Effective Accuracy (%)")
    ax1.set_title("(a) BurstGPT Pareto Frontier at 0.70 req/s")
    ax1.set_xlim(46, 97)
    ax1.set_ylim(47, 70.0)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower left", fontsize=7.2)

    rates = ["0.55", "0.7", "0.9"]
    rx = [0.55, 0.70, 0.90]
    series = [
        ("swap_grace", "Swap to host", AMBER, "D", "-"),
        ("recompute_d3", "Recompute", GRAY, "v", "--"),
        ("adm_mixloop@0.3", "Admission-only (0.30)", PURPLE, "o", "-"),
        ("ours_demote_oldest", "ShedLoop (oldest)", TEAL, "*", "-"),
        ("static_d2", "Static depth 2", INDIGO, "s", ":"),
    ]
    for key, lbl, col, mk, ls in series:
        ys = [mean_h(d[r], key, "gap99_s") for r in rates]
        ax2.plot(rx, ys, marker=mk, ls=ls, lw=1.9, markersize=6 if mk == "*" else 4.5, color=col, label=lbl)
    ax2.set_xticks(rx)
    ax2.set_xticklabels(["0.55 rps", "0.70 rps", "0.90 rps"])
    ax2.set_ylabel("Max Stall Gap p99 (s)")
    ax2.set_xlabel("Global Mean Arrival Rate (BurstGPT)")
    ax2.set_title("(b) Tail Stall Gap vs Tuned Admission")
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper left", fontsize=7.2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(OUT, "fig_burstgpt_pregate.png"))
    fig.savefig(os.path.join(OUT, "fig_burstgpt_pregate.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig_kernel_cost()
    fig_serving_v2()
    fig_length_inflation()
    fig_burstgpt_pregate()
    print("Generated all 4 quantitative figures in", OUT)
