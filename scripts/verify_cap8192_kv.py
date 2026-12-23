"""Reproducibly compute exact cap=8192 n=300 stats (McNemar, work, integrated KV slot-steps)."""
import json, math, os, statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

with open(os.path.join(RES, "cap8192_ouro14b_n300_metrics.json")) as f:
    c8 = json.load(f)

a3, a2 = c8["arms"]["adm_d3"], c8["arms"]["adm_d2"]
ok3 = [r["ok"] for r in a3["rows"]]
ok2 = [r["ok"] for r in a2["rows"]]
oa = sum(x and not y for x, y in zip(ok3, ok2))
ob = sum(not x and y for x, y in zip(ok3, ok2))
n = oa + ob
p_mc = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(oa, ob) + 1)) * 0.5**n)

mean3 = statistics.mean(r["len"] for r in a3["rows"])
mean2 = statistics.mean(r["len"] for r in a2["rows"])
nc3 = [r["len"] for r in a3["rows"] if not r["hit_cap"]]
nc2 = [r["len"] for r in a2["rows"] if not r["hit_cap"]]

kv3 = sum(3 * (r["len"] * r["prompt_len"] + r["len"] * (r["len"] + 1) / 2) for r in a3["rows"])
kv2 = sum(2 * (r["len"] * r["prompt_len"] + r["len"] * (r["len"] + 1) / 2) for r in a2["rows"])

summary = {
    "source": "cap8192_ouro14b_n300_metrics.json",
    "n": 300,
    "cap": 8192,
    "adm_d3": {
        "acc": a3["acc"], "correct": a3["correct"], "nc_acc": a3["non_cap_acc"],
        "cap_pct": a3["cap_pct"], "median_total_len": a3["median_total_len"],
        "mean_gen_len": round(mean3, 2), "non_cap_mean_gen_len": round(statistics.mean(nc3), 2),
        "total_work_M": a3["total_work_M"], "work_per_correct": a3["work_per_correct"],
        "kv_slot_steps_B": round(kv3 / 1e9, 4),
    },
    "adm_d2": {
        "acc": a2["acc"], "correct": a2["correct"], "nc_acc": a2["non_cap_acc"],
        "cap_pct": a2["cap_pct"], "median_total_len": a2["median_total_len"],
        "mean_gen_len": round(mean2, 2), "non_cap_mean_gen_len": round(statistics.mean(nc2), 2),
        "total_work_M": a2["total_work_M"], "work_per_correct": a2["work_per_correct"],
        "kv_slot_steps_B": round(kv2 / 1e9, 4),
    },
    "mcnemar_d3_vs_d2": {"only_d3": oa, "only_d2": ob, "exact_p": p_mc},
    "len_ratio_mean_d2_over_d3": round(mean2 / mean3, 4),
    "naive_per_token_saving_pct": 33.33,
    "actual_work_saving_pct": round((1.0 - a2["total_work_M"] / a3["total_work_M"]) * 100.0, 2),
    "actual_kv_slot_step_saving_pct": round((1.0 - kv2 / kv3) * 100.0, 2),
    "work_saving_evaporated_pct": round((1.0 - (1.0 - a2["total_work_M"] / a3["total_work_M"]) / (1/3)) * 100.0, 1),
    "kv_saving_evaporated_pct": round((1.0 - (1.0 - kv2 / kv3) / (1/3)) * 100.0, 1),
}
print(json.dumps(summary, indent=2))
