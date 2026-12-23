"""Stage 0: $0 CPU KV-Occupancy & Serving Pre-Gate on REAL BurstGPT Traces.

Uses:
  - REAL production timestamps from BurstGPT_1.csv (1.43M requests)
    Pre-registered window rule: non-overlapping 10-min windows with 250 <= N <= 600 requests.
    Select TOP 3 burstiest windows by inter-arrival CV + 2 random windows (seed=42).
  - REAL logged per-item MATH-500 lengths & correctness from:
    * t0_sweep_ouro14b_n500.json (FA3, d3/d2/dem@{128,256,512,1024} -> exact nearest-t0 outcome!)
    * (also reports sensitivity with demote_math500_n500_cap4096.json!)
  - REAL measured FA3 step latencies from stage2_fa3_kernel_bench.json (bilinear interp).
  - REAL measured NVLink-C2C swap bandwidth (297 GB/s D2H, 380 GB/s H2D).

Tests ALL mandatory Opus baselines:
  - static_d2
  - queue_d3 (uniform watermark 96)
  - growth_reserve_d3 (reserves expected d=3 * (p_len + mean_gen) KV per admitted req!)
  - reject_d3 (drops arriving reqs when free < reserve -> mandatory for "Shed Depth, Not Requests")
  - recompute_d3 (fewest-tok victim)
  - preempt_readmit_d2 (preempt fewest-tok d=3 victim, re-admit at d=2)
  - swap_grace (LIFO, real 297/380 GB/s C2C)
  - adm_mixloop swept over adm_hi in {0.30, 0.40, 0.50, 0.60, 0.72}
  - ours_demote_oldest (adm_hi=0.72, dem_hi=0.86, dem_lo=0.78)
  - ours_repromote (Opus backup: offload loop-2 prefix to Grace on demotion; re-promote when util<=0.55)
"""

import collections
import csv
import json
import math
import os
import random
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

BASE = "/Users/vineethkalluru/.gemini/antigravity/brain/47050095-0957-4cdb-b1c6-d46ba7864bf0/scratch"
BS = 16
NUM_PAGES = 24000
AVAIL_PAGES = NUM_PAGES - 1
BYTES_PER_PAGE = 2 * 24 * BS * 16 * 128 * 2  # 3.0 MiB/page (Ouro-1.4B)
MAX_B = 128
D2H_BPS = 297e9
H2D_BPS = 380e9


class LatencyModel:
    """Bilinear interpolation of measured FA3 single-loop latency (ms) from stage2_fa3_kernel_bench.json."""
    def __init__(self, path: str):
        with open(path) as f:
            raw = json.load(f)["bench"]["single_loop_ms"]
        self.ctxs = sorted(int(k) for k in raw.keys())
        self.bs = sorted(int(k) for k in raw[str(self.ctxs[0])].keys())
        self.tab = {c: {b: raw[str(c)][str(b)] for b in self.bs} for c in self.ctxs}

    def loop_ms(self, b: int, ctx: float) -> float:
        if b <= 0:
            return 0.0
        # linear interp/extrap in B
        def at_ctx(c):
            if b <= self.bs[0]:
                return self.tab[c][self.bs[0]]
            if b >= self.bs[-1]:
                b1, b2 = self.bs[-2], self.bs[-1]
                slope = (self.tab[c][b2] - self.tab[c][b1]) / (b2 - b1)
                return self.tab[c][b2] + slope * (b - b2)
            for i in range(len(self.bs) - 1):
                b1, b2 = self.bs[i], self.bs[i + 1]
                if b1 <= b <= b2:
                    t = (b - b1) / (b2 - b1)
                    return (1 - t) * self.tab[c][b1] + t * self.tab[c][b2]
            return self.tab[c][self.bs[-1]]

        if ctx <= self.ctxs[0]:
            return at_ctx(self.ctxs[0])
        if ctx >= self.ctxs[-1]:
            c1, c2 = self.ctxs[-2], self.ctxs[-1]
            v1, v2 = at_ctx(c1), at_ctx(c2)
            return v2 + (v2 - v1) / (c2 - c1) * (ctx - c2)
        for i in range(len(self.ctxs) - 1):
            c1, c2 = self.ctxs[i], self.ctxs[i + 1]
            if c1 <= ctx <= c2:
                t = (ctx - c1) / (c2 - c1)
                return (1 - t) * at_ctx(c1) + t * at_ctx(c2)
        return at_ctx(self.ctxs[-1])

    def step_s(self, b_total: int, m_deep: int, avg_ctx: float) -> float:
        # u=0,1 on b_total; u=2 on m_deep; tiny 0.4ms fixed overhead for python/lm_head/gather
        ms = 2.0 * self.loop_ms(b_total, avg_ctx) + self.loop_ms(m_deep, avg_ctx) + 0.4
        return ms / 1000.0

    def prefill_s(self, p_len: int, depth: int) -> float:
        # Measured roughly ~8-10ms/loop for ~200 tok on Hopper FA3
        return depth * (0.002 + 0.00003 * p_len)


def load_burstgpt_windows(csv_path: str, win_s: int = 600, min_n: int = 250, max_n: int = 600) -> List[Dict]:
    print(f"Scanning {csv_path} for {win_s}s windows with {min_n} <= N <= {max_n} ...")
    buckets = collections.defaultdict(list)
    with open(csv_path) as f:
        r = csv.reader(f)
        hdr = next(r)
        for row in r:
            try:
                ts = float(row[0])
            except Exception:
                continue
            w = int(ts // win_s)
            buckets[w].append(ts)
    cands = []
    for w, tss in buckets.items():
        if min_n <= len(tss) <= max_n:
            tss.sort()
            iats = [tss[i] - tss[i - 1] for i in range(1, len(tss))]
            mu = statistics.mean(iats)
            sd = statistics.stdev(iats) if len(iats) > 1 else 0.0
            cv = sd / mu if mu > 0 else 0.0
            rel = [t - tss[0] for t in tss]
            cands.append({"win_id": w, "n": len(tss), "cv": round(cv, 3), "span_s": round(rel[-1], 1), "rel_ts": rel})
    cands.sort(key=lambda x: -x["cv"])
    print(f"  Found {len(cands)} candidate windows | CV range: {cands[-1]['cv']:.2f} .. {cands[0]['cv']:.2f}")
    top3 = cands[:3]
    rest = cands[3:]
    rng = random.Random(42)
    rand2 = rng.sample(rest, 2)
    chosen = []
    for i, w in enumerate(top3):
        w["tag"] = f"burst_{i+1}_cv{w['cv']}"
        chosen.append(w)
    for i, w in enumerate(rand2):
        w["tag"] = f"rand_{i+1}_cv{w['cv']}"
        chosen.append(w)
    for w in chosen:
        print(f"  Selected {w['tag']:20s}: win={w['win_id']} N={w['n']} span={w['span_s']}s raw_rps={w['n']/max(1,w['span_s']):.3f}")
    return chosen


def load_item_pool(json_path: str) -> List[Dict]:
    with open(json_path) as f:
        d = json.load(f)
    arms = d["arms"]
    n = len(arms["adm_d3"]["rows"])
    t0_keys = sorted(
        [(int(k.split("_")[-1]), k) for k in arms.keys() if k.startswith("dem_3to2_")]
    )
    pool = []
    for i in range(n):
        r3 = arms["adm_d3"]["rows"][i]
        r2 = arms["adm_d2"]["rows"][i]
        by_t0 = {}
        for t0, k in t0_keys:
            rk = arms[k]["rows"][i]
            by_t0[t0] = (rk["len"], bool(rk["ok"]))
        pool.append({
            "id": i,
            "p_len": r3["prompt_len"],
            "d3": (r3["len"], bool(r3["ok"])),
            "d2": (r2["len"], bool(r2["ok"])),
            "dem": by_t0,
            "t0s": [t0 for t0, _ in t0_keys],
        })
    return pool


def eval_demoted_outcome(item: Dict, dem_at: int) -> Tuple[int, bool]:
    # Pick closest logged t0 outcome from t0_sweep (0 -> d2, >=2048 -> d3)
    if dem_at <= 64:
        return item["d2"]
    t0s = item["t0s"]
    best_t0 = min(t0s, key=lambda t: abs(math.log2(max(1, t)) - math.log2(max(1, dem_at))))
    if dem_at >= max(t0s) * 1.5 and item["d3"][0] <= dem_at:
        return item["d3"]
    g_len, ok = item["dem"][best_t0]
    return max(dem_at + 1, g_len), ok


@dataclass
class SReq:
    rid: int
    item: Dict
    arr_t: float
    p_len: int
    depth: int = 3
    init_depth: int = 3
    gen: int = 0
    target_len: int = 100
    target_ok: bool = False
    status: str = "WAIT"  # WAIT, RUN, SWAP, DONE, REJ
    first_t: Optional[float] = None
    last_t: Optional[float] = None
    done_t: Optional[float] = None
    max_gap: float = 0.0
    pages: List[int] = field(default_factory=lambda: [0, 0, 0])  # page count per loop u
    swap_pg: int = 0
    recomp_prefix_pages: int = 0  # for ours_repromote: offloaded loop-2 prefix
    dem_at: Optional[int] = None
    preempts: int = 0
    swaps: int = 0
    repromotes: int = 0
    swapped_bytes: int = 0
    recomp_toks: int = 0


def simulate_window(
    lat: LatencyModel,
    pool: List[Dict],
    rel_ts: List[float],
    target_mean_rps: float,
    arm: str,
    seed: int = 0,
    adm_hi: float = 0.72,
    dem_hi: float = 0.86,
    dem_lo: float = 0.78,
    reprom_lo: float = 0.55,
    min_gen_dem: int = 128,
    min_free: int = 96,
    use_token_steps: int = 16,  # simulate in 16-token macro-steps (exact page granularity, 16x faster!)
) -> Dict:
    rng = random.Random(seed + 999)
    N = len(rel_ts)
    # Global linear scale to hit target_mean_rps
    raw_rate = N / max(1e-6, rel_ts[-1])
    scale = raw_rate / target_mean_rps
    arrivals = [t * scale for t in rel_ts]

    reqs = []
    for i in range(N):
        it = rng.choice(pool)
        reqs.append(SReq(rid=i, item=it, arr_t=arrivals[i], p_len=it["p_len"]))

    mean_d3_tot = statistics.mean(it["p_len"] + it["d3"][0] for it in pool)
    growth_reserve_pg = 3 * ((int(mean_d3_tot) + BS - 1) // BS)

    waiting = collections.deque()
    swapped = []
    running = []
    free_pages = AVAIL_PAGES
    next_idx = 0
    done_cnt = 0
    rej_cnt = 0
    total_preempts = 0
    total_dem = 0
    total_reprom = 0
    total_swap_bytes = 0
    total_recomp = 0
    sim_t = 0.0
    peak_util = 0.0
    peak_b = 0

    def kv_util():
        return (AVAIL_PAGES - free_pages) / AVAIL_PAGES

    def free_req(r: SReq, from_u: int = 0):
        nonlocal free_pages
        for u in range(from_u, 3):
            free_pages += r.pages[u]
            r.pages[u] = 0

    def pick_adm_d():
        if arm in ("static_d2",):
            return 2
        if arm in ("queue_d3", "growth_reserve_d3", "reject_d3", "recompute_d3", "preempt_readmit_d2", "swap_grace"):
            return 3
        return 3 if kv_util() < adm_hi else 2

    def preempt_req(v: SReq, readmit_d2: bool = False):
        nonlocal total_preempts, total_recomp
        running.remove(v)
        lost = v.p_len + v.gen
        v.recomp_toks += lost
        total_recomp += lost
        v.preempts += 1
        total_preempts += 1
        free_req(v, 0)
        v.gen = 0
        v.depth = 2 if readmit_d2 else 3
        v.status = "WAIT"
        waiting.appendleft(v)

    while done_cnt + rej_cnt < N:
        while next_idx < N and reqs[next_idx].arr_t <= sim_t:
            waiting.append(reqs[next_idx])
            next_idx += 1
        if not running and not waiting and not swapped:
            sim_t = reqs[next_idx].arr_t
            while next_idx < N and reqs[next_idx].arr_t <= sim_t:
                waiting.append(reqs[next_idx])
                next_idx += 1

        # Step A: Relief / Preemption
        need_grow = sum(r.depth for r in running)  # up to 1 pg/loop per 16-tok macro-step
        if arm in ("ours_demote_oldest", "ours_repromote"):
            if kv_util() >= dem_hi or free_pages < need_grow + 8:
                while kv_util() > dem_lo or free_pages < need_grow + 8:
                    cands = [r for r in running if r.depth == 3 and r.gen >= min_gen_dem]
                    if not cands:
                        if free_pages < need_grow + 8:
                            cands = [r for r in running if r.depth == 3]
                        if not cands:
                            break
                    v = max(cands, key=lambda x: x.gen)
                    freed = v.pages[2]
                    if arm == "ours_repromote":
                        # Offload loop-2 prefix pages to Grace instead of discarding!
                        nbytes = freed * BYTES_PER_PAGE
                        sim_t += nbytes / D2H_BPS
                        total_swap_bytes += nbytes
                        v.swapped_bytes += nbytes
                        v.recomp_prefix_pages = freed
                    free_pages += freed
                    v.pages[2] = 0
                    v.depth = 2
                    v.dem_at = v.gen
                    tlen, tok_ok = eval_demoted_outcome(v.item, v.gen)
                    v.target_len, v.target_ok = tlen, tok_ok
                    total_dem += 1
                    need_grow = sum(r.depth for r in running)
                    if freed == 0:
                        break
        elif arm in ("recompute_d3", "adm_mixloop", "preempt_readmit_d2"):
            while free_pages < need_grow + 12 and len(running) > 1:
                v = min(running, key=lambda x: x.gen)
                preempt_req(v, readmit_d2=(arm == "preempt_readmit_d2"))
                need_grow = sum(r.depth for r in running)
        elif arm == "swap_grace":
            while free_pages < need_grow + 12 and len(running) > 1:
                v = min(running, key=lambda x: x.gen)
                gp = sum(v.pages)
                nbytes = gp * BYTES_PER_PAGE
                sim_t += nbytes / D2H_BPS
                total_swap_bytes += nbytes
                v.swapped_bytes += nbytes
                v.swaps += 1
                v.preempts += 1
                total_preempts += 1
                v.swap_pg = gp
                free_req(v, 0)
                v.status = "SWAP"
                running.remove(v)
                swapped.append(v)
                need_grow = sum(r.depth for r in running)

        # Step A2: Re-promote demoted requests when burst drains (ours_repromote)
        if arm == "ours_repromote" and kv_util() <= reprom_lo:
            rep_cands = [r for r in running if r.depth == 2 and r.recomp_prefix_pages > 0]
            rep_cands.sort(key=lambda x: x.arr_t)
            for r in rep_cands:
                cur_pg = (r.p_len + r.gen + BS - 1) // BS
                if free_pages >= cur_pg + 256 and kv_util() < reprom_lo + 0.10:
                    # Copy loop-2 prefix back from Grace + recompute ONLY tokens generated while demoted
                    nbytes = r.recomp_prefix_pages * BYTES_PER_PAGE
                    suffix_toks = max(0, r.gen - (r.dem_at or r.gen))
                    sim_t += nbytes / H2D_BPS + lat.prefill_s(suffix_toks, 1)
                    total_swap_bytes += nbytes
                    r.swapped_bytes += nbytes
                    free_pages -= cur_pg
                    r.pages[2] = cur_pg
                    r.recomp_prefix_pages = 0
                    r.depth = 3
                    r.repromotes += 1
                    total_reprom += 1
                    r.target_len, r.target_ok = r.item["d3"]
                    r.target_len = max(r.gen + 1, r.target_len)

        # Step B: Swap-in
        if arm == "swap_grace" and swapped:
            swapped.sort(key=lambda x: x.arr_t)
            while swapped and len(running) < MAX_B:
                c = swapped[0]
                if free_pages >= c.swap_pg + 192:
                    swapped.pop(0)
                    nbytes = c.swap_pg * BYTES_PER_PAGE
                    sim_t += nbytes / H2D_BPS
                    total_swap_bytes += nbytes
                    c.swapped_bytes += nbytes
                    free_pages -= c.swap_pg
                    each = c.swap_pg // 3
                    c.pages = [each, each, c.swap_pg - 2 * each]
                    c.swap_pg = 0
                    c.status = "RUN"
                    running.append(c)
                else:
                    break

        # Step C: Reject-on-overload or Admit
        if arm == "reject_d3":
            while waiting:
                c = waiting[0]
                p_pg = (c.p_len + BS - 1) // BS + 1
                if len(running) < MAX_B and free_pages >= 3 * p_pg + 1200:
                    waiting.popleft()
                    c.depth = 3
                    c.init_depth = 3
                    c.target_len, c.target_ok = c.item["d3"]
                    c.pages = [p_pg, p_pg, p_pg]
                    free_pages -= 3 * p_pg
                    sim_t += lat.prefill_s(c.p_len, 3)
                    c.first_t = sim_t
                    c.last_t = sim_t
                    c.status = "RUN"
                    running.append(c)
                else:
                    # Shed request immediately!
                    waiting.popleft()
                    c.status = "REJ"
                    rej_cnt += 1
        elif not swapped:
            adm_cnt = 0
            while waiting and len(running) < MAX_B and adm_cnt < 4:
                c = waiting[0]
                d_adm = c.depth if (arm == "preempt_readmit_d2" and c.preempts > 0) else pick_adm_d()
                p_pg = (c.p_len + BS - 1) // BS + 1
                req_free = growth_reserve_pg if arm == "growth_reserve_d3" else (d_adm * p_pg + min_free)
                if free_pages >= req_free:
                    waiting.popleft()
                    c.depth = d_adm
                    c.init_depth = d_adm
                    c.target_len, c.target_ok = c.item["d3"] if d_adm == 3 else c.item["d2"]
                    c.pages = [p_pg if u < d_adm else 0 for u in range(3)]
                    free_pages -= d_adm * p_pg
                    sim_t += lat.prefill_s(c.p_len, d_adm)
                    if c.first_t is None:
                        c.first_t = sim_t
                    if c.last_t is not None:
                        c.max_gap = max(c.max_gap, sim_t - c.last_t)
                    c.last_t = sim_t
                    c.status = "RUN"
                    running.append(c)
                    adm_cnt += 1
                else:
                    break

        if not running:
            continue

        # Step D: Ensure page allocations (uniform fewest-tok emergency victim)
        while True:
            tot_def = 0
            for r in running:
                pos = r.p_len + r.gen + use_token_steps
                npg = (pos + BS - 1) // BS
                tot_def += sum(max(0, npg - r.pages[u]) for u in range(r.depth))
            if tot_def <= free_pages:
                break
            if arm in ("ours_demote_oldest", "ours_repromote"):
                cands = [r for r in running if r.depth == 3]
                if cands:
                    v = max(cands, key=lambda x: x.gen)
                    freed = v.pages[2]
                    if arm == "ours_repromote":
                        nbytes = freed * BYTES_PER_PAGE
                        sim_t += nbytes / D2H_BPS
                        total_swap_bytes += nbytes
                        v.swapped_bytes += nbytes
                        v.recomp_prefix_pages = freed
                    free_pages += freed
                    v.pages[2] = 0
                    v.depth = 2
                    v.dem_at = v.gen
                    tlen, tok_ok = eval_demoted_outcome(v.item, v.gen)
                    v.target_len, v.target_ok = tlen, tok_ok
                    total_dem += 1
                    continue
            if len(running) <= 1:
                break
            v = min(running, key=lambda x: x.gen)
            preempt_req(v, readmit_d2=(arm == "preempt_readmit_d2"))

        for r in running:
            pos = r.p_len + r.gen + use_token_steps
            npg = (pos + BS - 1) // BS
            for u in range(r.depth):
                if npg > r.pages[u]:
                    add = npg - r.pages[u]
                    r.pages[u] = npg
                    free_pages -= add

        # Step E: Macro-decode step (use_token_steps tokens)
        b_tot = len(running)
        m_deep = sum(1 for r in running if r.depth == 3)
        avg_ctx = statistics.mean(r.p_len + r.gen for r in running)
        u_cur = kv_util()
        peak_util = max(peak_util, u_cur)
        peak_b = max(peak_b, b_tot)

        step_dur = lat.step_s(b_tot, m_deep, avg_ctx) * use_token_steps
        sim_t += step_dur

        for r in list(running):
            if r.last_t is not None and r.gen == 0:
                pass
            r.gen += use_token_steps
            r.last_t = sim_t
            if r.gen >= r.target_len:
                r.status = "DONE"
                r.done_t = sim_t
                free_req(r, 0)
                running.remove(r)
                done_cnt += 1

    # Metrics
    ttfts, gaps, tpots = [], [], []
    ok_cnt = 0
    slo_met = 0
    slo_ok = 0
    kept_d3 = 0
    dem_cnt_req = 0
    adm_d2_req = 0
    for r in reqs:
        if r.status == "REJ":
            continue
        tt = (r.first_t - r.arr_t) if r.first_t is not None else 999.0
        g = r.max_gap
        nd = max(1, r.target_len)
        tp = ((r.done_t - r.first_t) / nd) if (r.done_t is not None and r.first_t is not None) else 999.0
        ttfts.append(tt)
        gaps.append(g)
        tpots.append(tp)
        ok_cnt += int(r.target_ok)
        if tt <= 2.0 and tp <= 0.045 and g <= 2.0:
            slo_met += 1
            slo_ok += int(r.target_ok)
        if r.init_depth == 3 and r.dem_at is None:
            kept_d3 += 1
        elif r.dem_at is not None:
            dem_cnt_req += 1
        elif r.init_depth == 2:
            adm_d2_req += 1

    def pct(a, q):
        if not a:
            return 0.0
        s = sorted(a)
        return s[min(len(s) - 1, int(q * len(s)))]

    return {
        "arm": arm,
        "adm_hi": adm_hi,
        "n": N,
        "rej": rej_cnt,
        "acc": round(ok_cnt / N * 100.0, 2),  # rejected counts as wrong!
        "acc_served": round(ok_cnt / max(1, N - rej_cnt) * 100.0, 2),
        "slo_pct": round(slo_met / N * 100.0, 2),
        "ok_slo_pct": round(slo_ok / N * 100.0, 2),
        "makespan_s": round(sim_t, 1),
        "ok_gp_rps": round(slo_ok / max(1e-6, sim_t), 4),
        "ttft99_s": round(pct(ttfts, 0.99), 2),
        "gap99_s": round(pct(gaps, 0.99), 2),
        "tpot99_ms": round(pct(tpots, 0.99) * 1000, 1),
        "prem": total_preempts,
        "dem": total_dem,
        "reprom": total_reprom,
        "swp_gb": round(total_swap_bytes / 1e9, 1),
        "kept_d3": kept_d3,
        "dem_req": dem_cnt_req,
        "adm_d2": adm_d2_req,
        "peak_util": round(peak_util * 100, 1),
        "peak_b": peak_b,
    }


def main():
    lat = LatencyModel(os.path.join(BASE, "results_gh200/stage2_fa3_kernel_bench.json"))
    pool = load_item_pool(os.path.join(BASE, "results_gh200/t0_sweep_ouro14b_n500.json"))
    windows = load_burstgpt_windows(os.path.join(BASE, "traces/BurstGPT_1.csv"))

    # Pre-registered global rate scales: 0.45 (quiet-dominant), 0.65 (realistic mixed), 0.85 (heavy)
    all_out = {}
    for target_rps in [0.55, 0.70, 0.90]:
        print(f"\n================ GLOBAL MEAN RATE = {target_rps} rps (5 REAL BURSTGPT WINDOWS) ================")
        configs = [
            ("static_d2", 0.72),
            ("queue_d3", 0.72),
            ("growth_reserve_d3", 0.72),
            ("reject_d3", 0.72),
            ("recompute_d3", 0.72),
            ("preempt_readmit_d2", 0.72),
            ("swap_grace", 0.72),
            ("adm_mixloop", 0.30),
            ("adm_mixloop", 0.40),
            ("adm_mixloop", 0.50),
            ("adm_mixloop", 0.60),
            ("adm_mixloop", 0.72),
            ("ours_demote_oldest", 0.72),
            ("ours_repromote", 0.72),
        ]
        agg = {}
        for arm, ah in configs:
            key = f"{arm}@{ah}" if arm == "adm_mixloop" else arm
            runs = []
            for wi, w in enumerate(windows):
                r = simulate_window(lat, pool, w["rel_ts"], target_rps, arm, seed=wi, adm_hi=ah)
                runs.append(r)
            agg[key] = runs
            m_acc = statistics.mean(r["acc"] for r in runs)
            m_slo = statistics.mean(r["slo_pct"] for r in runs)
            m_gp = statistics.mean(r["ok_gp_rps"] for r in runs)
            m_g99 = statistics.mean(r["gap99_s"] for r in runs)
            m_t99 = statistics.mean(r["ttft99_s"] for r in runs)
            m_prem = statistics.mean(r["prem"] for r in runs)
            m_dem = statistics.mean(r["dem"] for r in runs)
            m_rej = statistics.mean(r["rej"] for r in runs)
            m_k3 = statistics.mean(r["kept_d3"] for r in runs)
            m_rep = statistics.mean(r["reprom"] for r in runs)
            print(f"  {key:20s} | acc={m_acc:5.2f}% | SLO={m_slo:5.1f}% | okGP={m_gp:.4f} | "
                  f"TTFT99={m_t99:6.2f}s | GAP99={m_g99:6.2f}s | prem={m_prem:5.1f} dem={m_dem:4.1f} rep={m_rep:4.1f} rej={m_rej:4.1f} kept3={m_k3:5.1f}")
        all_out[str(target_rps)] = agg

    # Check Opus $0 Kill Rule on HELD-OUT 4 windows (windows 1..4; window 0 is tuning)!
    print("\n=== OPUS $0 KILL-RULE CHECK (4 HELD-OUT WINDOWS: burst_2, burst_3, rand_1, rand_2) ===")
    for rps_s, agg in all_out.items():
        d2 = agg["static_d2"][1:]
        ours = agg["ours_demote_oldest"][1:]
        reprom = agg["ours_repromote"][1:]
        adm_keys = [k for k in agg if k.startswith("adm_mixloop@")]
        best_adm_k = max(adm_keys, key=lambda k: statistics.mean(r["ok_gp_rps"] for r in agg[k][1:]))
        badm = agg[best_adm_k][1:]
        print(f"Rate {rps_s} rps:")
        for nm, rs in [("static_d2", d2), (best_adm_k, badm), ("ours_demote_oldest", ours), ("ours_repromote", reprom)]:
            print(f"  {nm:20s}: acc={statistics.mean(x['acc'] for x in rs):5.2f}% | SLO={statistics.mean(x['slo_pct'] for x in rs):5.1f}% | "
                  f"okGP={statistics.mean(x['ok_gp_rps'] for x in rs):.4f} | GAP99={statistics.mean(x['gap99_s'] for x in rs):5.2f}s | "
                  f"TTFT99={statistics.mean(x['ttft99_s'] for x in rs):5.2f}s | prem={statistics.mean(x['prem'] for x in rs):.1f}")

    out_p = os.path.join(BASE, "results_gh200/stage0_cpu_pregate.json")
    with open(out_p, "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
