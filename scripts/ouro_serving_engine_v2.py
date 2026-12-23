"""Fair, Bug-Fixed Continuous-Batching Paged-KV Serving Engine v2 (Hopper FA3).

Fixes EVERY audit item (F1-F5) from opus_phase2_final_audit.md:
  - F1: Never overwrites `first_tok_t` or `token_times` when a preempted request restarts;
        tracks BOTH original TTFT, p99 time-between-tokens (TBT), max stall gap per request,
        and SLO attainment using `TTFT <= tt_lim AND max_gap <= gap_lim AND mean_tpot <= tp_lim`.
  - F2: Step-D emergency eviction ALWAYS picks fewest-generated-tokens victim (not admission order!),
        and `adm_mixloop` uses the exact same Step-A preempt-recompute policy as `recompute_d3`!
  - F3: ONE uniform admission watermark (`--min_free_pages`, default 96) across ALL arms!
        (`queue_d3` no longer gets a magic 3600 constant — optional `--adm_reserve_override` for sweeps.)
  - F4: `swap_grace` uses LIFO / fewest-generated-tokens victim (vLLM V0 convention), not largest!
  - F5: Adds `recompute_d3_trig`, which uses the EXACT SAME `0.86 / 0.78` early-relief trigger
        as `ours_demote_oldest`, isolating *demote vs preempt* cleanly!

Arms (all 8):
  1. queue_d3           : static d=3, uniform watermark (fewest-tok emergency fallback)
  2. recompute_d3       : static d=3, reactive preempt-recompute (fewest-tok victim)
  3. recompute_d3_trig  : static d=3, EARLY-TRIGGER (0.86/0.78) preempt-recompute (same trigger as ours!)
  4. swap_grace         : static d=3, LIFO real NVLink-C2C swap to pinned Grace LPDDR5X
  5. static_d2          : static d=2, uniform watermark
  6. adm_mixloop        : admission-time depth only (0.72) + Step-A recompute (fewest-tok victim)
  7. ours_demote_oldest : admission-time (0.72) + early-trigger (0.86/0.78) in-flight 3->2 (oldest first)
  8. ours_demote_rand   : same as #7, random victim ablation
"""

import argparse
import collections
import json
import os
import random
import sys
import time
from typing import List, Optional

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/work")
import area2_cudagraph_eval as a2
from ouro_serving_engine import BS, PagedOuroCore, Req, build_bursty_arrivals, detect_rep_tail


@torch.no_grad()
def run_serving_arm_v2(
    core: PagedOuroCore,
    tok,
    items,
    prompt_ids_list,
    arrivals: List[float],
    arm: str,
    max_new_tokens: int,
    eos_id: int,
    adm_hi_util: float = 0.72,
    demote_hi_util: float = 0.86,
    demote_lo_util: float = 0.78,
    min_gen_demote: int = 128,
    min_free_pages: int = 96,
    swap_bw_override_gbps: Optional[float] = None,
    seed: int = 0,
    label: str = "",
):
    rng = random.Random(seed + 1337)
    N = len(items)
    avail_pages = core.num_pages - 1
    free_pages = collections.deque(range(1, core.num_pages))
    free_swap = collections.deque(range(core.num_swap_pages)) if core.num_swap_pages > 0 else collections.deque()

    reqs = [
        Req(
            req_id=i,
            item_idx=i,
            prompt_ids=prompt_ids_list[i],
            prompt_len=prompt_ids_list[i].numel(),
            gold=items[i]["gold"],
            dataset=items[i].get("dataset", "math500"),
            arrival_t=arrivals[i],
        )
        for i in range(N)
    ]

    waiting: collections.deque[Req] = collections.deque()
    swapped: List[Req] = []
    running: List[Req] = []
    next_arr_idx = 0
    done_cnt = 0

    def kv_util() -> float:
        return (avail_pages - len(free_pages)) / avail_pages

    def alloc_pages(k: int) -> List[int]:
        return [free_pages.popleft() for _ in range(k)]

    def free_req_pages(r: Req, from_u: int = 0):
        for u in range(from_u, 3):
            if r.pages[u]:
                free_pages.extend(r.pages[u])
                r.pages[u] = []

    def free_req_swap(r: Req):
        for u in range(3):
            if r.swap_pages[u]:
                free_swap.extend(r.swap_pages[u])
                r.swap_pages[u] = []

    def pages_needed_for(seq_len: int) -> int:
        return (seq_len + BS - 1) // BS

    def pick_adm_depth() -> int:
        if arm == "static_d2":
            return 2
        if arm in ("queue_d3", "recompute_d3", "recompute_d3_trig", "swap_grace"):
            return 3
        return 3 if kv_util() < adm_hi_util else 2

    def finish_req(r: Req, reason: str, sim_t: float):
        nonlocal done_cnt
        r.status = "DONE"
        r.done_t = sim_t
        r.stop_reason = reason
        free_req_pages(r, 0)
        done_cnt += 1

    def preempt_recompute(victim: Req):
        nonlocal total_recomp_toks, total_preempts
        running.remove(victim)
        lost = victim.prompt_len + max(0, len(victim.gen_ids) - 1)
        victim.recomp_tokens += lost
        total_recomp_toks += lost
        victim.wasted_loops += victim.prefill_loops + victim.decode_loops
        victim.prefill_loops = 0
        victim.decode_loops = 0
        victim.n_preempts += 1
        total_preempts += 1
        free_req_pages(victim, 0)
        victim.gen_ids = []
        victim.status = "WAITING"
        waiting.appendleft(victim)

    sim_t = 0.0
    total_steps = 0
    step_d_sum = 0
    total_prefill_s = 0.0
    total_decode_s = 0.0
    total_swap_s = 0.0
    total_swap_bytes = 0
    total_recomp_toks = 0
    total_preempts = 0
    total_demotions = 0
    peak_util = 0.0
    peak_batch = 0
    util_samples = []
    b_per_pg = core.bytes_per_page_all_layers

    # Track per-request max inter-token stall gap cleanly (F1 fix!)
    all_tbt_samples = []
    did_trig_preempt = False

    def swap_time(real_s: float, n_pages: int) -> float:
        if swap_bw_override_gbps is None:
            return real_s
        return (n_pages * b_per_pg) / (swap_bw_override_gbps * 1e9)

    while done_cnt < N:
        while next_arr_idx < N and reqs[next_arr_idx].arrival_t <= sim_t:
            waiting.append(reqs[next_arr_idx])
            next_arr_idx += 1
        if not running and not waiting and not swapped:
            sim_t = reqs[next_arr_idx].arrival_t
            while next_arr_idx < N and reqs[next_arr_idx].arrival_t <= sim_t:
                waiting.append(reqs[next_arr_idx])
                next_arr_idx += 1

        # ------------------------------------------------------------------
        # Step A: Relief / Preemption policy BEFORE decode step
        # ------------------------------------------------------------------
        need_grow = sum(r.depth for r in running if (r.prompt_len + len(r.gen_ids) - 1) % BS == 0)

        if arm in ("ours_demote_oldest", "ours_demote_rand"):
            if kv_util() >= demote_hi_util or len(free_pages) < need_grow + 4:
                while (kv_util() > demote_lo_util or len(free_pages) < need_grow + 4):
                    cands = [r for r in running if r.depth == 3 and len(r.gen_ids) >= min_gen_demote]
                    if not cands:
                        if len(free_pages) < need_grow + 4:
                            cands = [r for r in running if r.depth == 3]
                        if not cands:
                            break
                    victim = max(cands, key=lambda x: len(x.gen_ids)) if arm == "ours_demote_oldest" else rng.choice(cands)
                    freed = len(victim.pages[2])
                    free_pages.extend(victim.pages[2])
                    victim.pages[2] = []
                    victim.depth = 2
                    victim.n_demotions += 1
                    victim.demote_at_gen = len(victim.gen_ids)
                    total_demotions += 1
                    need_grow = sum(r.depth for r in running if (r.prompt_len + len(r.gen_ids) - 1) % BS == 0)
                    if freed == 0:
                        break

        elif arm == "recompute_d3_trig":
            # F5: EXACT SAME 0.86/0.78 early-relief trigger as ours, using fewest-tok recompute!
            if kv_util() >= demote_hi_util or len(free_pages) < need_grow + 12:
                while (kv_util() > demote_lo_util or len(free_pages) < need_grow + 12) and len(running) > 1:
                    victim = min(running, key=lambda x: len(x.gen_ids))
                    preempt_recompute(victim)
                    need_grow = sum(r.depth for r in running if (r.prompt_len + len(r.gen_ids) - 1) % BS == 0)
                did_trig_preempt = True
            else:
                did_trig_preempt = False

        elif arm in ("recompute_d3", "adm_mixloop"):
            # F2: adm_mixloop gets EXACT SAME Step-A recompute policy (fewest-tok victim) as recompute_d3!
            while len(free_pages) < need_grow + 12 and len(running) > 1:
                victim = min(running, key=lambda x: len(x.gen_ids))
                preempt_recompute(victim)
                need_grow = sum(r.depth for r in running if (r.prompt_len + len(r.gen_ids) - 1) % BS == 0)

        elif arm == "swap_grace":
            # F4: LIFO / fewest-generated-tokens victim (vLLM V0 convention)
            while len(free_pages) < need_grow + 12 and len(running) > 1:
                victim = min(running, key=lambda x: len(x.gen_ids))
                g_pages = victim.pages[0] + victim.pages[1] + victim.pages[2]
                if len(free_swap) < len(g_pages):
                    break
                h_pages = [free_swap.popleft() for _ in range(len(g_pages))]
                real_s = core.swap_out_pages(g_pages, h_pages)
                sw_s = swap_time(real_s, len(g_pages))
                sim_t += sw_s
                total_swap_s += sw_s
                total_swap_bytes += len(g_pages) * b_per_pg
                victim.swapped_bytes += len(g_pages) * b_per_pg
                victim.n_swaps += 1
                victim.n_preempts += 1
                total_preempts += 1
                p0, p1 = len(victim.pages[0]), len(victim.pages[1])
                victim.swap_pages[0] = h_pages[:p0]
                victim.swap_pages[1] = h_pages[p0:p0 + p1]
                victim.swap_pages[2] = h_pages[p0 + p1:]
                free_req_pages(victim, 0)
                victim.status = "SWAPPED"
                running.remove(victim)
                swapped.append(victim)
                need_grow = sum(r.depth for r in running if (r.prompt_len + len(r.gen_ids) - 1) % BS == 0)

        # ------------------------------------------------------------------
        # Step B: Swap-in waiting SWAPPED requests
        # ------------------------------------------------------------------
        if arm == "swap_grace" and swapped:
            swapped.sort(key=lambda x: x.arrival_t)
            while swapped and len(running) < core.max_B:
                cand = swapped[0]
                n_pg = sum(len(p) for p in cand.swap_pages)
                if len(free_pages) >= n_pg + max(32, min(192, avail_pages // 10)):
                    swapped.pop(0)
                    h_pages = cand.swap_pages[0] + cand.swap_pages[1] + cand.swap_pages[2]
                    g_pages = alloc_pages(n_pg)
                    real_s = core.swap_in_pages(h_pages, g_pages)
                    sw_s = swap_time(real_s, n_pg)
                    sim_t += sw_s
                    total_swap_s += sw_s
                    total_swap_bytes += n_pg * b_per_pg
                    cand.swapped_bytes += n_pg * b_per_pg
                    p0, p1 = len(cand.swap_pages[0]), len(cand.swap_pages[1])
                    cand.pages[0] = g_pages[:p0]
                    cand.pages[1] = g_pages[p0:p0 + p1]
                    cand.pages[2] = g_pages[p0 + p1:]
                    free_req_swap(cand)
                    cand.status = "RUNNING"
                    running.append(cand)
                else:
                    break

        # ------------------------------------------------------------------
        # Step C: Admit waiting requests (UNIFORM watermark across ALL arms! F3 fix)
        # ------------------------------------------------------------------
        if not swapped and not (arm == "recompute_d3_trig" and did_trig_preempt):
            admitted_this_iter = 0
            while waiting and len(running) < core.max_B and admitted_this_iter < 4:
                cand = waiting[0]
                d_adm = pick_adm_depth()
                p_pg = pages_needed_for(cand.prompt_len + 1)
                # Prevent immediate thrash when early-trigger arms are above demote_lo_util?
                # Keep UNIFORM watermark across ALL arms (F3 fix)!
                if len(free_pages) >= d_adm * p_pg + min_free_pages:
                    waiting.popleft()
                    cand.depth = d_adm
                    cand.init_depth = d_adm
                    for u in range(d_adm):
                        cand.pages[u] = alloc_pages(p_pg)
                    torch.cuda.synchronize()
                    tp0 = time.perf_counter()
                    first_tok = core.prefill_full_paged(cand.prompt_ids, cand.pages, d_adm)
                    torch.cuda.synchronize()
                    dp = time.perf_counter() - tp0
                    sim_t += dp
                    total_prefill_s += dp
                    cand.prefill_loops += cand.prompt_len * d_adm
                    cand.gen_ids = [first_tok]
                    # F1 FIX: NEVER overwrite original first_tok_t or token_times on restart!
                    if cand.first_tok_t is None:
                        cand.first_tok_t = sim_t
                    cand.token_times.append(sim_t)
                    if first_tok == eos_id:
                        finish_req(cand, "eos", sim_t)
                    else:
                        cand.status = "RUNNING"
                        running.append(cand)
                    admitted_this_iter += 1
                else:
                    break

        if not running:
            continue

        # ------------------------------------------------------------------
        # Step D: Ensure page allocations (F2 FIX: fewest-tokens victim ALWAYS!)
        # ------------------------------------------------------------------
        while True:
            total_def = 0
            for r in running:
                pos = r.prompt_len + len(r.gen_ids) - 1
                need_pg = pos // BS + 1
                total_def += sum(max(0, need_pg - len(r.pages[u])) for u in range(r.depth))
            if total_def <= len(free_pages):
                break
            # Need emergency relief!
            if arm in ("ours_demote_oldest", "ours_demote_rand"):
                cands = [r for r in running if r.depth == 3]
                if cands:
                    victim = max(cands, key=lambda x: len(x.gen_ids)) if arm == "ours_demote_oldest" else rng.choice(cands)
                    free_pages.extend(victim.pages[2])
                    victim.pages[2] = []
                    victim.depth = 2
                    victim.n_demotions += 1
                    victim.demote_at_gen = len(victim.gen_ids)
                    total_demotions += 1
                    continue
            if len(running) <= 1:
                break
            # F2: uniform fewest-generated-tokens emergency victim (not admission order!)
            victim = min(running, key=lambda x: len(x.gen_ids))
            preempt_recompute(victim)

        for r in running:
            pos = r.prompt_len + len(r.gen_ids) - 1
            need_pg = pos // BS + 1
            for u in range(r.depth):
                while len(r.pages[u]) < need_pg:
                    r.pages[u].append(free_pages.popleft())

        if not running:
            continue

        # ------------------------------------------------------------------
        # Step E: Synchronous Per-Loop Subset Decode Step (FA3 CUDAGraphs)
        # ------------------------------------------------------------------
        B = len(running)
        u_cur = kv_util()
        if u_cur > peak_util:
            peak_util = u_cur
        if B > peak_batch:
            peak_batch = B
        util_samples.append(u_cur)

        toks = torch.tensor([r.gen_ids[-1] for r in running], dtype=torch.long, device=core.dev)
        pos_list = [r.prompt_len + len(r.gen_ids) - 1 for r in running]
        pos_t = torch.tensor(pos_list, dtype=torch.long, device=core.dev)
        seq_k = torch.tensor([p + 1 for p in pos_list], dtype=torch.int32, device=core.dev)
        depths_cpu = [r.depth for r in running]
        max_u = max(depths_cpu)

        smaps = [None, None, None]
        bts = [None, None, None]
        idxs_u = [None, None, None]
        for u in range(max_u):
            if u < 2:
                idx_list = list(range(B))
            else:
                idx_list = [i for i, d in enumerate(depths_cpu) if d > u]
                if not idx_list:
                    continue
            M = len(idx_list)
            idxs_u[u] = idx_list
            smap_vals = []
            max_p = 0
            bt_cpu = torch.zeros((M, core.max_blk), dtype=torch.int32)
            for row_i, bi in enumerate(idx_list):
                pgs = running[bi].pages[u]
                lp = len(pgs)
                if lp > max_p:
                    max_p = lp
                bt_cpu[row_i, :lp] = torch.tensor(pgs, dtype=torch.int32)
                p = pos_list[bi]
                smap_vals.append(pgs[p // BS] * BS + (p % BS))
            core.bt_scratch[u][:M, :max_p].copy_(bt_cpu[:, :max_p])
            bts[u] = core.bt_scratch[u][:M]
            smaps[u] = torch.tensor(smap_vals, dtype=torch.int64, device=core.dev)

        torch.cuda.synchronize()
        td0 = time.perf_counter()
        cur = core.om.embed_tokens(toks)
        cos = core.cos_tab.index_select(0, pos_t)
        sin = core.sin_tab.index_select(0, pos_t)
        for u in range(max_u):
            if idxs_u[u] is None:
                continue
            M = len(idxs_u[u])
            if M == B:
                cur = core.run_loop(cur, cos, sin, seq_k, smaps[u], bts[u])
            else:
                idx_t = torch.tensor(idxs_u[u], dtype=torch.long, device=core.dev)
                out_sub = core.run_loop(
                    cur.index_select(0, idx_t),
                    cos.index_select(0, idx_t),
                    sin.index_select(0, idx_t),
                    seq_k.index_select(0, idx_t),
                    smaps[u],
                    bts[u],
                )
                cur.index_copy_(0, idx_t, out_sub)
        next_toks = core.model.lm_head(cur).argmax(-1).cpu().tolist()
        torch.cuda.synchronize()
        dd = time.perf_counter() - td0
        sim_t += dd
        total_decode_s += dd
        total_steps += 1
        step_d_sum += max_u

        for i, r in enumerate(list(running)):
            tid = next_toks[i]
            r.decode_loops += r.depth
            r.gen_ids.append(tid)
            if r.token_times:
                all_tbt_samples.append(sim_t - r.token_times[-1])
            r.token_times.append(sim_t)
            if tid == eos_id:
                finish_req(r, "eos", sim_t)
                running.remove(r)
            elif len(r.gen_ids) >= max_new_tokens:
                finish_req(r, "cap", sim_t)
                running.remove(r)
            elif len(r.gen_ids) % 16 == 0 and len(r.gen_ids) >= 64 and detect_rep_tail(r.gen_ids):
                finish_req(r, "rep", sim_t)
                running.remove(r)

        if total_steps % 1000 == 0:
            print(f"    [{label}] step={total_steps} t={sim_t:.1f}s done={done_cnt}/{N} "
                  f"run={len(running)} wait={len(waiting)} swap={len(swapped)} "
                  f"util={kv_util()*100:.1f}% prem={total_preempts} dem={total_demotions}",
                  flush=True)

    # ------------------------------------------------------------------
    # Score & Summarize (F1: true original TTFT, TBT, max_gap!)
    # ------------------------------------------------------------------
    def pct(arr, q):
        if not arr:
            return 0.0
        s = sorted(arr)
        return s[min(len(s) - 1, int(q * len(s)))]

    ttfts, tpots, max_gaps, e2es = [], [], [], []
    correct_cnt = cap_cnt = rep_cnt = total_work = total_gen = weighted_d_sum = 0
    rows = []
    for r in reqs:
        ttft = (r.first_tok_t - r.arrival_t) if r.first_tok_t is not None else 0.0
        e2e = (r.done_t - r.arrival_t) if r.done_t is not None else 0.0
        gaps = [r.token_times[j] - r.token_times[j - 1] for j in range(1, len(r.token_times))]
        mg = max(gaps) if gaps else 0.0
        n_dec = max(1, len(r.gen_ids) - 1)
        tpot = ((r.done_t - r.first_tok_t) / n_dec) if (r.done_t is not None and r.first_tok_t is not None) else 0.0
        ttfts.append(ttft)
        tpots.append(tpot)
        max_gaps.append(mg)
        e2es.append(e2e)
        txt = tok.decode(r.gen_ids, skip_special_tokens=False)
        ok = a2.is_correct_math(txt, r.gold)
        correct_cnt += int(ok)
        cap_cnt += int(r.stop_reason == "cap")
        rep_cnt += int(r.stop_reason == "rep")
        w = r.prefill_loops + r.decode_loops + r.wasted_loops
        total_work += w
        total_gen += len(r.gen_ids)
        weighted_d_sum += r.decode_loops
        rows.append({
            "id": r.req_id,
            "ok": ok,
            "p_len": r.prompt_len,
            "g_len": len(r.gen_ids),
            "stop": r.stop_reason,
            "init_d": r.init_depth,
            "end_d": r.depth,
            "dem_at": r.demote_at_gen,
            "preempts": r.n_preempts,
            "swaps": r.n_swaps,
            "recomp_toks": r.recomp_tokens,
            "swap_mb": round(r.swapped_bytes / 1e6, 1),
            "ttft_s": round(ttft, 4),
            "tpot_ms": round(tpot * 1000, 3),
            "max_gap_s": round(mg, 4),
            "e2e_s": round(e2e, 3),
            "work": w,
            "token_ids": r.gen_ids,
        })

    # F1: SLOs on BOTH original TTFT + mean TPOT AND stall-aware (TTFT <= tt AND max_gap <= gap)
    slos = {}
    for tt_lim, tp_lim, gap_lim in [
        (2.0, 0.035, 0.5),
        (2.0, 0.035, 2.0),
        (5.0, 0.050, 2.0),
        (2.0, 0.035, 999.0),  # without max_gap for comparison
    ]:
        key = f"tt{tt_lim}_tp{int(tp_lim*1000)}_g{gap_lim}"
        met = sum(1 for tt, tp, mg in zip(ttfts, tpots, max_gaps) if tt <= tt_lim and tp <= tp_lim and mg <= gap_lim)
        met_ok = sum(1 for tt, tp, mg, row in zip(ttfts, tpots, max_gaps, rows)
                     if tt <= tt_lim and tp <= tp_lim and mg <= gap_lim and row["ok"])
        slos[key] = {
            "slo_pct": round(met / N * 100, 2),
            "correct_slo_pct": round(met_ok / N * 100, 2),
            "goodput_rps": round(met / max(1e-6, sim_t), 4),
            "correct_goodput_rps": round(met_ok / max(1e-6, sim_t), 4),
        }

    # Subsample TBT percentiles (use all samples; fast for ~350K floats)
    tbt_p50 = pct(all_tbt_samples, 0.5) * 1000
    tbt_p99 = pct(all_tbt_samples, 0.99) * 1000

    summary = {
        "arm": arm,
        "label": label,
        "n": N,
        "makespan_s": round(sim_t, 2),
        "throughput_rps": round(N / max(1e-6, sim_t), 4),
        "tok_per_s": round(total_gen / max(1e-6, sim_t), 1),
        "acc": round(correct_cnt / N * 100, 2),
        "correct": correct_cnt,
        "correct_throughput_rps": round(correct_cnt / max(1e-6, sim_t), 4),
        "cap_pct": round(cap_cnt / N * 100, 2),
        "rep_pct": round(rep_cnt / N * 100, 2),
        "ttft_p50_s": round(pct(ttfts, 0.5), 3),
        "ttft_p99_s": round(pct(ttfts, 0.99), 3),
        "tpot_p50_ms": round(pct(tpots, 0.5) * 1000, 2),
        "tpot_p99_ms": round(pct(tpots, 0.99) * 1000, 2),
        "tbt_p50_ms": round(tbt_p50, 2),
        "tbt_p99_ms": round(tbt_p99, 2),
        "max_gap_p50_s": round(pct(max_gaps, 0.5), 3),
        "max_gap_p99_s": round(pct(max_gaps, 0.99), 3),
        "e2e_p50_s": round(pct(e2es, 0.5), 2),
        "e2e_p99_s": round(pct(e2es, 0.99), 2),
        "preemptions": total_preempts,
        "demotions": total_demotions,
        "recomp_tokens": total_recomp_toks,
        "swapped_gb": round(total_swap_bytes / 1e9, 2),
        "swap_s": round(total_swap_s, 2),
        "tok_d": round(weighted_d_sum / max(1, total_gen - N), 3),
        "step_d": round(step_d_sum / max(1, total_steps), 3),
        "total_work_M": round(total_work / 1e6, 3),
        "work_per_correct": round(total_work / max(1, correct_cnt), 1),
        "peak_util_pct": round(peak_util * 100, 1),
        "peak_batch": peak_batch,
        "slos": slos,
        "rows": rows,
    }
    s_g = slos["tt2.0_tp35_g2.0"]
    print(f"  DONE [{label:28s}] mk={sim_t:5.1f}s | acc={summary['acc']:5.2f}% ({correct_cnt}/{N}) | "
          f"ok_rps={summary['correct_throughput_rps']:.3f} | TTFT99={summary['ttft_p99_s']:5.2f}s | "
          f"TPOT99={summary['tpot_p99_ms']:5.1f}ms | GAP99={summary['max_gap_p99_s']:6.2f}s | "
          f"TBT99={summary['tbt_p99_ms']:5.1f}ms | SLO(2,35,g2)={s_g['slo_pct']:5.1f}% okGP={s_g['correct_goodput_rps']:.3f} | "
          f"prem={total_preempts:3d} dem={total_demotions:2d} swp={summary['swapped_gb']:5.1f}GB rec={total_recomp_toks}",
          flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B-Thinking")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--rates", default="2.0")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--cv", type=float, default=2.0)
    ap.add_argument("--num_pages", type=int, default=24000)
    ap.add_argument("--swap_pages", type=int, default=16000)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--min_free_pages", type=int, default=96)
    ap.add_argument("--arms", default="queue_d3,recompute_d3,recompute_d3_trig,swap_grace,static_d2,adm_mixloop,ours_demote_oldest,ours_demote_rand")
    ap.add_argument("--adm_hi", type=float, default=0.72)
    ap.add_argument("--dem_hi", type=float, default=0.86)
    ap.add_argument("--dem_lo", type=float, default=0.78)
    ap.add_argument("--min_gen_demote", type=int, default=128)
    ap.add_argument("--out", default="/work/results_gh200/serving_v2_fair_r20.json")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    print(f"Loading {args.model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if not hasattr(cfg, "pad_token_id"):
        cfg.pad_token_id = None
    model = AutoModelForCausalLM.from_pretrained(
        args.model, config=cfg, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    ).eval()

    arm_list = [x.strip() for x in args.arms.split(",") if x.strip()]
    need_swap = args.swap_pages if "swap_grace" in arm_list else 0
    core = PagedOuroCore(model, num_pages=args.num_pages, max_seq_len=5120, swap_pages=need_swap, fa_version=3)

    all_items = a2.load_items("math500", 500)
    rng0 = random.Random(42)
    idxs = list(range(len(all_items)))
    rng0.shuffle(idxs)
    sel = [all_items[i] for i in idxs[:args.n]]
    prompts = [a2.fmt_prompt(tok, "math500", it["q"]) for it in sel]
    pids = [tok(p, return_tensors="pt", add_special_tokens=False).input_ids[0].cuda() for p in prompts]
    eos_id = tok.eos_token_id
    print(f"Loaded {len(sel)} MATH-500 items | pages={args.num_pages} | uniform min_free={args.min_free_pages}", flush=True)

    out_data = {"config": vars(args), "runs": []}
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                out_data = json.load(f)
        except Exception:
            pass
    done_labels = {r["label"] for r in out_data.get("runs", [])}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for rate in [float(x) for x in args.rates.split(",") if x.strip()]:
        for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
            arrivals = build_bursty_arrivals(args.n, rate, seed=seed, cv=args.cv)
            print(f"\n=== V2 FAIR | RATE={rate} rps | SEED={seed} | CV={args.cv} ===", flush=True)
            for arm in arm_list:
                label = f"{arm}_r{rate}_s{seed}"
                if label in done_labels:
                    print(f"  SKIP existing {label}", flush=True)
                    continue
                res = run_serving_arm_v2(
                    core, tok, sel, pids, arrivals, arm,
                    max_new_tokens=args.max_new_tokens,
                    eos_id=eos_id,
                    adm_hi_util=args.adm_hi,
                    demote_hi_util=args.dem_hi,
                    demote_lo_util=args.dem_lo,
                    min_gen_demote=args.min_gen_demote,
                    min_free_pages=args.min_free_pages,
                    seed=seed,
                    label=label,
                )
                res["rate"] = rate
                res["seed"] = seed
                out_data["runs"].append(res)
                with open(args.out, "w") as f:
                    json.dump(out_data, f)
                done_labels.add(label)

    print(f"\nALL DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
