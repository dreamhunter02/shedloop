"""Fast FA3 Paged-KV Batch Evaluator for Ouro-1.4B & Ouro-2.6B Robustness Checks.

Reuses PagedOuroCore (Hopper FlashAttention-3, deterministic=True, per-loop subset execution,
real loop-2 page freeing on demotion!).

Supports:
  - Ouro-1.4B t0 sweep: t0 in {128, 256, 512, 1024} on MATH-500 (n=500, cap=4096) at B=64
  - Ouro-1.4B cap=8192 check: n=100..150 subset on adm_d3, adm_d2, dem_3to2_512
  - Ouro-2.6B gate: adm_d3, adm_d2, dem_3to2_512, dem_3to2_256 on MATH-500 (n=500, cap=4096)
"""

import argparse
import collections
import json
import math
import os
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/work")
import area2_cudagraph_eval as a2
from ouro_serving_engine import BS, PagedOuroCore, detect_rep_tail


def mcnemar_exact(a, b):
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    return n10, n01, round(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5**n), 5)


@torch.no_grad()
def run_eval_arm(core: PagedOuroCore, tok, items, pids, max_batch: int,
                 pf_d: int, init_d: int, dem_at: int, dem_to: int,
                 max_new_tokens: int, eos_id: int, label: str):
    N = len(items)
    free_pages = collections.deque(range(1, core.num_pages))
    running = []  # dicts
    next_idx = 0
    results = [None] * N
    done_cnt = 0
    total_steps = 0
    step_d_sum = 0
    t0 = time.perf_counter()

    def free_req(r):
        for u in range(3):
            if r["pages"][u]:
                free_pages.extend(r["pages"][u])
                r["pages"][u] = []

    def try_admit():
        nonlocal next_idx
        while next_idx < N and len(running) < max_batch:
            pids_i = pids[next_idx]
            P = pids_i.numel()
            p_pg = (P + BS - 1) // BS + 1
            # Reserve enough headroom for typical growth to avoid OOM in fixed batch mode
            # Conservative dynamic check: admit only if enough pages for prompt + 1024 tok per loop
            need_min = pf_d * (p_pg + 32) + 64
            if len(free_pages) < need_min and running:
                break
            idx = next_idx
            next_idx += 1
            pages = [[], [], []]
            for u in range(pf_d):
                pages[u] = [free_pages.popleft() for _ in range(p_pg)]
            first_tok = core.prefill_full_paged(pids_i, pages, pf_d)
            r = {
                "idx": idx,
                "p_len": P,
                "gen": [first_tok],
                "pages": pages,
                "depth": init_d,
                "pf_loops": P * pf_d,
                "dec_loops": 0,
                "rep_at": None,
                "stop": "",
            }
            if first_tok == eos_id:
                finish(r, "eos")
            else:
                running.append(r)

    def finish(r, reason: str):
        nonlocal done_cnt
        free_req(r)
        idx = r["idx"]
        g = r["gen"]
        txt = tok.decode(g, skip_special_tokens=False)
        ok = a2.is_correct_math(txt, items[idx]["gold"])
        results[idx] = {
            "id": items[idx]["id"],
            "level": items[idx].get("level"),
            "gold": items[idx]["gold"],
            "ok": ok,
            "prompt_len": r["p_len"],
            "len": len(g),
            "hit_cap": reason == "cap",
            "rep_stop_pos": r["rep_at"],
            "stop": reason,
            "work": r["pf_loops"] + r["dec_loops"],
            "dec_loops": r["dec_loops"],
            "mean_d": round(r["dec_loops"] / max(1, len(g) - 1), 4),
            "token_ids": g,
        }
        done_cnt += 1
        if done_cnt % 100 == 0 or done_cnt == N:
            cur_acc = sum(x["ok"] for x in results if x is not None) / done_cnt * 100.0
            print(f"  [{label:14s}] {done_cnt:3d}/{N} | running acc={cur_acc:5.2f}% | "
                  f"run={len(running)} free={len(free_pages)} | {time.perf_counter()-t0:6.1f}s", flush=True)

    try_admit()
    while done_cnt < N:
        try_admit()
        if not running:
            break
        # Check demotion BEFORE allocating pages for this step (frees loop-2 pages immediately!)
        for r in running:
            if dem_at >= 0 and r["depth"] > dem_to and len(r["gen"]) >= dem_at:
                # free deeper-loop pages immediately!
                for u in range(dem_to, r["depth"]):
                    free_pages.extend(r["pages"][u])
                    r["pages"][u] = []
                r["depth"] = dem_to
        # Allocate any new page needed for pos = p_len + len(gen) - 1
        for r in list(running):
            pos = r["p_len"] + len(r["gen"]) - 1
            need_pg = pos // BS + 1
            deficit = sum(max(0, need_pg - len(r["pages"][u])) for u in range(r["depth"]))
            if deficit > len(free_pages):
                # Emergency drop of newest request back to queue (rare)
                free_req(r)
                running.remove(r)
                # Put back by re-running later via queue: simplest is swap not needed, push to front
                raise RuntimeError(f"Out of pages! free={len(free_pages)} need={deficit} run={len(running)}")
            for u in range(r["depth"]):
                while len(r["pages"][u]) < need_pg:
                    r["pages"][u].append(free_pages.popleft())

        B = len(running)
        toks = torch.tensor([r["gen"][-1] for r in running], dtype=torch.long, device=core.dev)
        pos_list = [r["p_len"] + len(r["gen"]) - 1 for r in running]
        pos_t = torch.tensor(pos_list, dtype=torch.long, device=core.dev)
        seq_k = torch.tensor([p + 1 for p in pos_list], dtype=torch.int32, device=core.dev)
        depths_cpu = [r["depth"] for r in running]
        max_u = max(depths_cpu)

        cur = core.om.embed_tokens(toks)
        cos = core.cos_tab.index_select(0, pos_t)
        sin = core.sin_tab.index_select(0, pos_t)

        for u in range(max_u):
            if u < 2:
                idx_list = list(range(B))
            else:
                idx_list = [i for i, d in enumerate(depths_cpu) if d > u]
                if not idx_list:
                    continue
            M = len(idx_list)
            bt_cpu = torch.zeros((M, core.max_blk), dtype=torch.int32)
            smap_vals = []
            max_p = 0
            for row_i, bi in enumerate(idx_list):
                pgs = running[bi]["pages"][u]
                lp = len(pgs)
                if lp > max_p:
                    max_p = lp
                bt_cpu[row_i, :lp] = torch.tensor(pgs, dtype=torch.int32)
                p = pos_list[bi]
                smap_vals.append(pgs[p // BS] * BS + (p % BS))
            core.bt_scratch[u][:M, :max_p].copy_(bt_cpu[:, :max_p])
            smap_t = torch.tensor(smap_vals, dtype=torch.int64, device=core.dev)
            if M == B:
                cur = core.run_loop(cur, cos, sin, seq_k, smap_t, core.bt_scratch[u][:M])
            else:
                idx_t = torch.tensor(idx_list, dtype=torch.long, device=core.dev)
                out_sub = core.run_loop(
                    cur.index_select(0, idx_t),
                    cos.index_select(0, idx_t),
                    sin.index_select(0, idx_t),
                    seq_k.index_select(0, idx_t),
                    smap_t,
                    core.bt_scratch[u][:M],
                )
                cur.index_copy_(0, idx_t, out_sub)

        next_toks = core.model.lm_head(cur).argmax(-1).cpu().tolist()
        total_steps += 1
        step_d_sum += max_u
        for i, r in enumerate(list(running)):
            tid = next_toks[i]
            r["dec_loops"] += r["depth"]
            r["gen"].append(tid)
            if r["rep_at"] is None and len(r["gen"]) % 16 == 0 and len(r["gen"]) >= 64 and detect_rep_tail(r["gen"]):
                r["rep_at"] = len(r["gen"])
            if tid == eos_id:
                finish(r, "eos")
                running.remove(r)
            elif len(r["gen"]) >= max_new_tokens:
                finish(r, "cap")
                running.remove(r)

    dt = time.perf_counter() - t0
    corr = sum(r["ok"] for r in results)
    tot_work = sum(r["work"] for r in results)
    tot_gen = sum(r["len"] for r in results)
    cap_cnt = sum(r["hit_cap"] for r in results)
    rep_cnt = sum(r["rep_stop_pos"] is not None for r in results)
    nc = [r for r in results if not r["hit_cap"]]
    nc_acc = sum(r["ok"] for r in nc) / max(1, len(nc)) * 100.0
    lens = sorted(r["len"] for r in results)
    tot_lens = sorted(r["prompt_len"] + r["len"] for r in results)
    tok_d = sum(r["dec_loops"] for r in results) / max(1, tot_gen - N)
    out = {
        "label": label,
        "acc": round(corr / N * 100, 2),
        "correct": corr,
        "n": N,
        "non_cap_acc": round(nc_acc, 2),
        "cap_cnt": cap_cnt,
        "cap_pct": round(cap_cnt / N * 100, 2),
        "rep_cnt": rep_cnt,
        "rep_pct": round(rep_cnt / N * 100, 2),
        "mean_gen_len": round(tot_gen / N, 1),
        "median_gen_len": lens[N // 2],
        "p90_gen_len": lens[int(0.9 * N)],
        "median_total_len": tot_lens[N // 2],
        "p90_total_len": tot_lens[int(0.9 * N)],
        "tok_d": round(tok_d, 4),
        "step_d": round(step_d_sum / max(1, total_steps), 4),
        "total_work_M": round(tot_work / 1e6, 3),
        "work_per_correct": round(tot_work / max(1, corr), 1),
        "total_steps": total_steps,
        "wall_s": round(dt, 1),
        "rows": results,
    }
    print(f"  [{label:14s}] DONE acc={out['acc']:.2f}% ({corr}/{N}) | nc={out['non_cap_acc']:.2f}% | "
          f"cap={out['cap_pct']:.1f}% | rep={out['rep_pct']:.1f}% | med_tot={out['median_total_len']} | "
          f"tok_d={out['tok_d']:.3f} step_d={out['step_d']:.3f} | work={out['total_work_M']:.3f}M "
          f"w/ok={out['work_per_correct']:,.0f} | {dt:.1f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B-Thinking")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--shuffle_seed", type=int, default=-1, help="-1 keeps natural order")
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--num_pages", type=int, default=25000)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--arms", required=True, help="comma list e.g. adm_d3,adm_d2,dem_3to2_128,dem_3to2_256,dem_3to2_512,dem_3to2_1024")
    ap.add_argument("--out", required=True)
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

    max_seq = args.max_new_tokens + 1152
    core = PagedOuroCore(
        model, num_pages=args.num_pages, max_seq_len=max_seq, swap_pages=0, fa_version=3,
        buckets=tuple(sorted(set([1, 2, 4, 8, 16, 24, 32, 48, 64, args.batch_size]))),
    )

    items = a2.load_items("math500", 500)
    if args.shuffle_seed >= 0:
        rng = random.Random(args.shuffle_seed)
        idxs = list(range(len(items)))
        rng.shuffle(idxs)
        items = [items[i] for i in idxs[:args.n]]
    else:
        items = items[:args.n]
    prompts = [a2.fmt_prompt(tok, "math500", it["q"]) for it in items]
    pids = [tok(p, return_tensors="pt", add_special_tokens=False).input_ids[0].cuda() for p in prompts]
    eos_id = tok.eos_token_id
    print(f"Model={args.model} | n={len(items)} | B={args.batch_size} | cap={args.max_new_tokens} | "
          f"pages={args.num_pages} ({args.num_pages*core.bytes_per_page_all_layers/1024**3:.1f} GiB)", flush=True)

    arm_specs = {
        "full":         (4, 4, -1, 4),
        "adm_d3":       (3, 3, -1, 3),
        "adm_d2":       (2, 2, -1, 2),
        "dem_3to2_64":  (3, 3, 64, 2),
        "dem_3to2_128": (3, 3, 128, 2),
        "dem_3to2_256": (3, 3, 256, 2),
        "dem_3to2_512": (3, 3, 512, 2),
        "dem_3to2_1024":(3, 3, 1024, 2),
        "dem_3to2_2048":(3, 3, 2048, 2),
    }

    res = {"config": vars(args), "arms": {}}
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                res = json.load(f)
        except Exception:
            pass

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for name in [x.strip() for x in args.arms.split(",") if x.strip()]:
        if name in res["arms"]:
            print(f"  SKIP existing {name}", flush=True)
            continue
        pf, id_, t0, dto = arm_specs[name]
        r = run_eval_arm(core, tok, items, pids, args.batch_size, pf, id_, t0, dto, args.max_new_tokens, eos_id, name)
        res["arms"][name] = r
        with open(args.out, "w") as f:
            json.dump(res, f)

    # Summary & equal-compute comparison
    arms = res["arms"]
    if "adm_d3" in arms and "adm_d2" in arms:
        w3, c3 = arms["adm_d3"]["total_work_M"], arms["adm_d3"]["correct"]
        w2, c2 = arms["adm_d2"]["total_work_M"], arms["adm_d2"]["correct"]
        d3_ok = [r["ok"] for r in arms["adm_d3"]["rows"]]
        d2_ok = [r["ok"] for r in arms["adm_d2"]["rows"]]
        print(f"\n=== SUMMARY ({args.model}, n={args.n}, cap={args.max_new_tokens}) ===")
        print(f"  d3 vs d2: {arms['adm_d3']['acc']:.2f}% vs {arms['adm_d2']['acc']:.2f}% | work {w3:.3f}M vs {w2:.3f}M")
        for name, a in arms.items():
            if not name.startswith("dem_3to2_"):
                continue
            t0_v = int(name.split("_")[-1])
            wa, ca = a["total_work_M"], a["correct"]
            alpha = (wa - w2) / max(1e-9, (w3 - w2))
            cmix = alpha * c3 + (1 - alpha) * c2
            gain_pts = (ca - cmix) / args.n * 100.0
            a_ok = [r["ok"] for r in a["rows"]]
            m3 = mcnemar_exact(a_ok, d3_ok)
            m2 = mcnemar_exact(a_ok, d2_ok)
            pre = sum(x["token_ids"][:t0_v] == y["token_ids"][:t0_v] for x, y in zip(arms["adm_d3"]["rows"], a["rows"]))
            print(f"  {name:14s}: acc={a['acc']:.2f}% ({ca}/{args.n}) | work={wa:.3f}M | "
                  f"eq-comp mix({alpha*100:.1f}% d3)={cmix/args.n*100:.2f}% | GAIN={gain_pts:+.2f} pts | "
                  f"vs d3 +{m3[0]}/-{m3[1]}(p={m3[2]}) | vs d2 +{m2[0]}/-{m2[1]}(p={m2[2]}) | pre{t0_v}={pre}/{args.n}")
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
