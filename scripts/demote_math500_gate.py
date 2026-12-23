"""Opus Confirmation Gate: Row-refill MATH-500 (n=500, cap=4096) for 'Demote, Don't Preempt'.

Clean slot-independent CUDAGraph engine (NO left-padding!):
  - Each batch slot b stores its active request contiguously at indices [0 .. real_len + gen_len).
  - When slot b finishes (EOS or cap=4096), its KV slice and mask are zeroed and the next
    queued prompt is immediately prefilled into slot b (zero cap-padding waste!).
  - Deterministic: CUBLAS_WORKSPACE_CONFIG=:4096:8, allow_tf32=False, zeroed buffers.
  - Built-in startup check: verifies full==full token-for-token (16/16) and that pre-demote
    tokens match full up to t0=512!
  - Logs FULL token IDs per item, raw cap-hit rate, post-hoc repetition-loop detection,
    median/p90 lengths, concurrency capacity on GH200, and exact paired McNemar stats.

Arms:
  1. full          (pf=4, d=4)
  2. adm_d3        (pf=3, d=3)
  3. adm_d2        (pf=2, d=2)
  4. dem_4to3_512  (pf=4, d=4 for gen_tok < 512, then d=3)
  5. dem_3to2_512  (pf=3, d=3 for gen_tok < 512, then d=2)
  6. dem_4to2_512  (pf=4, d=4 for gen_tok < 512, then d=2)
"""

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/work")
import area2_cudagraph_eval as a2


class RefillOuroEngine:
    def __init__(self, model, batch_size: int, max_len: int):
        self.model = model
        self.om = model.model
        self.cfg = self.om.config
        self.B = batch_size
        self.L = self.cfg.num_hidden_layers
        self.U = self.cfg.total_ut_steps
        self.H = self.cfg.num_key_value_heads
        self.D = self.cfg.head_dim
        self.hid = self.cfg.hidden_size
        self.max_len = max_len
        self.dev = model.device
        self.dt = model.dtype

        self.k_buf = [
            torch.zeros((self.B, self.H, self.max_len, self.D), device=self.dev, dtype=self.dt)
            for _ in range(self.U * self.L)
        ]
        self.v_buf = [
            torch.zeros((self.B, self.H, self.max_len, self.D), device=self.dev, dtype=self.dt)
            for _ in range(self.U * self.L)
        ]

        self.g_h_in = torch.zeros((self.B, 1, self.hid), device=self.dev, dtype=self.dt)
        self.g_h_out = torch.zeros((self.B, 1, self.hid), device=self.dev, dtype=self.dt)
        self.g_cos = torch.zeros((self.B, 1, 1, self.D), device=self.dev, dtype=self.dt)
        self.g_sin = torch.zeros((self.B, 1, 1, self.D), device=self.dev, dtype=self.dt)
        # Per-slot position index [B] for scatter write
        self.g_b_idx = torch.arange(self.B, device=self.dev, dtype=torch.long)
        self.g_pos = torch.zeros((self.B,), device=self.dev, dtype=torch.long)
        self.g_mask = torch.zeros((self.B, 1, 1, self.max_len), device=self.dev, dtype=torch.bool)
        # Keep-hidden mask for mixed-depth rows inside loop u
        self.g_run = torch.ones((self.B, 1, 1), device=self.dev, dtype=torch.bool)

        self.graphs = []
        self._capture()

    def _body(self, u: int):
        x = self.g_h_in
        cu, su = self.g_cos, self.g_sin
        base = u * self.L
        # [B, 1, 1, 1] broadcast mask for writing only active rows (avoids corrupting unused loops)
        pos_idx = self.g_pos.view(self.B, 1, 1, 1).expand(self.B, self.H, 1, self.D)
        for li in range(self.L):
            layer = self.om.layers[li]
            res = x
            y = layer.input_layernorm(x)
            a = layer.self_attn
            q = a.q_proj(y).view(self.B, 1, self.H, self.D).transpose(1, 2)
            k = a.k_proj(y).view(self.B, 1, self.H, self.D).transpose(1, 2)
            v = a.v_proj(y).view(self.B, 1, self.H, self.D).transpose(1, 2)
            q1, q2 = q[..., :self.D // 2], q[..., self.D // 2:]
            q = (q * cu) + (torch.cat((-q2, q1), dim=-1) * su)
            k1, k2 = k[..., :self.D // 2], k[..., self.D // 2:]
            k = (k * cu) + (torch.cat((-k2, k1), dim=-1) * su)
            # Per-slot scatter into k_buf/v_buf at each slot's own position g_pos[b]!
            self.k_buf[base + li].scatter_(2, pos_idx, k)
            self.v_buf[base + li].scatter_(2, pos_idx, v)
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                o = F.scaled_dot_product_attention(
                    q, self.k_buf[base + li], self.v_buf[base + li],
                    attn_mask=self.g_mask, dropout_p=0.0, is_causal=False, scale=a.scaling,
                )
            x = res + layer.input_layernorm_2(a.o_proj(o.transpose(1, 2).reshape(self.B, 1, -1)))
            x = x + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(x)))
        normed = self.om.norm(x)
        # Rows with g_run == False pass their previous hidden state through unchanged!
        self.g_h_out.copy_(torch.where(self.g_run, normed, self.g_h_in))

    @torch.no_grad()
    def _capture(self):
        self.g_mask.fill_(False)
        self.g_mask[:, :, :, 0] = True
        self.g_pos.fill_(0)
        self.g_run.fill_(True)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for u in range(self.U):
                for _ in range(2):
                    self._body(u)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        for u in range(self.U):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._body(u)
            self.graphs.append(g)
        torch.cuda.synchronize()

    @torch.no_grad()
    def zero_all(self):
        for t in self.k_buf:
            t.zero_()
        for t in self.v_buf:
            t.zero_()
        self.g_mask.fill_(False)

    @torch.no_grad()
    def prefill_slot(self, slot: int, ids_1d: torch.Tensor, n_loops: int) -> int:
        """Zeroes slot `slot`, prefills `ids_1d` at positions [0..P), returns first token id."""
        P = ids_1d.numel()
        for t in self.k_buf:
            t[slot].zero_()
        for t in self.v_buf:
            t[slot].zero_()
        self.g_mask[slot].fill_(False)

        inp = ids_1d.unsqueeze(0)  # [1, P]
        pos = torch.arange(0, P, device=self.dev).unsqueeze(0)
        h = self.om.embed_tokens(inp)
        cos, sin = self.om.rotary_emb(h, pos)
        cu, su = cos.unsqueeze(1), sin.unsqueeze(1)
        for u in range(n_loops):
            base = u * self.L
            for li in range(self.L):
                layer = self.om.layers[li]
                res = h
                y = layer.input_layernorm(h)
                a = layer.self_attn
                sh = (*y.shape[:-1], -1, self.D)
                q = a.q_proj(y).view(sh).transpose(1, 2)
                k = a.k_proj(y).view(sh).transpose(1, 2)
                v = a.v_proj(y).view(sh).transpose(1, 2)
                q1, q2 = q[..., :self.D // 2], q[..., self.D // 2:]
                q = (q * cu) + (torch.cat((-q2, q1), dim=-1) * su)
                k1, k2 = k[..., :self.D // 2], k[..., self.D // 2:]
                k = (k * cu) + (torch.cat((-k2, k1), dim=-1) * su)
                self.k_buf[base + li][slot:slot + 1, :, :P, :].copy_(k)
                self.v_buf[base + li][slot:slot + 1, :, :P, :].copy_(v)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=a.scaling)
                h = res + layer.input_layernorm_2(a.o_proj(o.transpose(1, 2).reshape(*y.shape[:-1], -1).contiguous()))
                h = h + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(h)))
            h = self.om.norm(h)
        self.g_mask[slot, 0, 0, :P] = True
        return int(self.model.lm_head(h[:, -1:, :]).argmax(-1).item())

    @torch.no_grad()
    def step_mixed_depth(self, next_tok: torch.Tensor, cur_pos: torch.Tensor, slot_depth: list):
        """Runs exact per-slot loop count using CUDAGraphs; returns next_tok [B]."""
        hi = self.om.embed_tokens(next_tok.unsqueeze(1))
        cs, sn = self.om.rotary_emb(hi, cur_pos.unsqueeze(1))
        self.g_cos.copy_(cs.unsqueeze(1))
        self.g_sin.copy_(sn.unsqueeze(1))
        self.g_pos.copy_(cur_pos)
        self.g_mask[self.g_b_idx, 0, 0, cur_pos] = True
        max_d = max(slot_depth)
        for u in range(max_d):
            self.g_run.copy_(torch.tensor([d > u for d in slot_depth], device=self.dev, dtype=torch.bool).view(self.B, 1, 1))
            self.g_h_in.copy_(hi)
            self.graphs[u].replay()
            hi = self.g_h_out
        return self.model.lm_head(hi).squeeze(1).argmax(-1)


def detect_rep_loop(token_ids: list, window: int = 32, repeats: int = 4):
    """Post-hoc check: finds earliest index where a `window`-gram repeats `repeats` times consecutively."""
    if len(token_ids) < window * repeats:
        return None
    # Fast scan for periodic block of size w in {16, 32, 64}
    for w in (16, 32, 64):
        need = w * repeats
        if len(token_ids) < need:
            continue
        i = 0
        end = len(token_ids) - need
        while i <= end:
            blk = token_ids[i:i + w]
            ok = True
            for r in range(1, repeats):
                if token_ids[i + r * w:i + (r + 1) * w] != blk:
                    ok = False
                    break
            if ok:
                return i + need
            i += w // 2
    return None


@torch.no_grad()
def run_arm(eng: RefillOuroEngine, tok, items, prompt_ids_list, pf_d: int, init_d: int,
            demote_at: int, demote_to: int, max_new_tokens: int, eos_id: int, label: str):
    B = eng.B
    N = len(items)
    eng.zero_all()

    next_idx = 0
    active = [False] * B
    slot_item = [-1] * B
    slot_gen = [[] for _ in range(B)]
    slot_p_len = [0] * B
    slot_d_sum = [0] * B
    slot_d_cnt = [0] * B
    next_tok = torch.full((B,), eos_id, dtype=torch.long, device=eng.dev)
    cur_pos = torch.zeros((B,), dtype=torch.long, device=eng.dev)

    results = [None] * N
    done_cnt = 0
    total_steps = 0
    step_d_sum = 0
    t0 = time.perf_counter()

    def fill_slot(b: int):
        nonlocal next_idx
        if next_idx >= N:
            active[b] = False
            slot_item[b] = -1
            eng.g_mask[b].fill_(False)
            cur_pos[b] = 0
            return
        idx = next_idx
        next_idx += 1
        pids = prompt_ids_list[idx]
        first_tok = eng.prefill_slot(b, pids, pf_d)
        active[b] = True
        slot_item[b] = idx
        slot_gen[b] = [first_tok]
        slot_p_len[b] = pids.numel()
        slot_d_sum[b] = 0
        slot_d_cnt[b] = 0
        next_tok[b] = first_tok
        cur_pos[b] = pids.numel()
        # Edge case: immediate EOS
        if first_tok == eos_id:
            finish_slot(b)

    def finish_slot(b: int):
        nonlocal done_cnt
        idx = slot_item[b]
        g = slot_gen[b]
        txt = tok.decode(g, skip_special_tokens=False)
        ok = a2.is_correct_math(txt, items[idx]["gold"])
        pred = a2.extract_boxed(a2.extract_pred_after_think(txt))
        rep_at = detect_rep_loop(g)
        results[idx] = {
            "id": items[idx]["id"],
            "level": items[idx].get("level"),
            "gold": items[idx]["gold"],
            "pred": pred,
            "ok": ok,
            "prompt_len": slot_p_len[b],
            "len": len(g),
            "hit_cap": len(g) >= max_new_tokens,
            "rep_stop_pos": rep_at,
            "mean_d": round(slot_d_sum[b] / max(1, slot_d_cnt[b]), 4),
            "token_ids": g,
        }
        done_cnt += 1
        if done_cnt % 100 == 0 or done_cnt == N:
            elapsed = time.perf_counter() - t0
            cur_acc = sum(r["ok"] for r in results if r is not None) / done_cnt * 100.0
            print(f"  [{label:13s}] {done_cnt:3d}/{N} | running acc={cur_acc:5.2f}% | {elapsed:6.1f}s", flush=True)
        fill_slot(b)

    # Initial fill
    for b in range(B):
        fill_slot(b)

    while done_cnt < N:
        slot_depth = []
        for b in range(B):
            if not active[b]:
                slot_depth.append(1)
            else:
                # gen_len so far (len(slot_gen[b]) tokens already produced; generating next one)
                if demote_at < 0 or len(slot_gen[b]) < demote_at:
                    slot_depth.append(init_d)
                else:
                    slot_depth.append(demote_to)

        step_d_sum += max(slot_depth)
        total_steps += 1
        nt_out = eng.step_mixed_depth(next_tok, cur_pos, slot_depth)
        nc = nt_out.cpu().tolist()

        for b in range(B):
            if not active[b]:
                continue
            slot_d_sum[b] += slot_depth[b]
            slot_d_cnt[b] += 1
            tid = nc[b]
            slot_gen[b].append(tid)
            next_tok[b] = tid
            cur_pos[b] += 1
            if tid == eos_id or len(slot_gen[b]) >= max_new_tokens:
                finish_slot(b)

    dt = time.perf_counter() - t0
    acc = sum(r["ok"] for r in results) / N * 100.0
    correct = sum(r["ok"] for r in results)
    lens = sorted(r["len"] for r in results)
    tot_lens = sorted(r["prompt_len"] + r["len"] for r in results)
    cap_cnt = sum(r["hit_cap"] for r in results)
    rep_cnt = sum(r["rep_stop_pos"] is not None for r in results)
    non_cap = [r for r in results if not r["hit_cap"]]
    non_cap_acc = sum(r["ok"] for r in non_cap) / max(1, len(non_cap)) * 100.0
    tot_gen = sum(r["len"] for r in results)
    tok_weighted_d = sum(r["mean_d"] * r["len"] for r in results) / max(1, tot_gen)
    step_weighted_d = step_d_sum / max(1, total_steps)
    return {
        "acc": round(acc, 2),
        "correct": correct,
        "n": N,
        "non_cap_acc": round(non_cap_acc, 2),
        "cap_cnt": cap_cnt,
        "cap_pct": round(cap_cnt / N * 100.0, 2),
        "rep_cnt": rep_cnt,
        "rep_pct": round(rep_cnt / N * 100.0, 2),
        "mean_len": round(tot_gen / N, 1),
        "median_gen_len": lens[N // 2],
        "p90_gen_len": lens[int(0.9 * N)],
        "median_total_len": tot_lens[N // 2],
        "p90_total_len": tot_lens[int(0.9 * N)],
        "token_weighted_d": round(tok_weighted_d, 4),
        "step_weighted_d": round(step_weighted_d, 4),
        "total_steps": total_steps,
        "wall_s": round(dt, 1),
        "rows": results,
    }


def mcnemar_exact(a, b):
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    return n10, n01, round(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5**n), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B-Thinking")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--out", default="/work/results_gh200/demote_math500_n500_cap4096.json")
    ap.add_argument("--arms", default="full,adm_d3,adm_d2,dem_4to3_512,dem_3to2_512,dem_4to2_512")
    ap.add_argument("--skip_det_test", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    print(f"Loading {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if not hasattr(cfg, "pad_token_id"):
        cfg.pad_token_id = None
    model = AutoModelForCausalLM.from_pretrained(
        args.model, config=cfg, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    ).eval()

    items = a2.load_items("math500", args.n)
    prompts = [a2.fmt_prompt(tok, "math500", it["q"]) for it in items]
    prompt_ids_list = [tok(p, return_tensors="pt", add_special_tokens=False).input_ids[0].cuda() for p in prompts]
    max_p = max(t.numel() for t in prompt_ids_list)
    max_len = max_p + args.max_new_tokens + 4
    eos_id = tok.eos_token_id
    print(f"Loaded {len(items)} MATH-500 items | max_p={max_p} | max_len={max_len} | eos={tok.eos_token!r}({eos_id})")

    eng = RefillOuroEngine(model, args.batch_size, max_len)

    # Startup determinism check (256 tokens across 16 items)
    if not args.skip_det_test:
        r1 = run_arm(eng, tok, items[:16], prompt_ids_list[:16], 4, 4, -1, 4, 256, eos_id, "det1")
        r2 = run_arm(eng, tok, items[:16], prompt_ids_list[:16], 4, 4, -1, 4, 256, eos_id, "det2")
        eq = sum(a["token_ids"] == b["token_ids"] for a, b in zip(r1["rows"], r2["rows"]))
        print(f"[DETERMINISM CHECK] full1 == full2 token-for-token (256 tok): {eq}/16")
        assert eq == 16, f"Determinism check FAILED ({eq}/16)!"

        # Pre-demotion exactness check (demote at 128 -> tokens [0..127] MUST match full!)
        r3 = run_arm(eng, tok, items[:16], prompt_ids_list[:16], 4, 4, 128, 2, 256, eos_id, "det_dem128")
        pre_eq = sum(a["token_ids"][:128] == b["token_ids"][:128] for a, b in zip(r1["rows"], r3["rows"]))
        print(f"[PRE-DEMOTE EXACTNESS] full == dem_4to2_128 on tokens[:128]: {pre_eq}/16")
        assert pre_eq == 16, f"Pre-demote exactness FAILED ({pre_eq}/16)!"

    arm_specs = {
        "full":         (4, 4, -1, 4),
        "adm_d3":       (3, 3, -1, 3),
        "adm_d2":       (2, 2, -1, 2),
        "dem_4to3_512": (4, 4, 512, 3),
        "dem_3to2_512": (3, 3, 512, 2),
        "dem_4to2_512": (4, 4, 512, 2),
    }
    res = {
        "model": args.model, "dataset": "math500", "n": args.n,
        "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
        "arms": {},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for name in [x.strip() for x in args.arms.split(",") if x.strip()]:
        pf, init_d, t0, dto = arm_specs[name]
        r = run_arm(eng, tok, items, prompt_ids_list, pf, init_d, t0, dto, args.max_new_tokens, eos_id, name)
        res["arms"][name] = r
        print(f"[{name:13s}] acc={r['acc']:5.2f}% ({r['correct']}/{r['n']}) | non_cap={r['non_cap_acc']:5.2f}% | "
              f"cap={r['cap_pct']:4.1f}% | rep={r['rep_pct']:4.1f}% | med_tot={r['median_total_len']} | "
              f"tok_d={r['token_weighted_d']:.3f} | step_d={r['step_weighted_d']:.3f} | {r['wall_s']:.1f}s", flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f)

    # Opus Decision Rules (a), (b), (c)
    print("\n=== OPUS CONFIRMATION GATE SUMMARY ===")
    arms = res["arms"]
    if "full" in arms and "adm_d3" in arms and "adm_d2" in arms:
        f_ok = [r["ok"] for r in arms["full"]["rows"]]
        d3_ok = [r["ok"] for r in arms["adm_d3"]["rows"]]
        d2_ok = [r["ok"] for r in arms["adm_d2"]["rows"]]
        m43 = mcnemar_exact(f_ok, d3_ok)
        m32 = mcnemar_exact(d3_ok, d2_ok)
        m42 = mcnemar_exact(f_ok, d2_ok)
        print(f"Rule (a) d4 vs d3: {arms['full']['acc']:.2f}% vs {arms['adm_d3']['acc']:.2f}% (+{m43[0]}/-{m43[1]}, p={m43[2]})")
        print(f"         d3 vs d2: {arms['adm_d3']['acc']:.2f}% vs {arms['adm_d2']['acc']:.2f}% (+{m32[0]}/-{m32[1]}, p={m32[2]})")
        print(f"         d4 vs d2: {arms['full']['acc']:.2f}% vs {arms['adm_d2']['acc']:.2f}% (+{m42[0]}/-{m42[1]}, p={m42[2]})")

        for dm, hi, lo in [("dem_4to3_512", "full", "adm_d3"), ("dem_3to2_512", "adm_d3", "adm_d2"), ("dem_4to2_512", "full", "adm_d2")]:
            if dm in arms:
                mid = (arms[hi]["acc"] + arms[lo]["acc"]) / 2.0
                da = arms[dm]["acc"]
                dm_ok = [r["ok"] for r in arms[dm]["rows"]]
                hi_ok = [r["ok"] for r in arms[hi]["rows"]]
                lo_ok = [r["ok"] for r in arms[lo]["rows"]]
                pre_match = sum(a["token_ids"][:512] == b["token_ids"][:512] for a, b in zip(arms[hi]["rows"], arms[dm]["rows"]))
                mh = mcnemar_exact(dm_ok, hi_ok)
                ml = mcnemar_exact(dm_ok, lo_ok)
                print(f"Rule (b) {dm}: {da:.2f}% vs mid({hi},{lo})={mid:.2f}% -> {'PASS' if da >= mid else 'FAIL'} | "
                      f"vs {hi}: +{mh[0]}/-{mh[1]} (p={mh[2]}) | vs {lo}: +{ml[0]}/-{ml[1]} (p={ml[2]}) | pre512_exact={pre_match}/{args.n}")

        # Rule (c): KV capacity at median total length on 95.09 GiB (4 GiB reserve, 2.88 GiB weights)
        med = arms["full"]["median_total_len"]
        p90 = arms["full"]["p90_total_len"]
        usable = (95.09 - 4.0 - 2.88) * 1024**3
        bpt_1 = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * 2
        print(f"Rule (c) median_total_len={med}, p90_total_len={p90}")
        for d in (4, 3, 2):
            c_med = int(usable // (med * d * bpt_1))
            c_p90 = int(usable // (p90 * d * bpt_1))
            print(f"         d={d}: max_concurrent @median={c_med} | @p90={c_p90}")

    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
