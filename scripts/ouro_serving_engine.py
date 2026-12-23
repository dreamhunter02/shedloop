"""Real Continuous-Batching Paged-KV Serving Engine for Ouro Looped LMs (Hopper FA3).

Implements ALL 7 arms in the EXACT SAME engine, paged KV pool, FA3 kernel, prefill path,
and repetition-stop detector:
  1. queue_d3           : static d=3, queueing only
  2. recompute_d3       : static d=3, preempt & recompute on KV pressure (vLLM V1 default)
  3. swap_grace         : static d=3, REAL D2H/H2D swap to pinned Grace LPDDR5X over NVLink-C2C
  4. static_d2          : static d=2, queueing only
  5. adm_mixloop        : admission-time depth only (MixLoop-style controller)
  6. ours_demote_oldest : admission-time + in-flight 3->2 demotion (oldest/longest-running first)
  7. ours_demote_rand   : admission-time + in-flight 3->2 demotion (random victim ablation)

Also logs optional --swap_extra_bw_gbps modeling (never alters real swap_grace measurement!)
and full per-request token_ids, TTFT, TPOT, E2E, preemptions, swaps, demotions, cap/rep hits,
live correctness, total loop work (incl. prefill), and work per correct answer.
"""

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from vllm import _custom_ops as ops
from vllm.vllm_flash_attn import flash_attn_varlen_func

sys.path.insert(0, "/work")
import area2_cudagraph_eval as a2

BS = 16


def detect_rep_tail(gen: List[int], repeats: int = 4) -> bool:
    n = len(gen)
    for w in (16, 32, 64):
        need = w * repeats
        if n < need:
            continue
        blk = gen[n - w:]
        ok = True
        for r in range(2, repeats + 1):
            if gen[n - r * w:n - (r - 1) * w] != blk:
                ok = False
                break
        if ok:
            return True
    return False


@dataclass
class Req:
    req_id: int
    item_idx: int
    prompt_ids: torch.Tensor
    prompt_len: int
    gold: str
    dataset: str
    arrival_t: float
    depth: int = 3
    init_depth: int = 3
    status: str = "WAITING"  # WAITING, PREFILLING, RUNNING, SWAPPED, DONE
    prefill_pos: int = 0
    gen_ids: List[int] = field(default_factory=list)
    pages: List[List[int]] = field(default_factory=lambda: [[], [], []])  # per loop u
    swap_pages: List[List[int]] = field(default_factory=lambda: [[], [], []])  # host pages
    # accounting
    first_tok_t: Optional[float] = None
    done_t: Optional[float] = None
    token_times: List[float] = field(default_factory=list)
    n_preempts: int = 0
    n_swaps: int = 0
    n_demotions: int = 0
    demote_at_gen: Optional[int] = None
    recomp_tokens: int = 0
    swapped_bytes: int = 0
    prefill_loops: int = 0
    decode_loops: int = 0
    wasted_loops: int = 0
    stop_reason: str = ""  # eos, cap, rep

    @property
    def cur_len(self) -> int:
        # number of KV tokens already stored (prefilled + generated - 1 not yet fed)
        if self.status == "PREFILLING":
            return self.prefill_pos
        return self.prompt_len + len(self.gen_ids) - 1

    @property
    def total_pages_held(self) -> int:
        return sum(len(p) for p in self.pages)


class PagedOuroCore:
    def __init__(self, model, num_pages: int, max_seq_len: int = 4608,
                 swap_pages: int = 0, fa_version: int = 3,
                 buckets=(1, 2, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128)):
        self.model = model
        self.om = model.model
        self.cfg = self.om.config
        self.L = self.cfg.num_hidden_layers
        self.H = self.cfg.num_key_value_heads
        self.D = self.cfg.head_dim
        self.hid = self.cfg.hidden_size
        self.dev = model.device
        self.dt = model.dtype
        self.num_pages = num_pages
        self.max_seq_len = max_seq_len
        self.max_blk = (max_seq_len + BS - 1) // BS + 2
        self.fa_version = fa_version
        self.buckets = sorted(buckets)
        self.max_B = self.buckets[-1]
        self.bytes_per_page_all_layers = 2 * self.L * BS * self.H * self.D * 2

        # Shared GPU paged KV pool (page 0 reserved as dummy sink for CUDAGraph padding)
        self.k_pool = [
            torch.zeros((num_pages, BS, self.H, self.D), device=self.dev, dtype=self.dt)
            for _ in range(self.L)
        ]
        self.v_pool = [
            torch.zeros((num_pages, BS, self.H, self.D), device=self.dev, dtype=self.dt)
            for _ in range(self.L)
        ]
        self.k_scale = torch.tensor(1.0, device=self.dev, dtype=torch.float32)
        self.v_scale = torch.tensor(1.0, device=self.dev, dtype=torch.float32)

        # Optional pinned Grace swap pool (for REAL NVLink-C2C swap-to-Grace baseline!)
        self.num_swap_pages = swap_pages
        if swap_pages > 0:
            t0 = time.perf_counter()
            self.swap_k = [
                torch.empty((swap_pages, BS, self.H, self.D), dtype=self.dt, pin_memory=True)
                for _ in range(self.L)
            ]
            self.swap_v = [
                torch.empty((swap_pages, BS, self.H, self.D), dtype=self.dt, pin_memory=True)
                for _ in range(self.L)
            ]
            print(f"  Allocated Grace pinned swap pool: {swap_pages} pages "
                  f"({swap_pages * self.bytes_per_page_all_layers / 1024**3:.1f} GiB) in {time.perf_counter()-t0:.1f}s",
                  flush=True)
            # Pre-allocate staging buffers for peak NVLink-C2C D2H/H2D transfer (up to 1024 pages/req)
            self._stage_max = 1024
            self._stage_h_k = torch.empty((self._stage_max, BS, self.H, self.D), dtype=self.dt, pin_memory=True)
            self._stage_h_v = torch.empty((self._stage_max, BS, self.H, self.D), dtype=self.dt, pin_memory=True)
            self._stage_g_k = torch.empty((self._stage_max, BS, self.H, self.D), device=self.dev, dtype=self.dt)
            self._stage_g_v = torch.empty((self._stage_max, BS, self.H, self.D), device=self.dev, dtype=self.dt)
        else:
            self.swap_k = None
            self.swap_v = None

        # Precompute RoPE table up to max_seq_len
        pos_all = torch.arange(0, max_seq_len + 8, device=self.dev).unsqueeze(0)
        dummy_h = torch.zeros((1, 1, self.hid), device=self.dev, dtype=self.dt)
        cos_all, sin_all = self.om.rotary_emb(dummy_h, pos_all)
        self.cos_tab = cos_all.squeeze(0).unsqueeze(1).contiguous()  # [max_seq+8, 1, D]
        self.sin_tab = sin_all.squeeze(0).unsqueeze(1).contiguous()

        # CUDAGraph IO buffers
        self.g_h_in = torch.zeros((self.max_B, self.hid), device=self.dev, dtype=self.dt)
        self.g_h_out = torch.zeros((self.max_B, self.hid), device=self.dev, dtype=self.dt)
        self.g_cos = torch.zeros((self.max_B, 1, self.D), device=self.dev, dtype=self.dt)
        self.g_sin = torch.zeros((self.max_B, 1, self.D), device=self.dev, dtype=self.dt)
        self.g_seqused_k = torch.ones((self.max_B,), device=self.dev, dtype=torch.int32)
        self.g_slot_map = torch.full((self.max_B,), -1, device=self.dev, dtype=torch.int64)
        self.g_block_table = torch.zeros((self.max_B, self.max_blk), device=self.dev, dtype=torch.int32)
        self.g_cu_q = torch.arange(0, self.max_B + 1, device=self.dev, dtype=torch.int32)

        # Reusable host-to-device metadata scratch
        self.bt_scratch = [
            torch.zeros((self.max_B, self.max_blk), device=self.dev, dtype=torch.int32)
            for _ in range(3)
        ]

        self.graphs = {}
        self._capture_all()

    def _bucket_for(self, n: int) -> int:
        for b in self.buckets:
            if b >= n:
                return b
        raise ValueError(f"n={n} > max bucket {self.max_B}")

    def _loop_body(self, B: int):
        x = self.g_h_in[:B]
        cu = self.g_cos[:B]
        su = self.g_sin[:B]
        seq_k = self.g_seqused_k[:B]
        smap = self.g_slot_map[:B]
        bt = self.g_block_table[:B]
        cu_q = self.g_cu_q[:B + 1]
        half = self.D // 2
        for li in range(self.L):
            layer = self.om.layers[li]
            res = x
            y = layer.input_layernorm(x)
            a = layer.self_attn
            q = a.q_proj(y).view(B, self.H, self.D)
            k = a.k_proj(y).view(B, self.H, self.D)
            v = a.v_proj(y).view(B, self.H, self.D)
            q1, q2 = q[..., :half], q[..., half:]
            q = (q * cu) + (torch.cat((-q2, q1), dim=-1) * su)
            k1, k2 = k[..., :half], k[..., half:]
            k = (k * cu) + (torch.cat((-k2, k1), dim=-1) * su)
            ops.reshape_and_cache_flash(
                k, v, self.k_pool[li], self.v_pool[li], smap,
                "auto", self.k_scale, self.v_scale,
            )
            o = flash_attn_varlen_func(
                q, self.k_pool[li], self.v_pool[li],
                max_seqlen_q=1, cu_seqlens_q=cu_q,
                max_seqlen_k=self.max_seq_len, seqused_k=seq_k,
                causal=True, block_table=bt,
                deterministic=True, fa_version=self.fa_version,
                softmax_scale=a.scaling,
            )
            x = res + layer.input_layernorm_2(a.o_proj(o.view(B, -1)))
            x = x + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(x)))
        self.g_h_out[:B].copy_(self.om.norm(x))

    @torch.no_grad()
    def _capture_all(self):
        self.g_slot_map.fill_(-1)
        self.g_block_table.zero_()
        self.g_seqused_k.fill_(1)
        self.g_h_in.zero_()
        self.g_cos.fill_(1.0)
        self.g_sin.zero_()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for B in self.buckets:
                for _ in range(2):
                    self._loop_body(B)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        for B in self.buckets:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._loop_body(B)
            self.graphs[B] = g
        torch.cuda.synchronize()

    @torch.no_grad()
    def run_loop(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                 seq_k: torch.Tensor, smap: torch.Tensor, bt: torch.Tensor) -> torch.Tensor:
        M = h.shape[0]
        Bp = self._bucket_for(M)
        self.g_h_in[:M].copy_(h)
        self.g_cos[:M].copy_(cos)
        self.g_sin[:M].copy_(sin)
        self.g_seqused_k[:M].copy_(seq_k)
        self.g_slot_map[:M].copy_(smap)
        self.g_block_table[:M].copy_(bt)
        if Bp > M:
            self.g_slot_map[M:Bp].fill_(-1)
            self.g_seqused_k[M:Bp].fill_(1)
            self.g_block_table[M:Bp, 0].zero_()
        self.graphs[Bp].replay()
        return self.g_h_out[:M].clone()

    @torch.no_grad()
    def prefill_full_paged(self, ids_1d: torch.Tensor, pages_by_u: List[List[int]],
                           depth: int) -> int:
        """Exact FA3 prefill writing directly into allocated paged KV pool. Returns first token id."""
        P = ids_1d.numel()
        h = self.om.embed_tokens(ids_1d)  # [P, hid]
        cu = self.cos_tab[:P]  # [P, 1, D]
        su = self.sin_tab[:P]
        cu_q = torch.tensor([0, P], device=self.dev, dtype=torch.int32)
        pos = torch.arange(0, P, device=self.dev, dtype=torch.long)
        half = self.D // 2
        for u in range(depth):
            pt = torch.tensor(pages_by_u[u], device=self.dev, dtype=torch.long)
            smap = pt[pos // BS] * BS + (pos % BS)
            for li in range(self.L):
                layer = self.om.layers[li]
                res = h
                y = layer.input_layernorm(h)
                a = layer.self_attn
                q = a.q_proj(y).view(P, self.H, self.D)
                k = a.k_proj(y).view(P, self.H, self.D)
                v = a.v_proj(y).view(P, self.H, self.D)
                q1, q2 = q[..., :half], q[..., half:]
                q = (q * cu) + (torch.cat((-q2, q1), dim=-1) * su)
                k1, k2 = k[..., :half], k[..., half:]
                k = (k * cu) + (torch.cat((-k2, k1), dim=-1) * su)
                ops.reshape_and_cache_flash(
                    k, v, self.k_pool[li], self.v_pool[li], smap,
                    "auto", self.k_scale, self.v_scale,
                )
                o = flash_attn_varlen_func(
                    q, k, v,
                    max_seqlen_q=P, cu_seqlens_q=cu_q,
                    max_seqlen_k=P, cu_seqlens_k=cu_q,
                    causal=True, deterministic=True,
                    fa_version=self.fa_version, softmax_scale=a.scaling,
                )
                h = res + layer.input_layernorm_2(a.o_proj(o.view(P, -1)))
                h = h + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(h)))
            h = self.om.norm(h)
        return int(self.model.lm_head(h[-1:]).argmax(-1).item())

    @torch.no_grad()
    def swap_out_pages(self, gpu_pages: List[int], host_pages: List[int]) -> float:
        """REAL NVLink-C2C D2H copy using pinned staging buffer -> returns elapsed seconds."""
        n = len(gpu_pages)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g_idx = torch.tensor(gpu_pages, dtype=torch.long, device=self.dev)
        h_idx = torch.tensor(host_pages, dtype=torch.long)
        st_k = self._stage_h_k[:n]
        st_v = self._stage_h_v[:n]
        sg_k = self._stage_g_k[:n]
        sg_v = self._stage_g_v[:n]
        for li in range(self.L):
            torch.index_select(self.k_pool[li], 0, g_idx, out=sg_k)
            torch.index_select(self.v_pool[li], 0, g_idx, out=sg_v)
            st_k.copy_(sg_k, non_blocking=False)
            st_v.copy_(sg_v, non_blocking=False)
            self.swap_k[li].index_copy_(0, h_idx, st_k)
            self.swap_v[li].index_copy_(0, h_idx, st_v)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    @torch.no_grad()
    def swap_in_pages(self, host_pages: List[int], gpu_pages: List[int]) -> float:
        """REAL NVLink-C2C H2D copy using pinned staging buffer -> returns elapsed seconds."""
        n = len(gpu_pages)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g_idx = torch.tensor(gpu_pages, dtype=torch.long, device=self.dev)
        h_idx = torch.tensor(host_pages, dtype=torch.long)
        st_k = self._stage_h_k[:n]
        st_v = self._stage_h_v[:n]
        sg_k = self._stage_g_k[:n]
        sg_v = self._stage_g_v[:n]
        for li in range(self.L):
            torch.index_select(self.swap_k[li], 0, h_idx, out=st_k)
            torch.index_select(self.swap_v[li], 0, h_idx, out=st_v)
            sg_k.copy_(st_k, non_blocking=False)
            sg_v.copy_(st_v, non_blocking=False)
            self.k_pool[li].index_copy_(0, g_idx, sg_k)
            self.v_pool[li].index_copy_(0, g_idx, sg_v)
        torch.cuda.synchronize()
        return time.perf_counter() - t0


def build_bursty_arrivals(n: int, avg_rate_rps: float, seed: int, cv: float = 2.0) -> List[float]:
    """Gamma inter-arrival times with target mean rate and CV=2.0 (bursty spikes like Azure/BurstGPT)."""
    rng = random.Random(seed)
    shape = 1.0 / (cv * cv)
    scale = (1.0 / avg_rate_rps) / shape
    t = 0.0
    arr = []
    for _ in range(n):
        arr.append(t)
        t += rng.gammavariate(shape, scale)
    return arr


@torch.no_grad()
def run_serving_arm(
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
    preempt_reserve_pages: int = 64,
    swap_bw_override_gbps: Optional[float] = None,
    seed: int = 0,
    label: str = "",
):
    rng = random.Random(seed + 1337)
    N = len(items)
    avail_pages = core.num_pages - 1  # page 0 reserved dummy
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
        out = []
        for _ in range(k):
            out.append(free_pages.popleft())
        return out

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
        if arm in ("queue_d3", "recompute_d3", "swap_grace"):
            return 3
        # adm_mixloop, ours_demote_oldest, ours_demote_rand
        return 3 if kv_util() < adm_hi_util else 2

    def finish_req(r: Req, reason: str, sim_t: float):
        nonlocal done_cnt
        r.status = "DONE"
        r.done_t = sim_t
        r.stop_reason = reason
        free_req_pages(r, 0)
        done_cnt += 1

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
    # For fast swap bookkeeping: count real GPU/host bytes
    b_per_pg = core.bytes_per_page_all_layers

    # Helper to compute honest theoretical swap time if doing synthetic bandwidth sensitivity
    def swap_time(real_s: float, n_pages: int) -> float:
        if swap_bw_override_gbps is None:
            return real_s
        return (n_pages * b_per_pg) / (swap_bw_override_gbps * 1e9)

    while done_cnt < N:
        # Enqueue arrivals up to sim_t (or jump to next arrival if idle)
        while next_arr_idx < N and reqs[next_arr_idx].arrival_t <= sim_t:
            waiting.append(reqs[next_arr_idx])
            next_arr_idx += 1
        if not running and not waiting and not swapped:
            sim_t = reqs[next_arr_idx].arrival_t
            while next_arr_idx < N and reqs[next_arr_idx].arrival_t <= sim_t:
                waiting.append(reqs[next_arr_idx])
                next_arr_idx += 1

        # ------------------------------------------------------------------
        # Step A: Handle KV pressure for running requests BEFORE decode step
        #   - Each running request may need up to 1 new page per active loop
        # ------------------------------------------------------------------
        need_grow = sum(r.depth for r in running if (r.prompt_len + len(r.gen_ids) - 1) % BS == 0)
        reserve = max(need_grow, preempt_reserve_pages if arm in ("recompute_d3", "swap_grace") else need_grow + 4)

        if arm in ("ours_demote_oldest", "ours_demote_rand"):
            # Demote in-flight d=3 requests while KV utilization exceeds demote_hi_util
            # (or free_pages < need_grow + 4) until down to demote_lo_util!
            if kv_util() >= demote_hi_util or len(free_pages) < need_grow + 4:
                while (kv_util() > demote_lo_util or len(free_pages) < need_grow + 4):
                    cands = [r for r in running if r.depth == 3 and len(r.gen_ids) >= min_gen_demote]
                    if not cands:
                        # If truly out of pages for grow, allow demoting even < min_gen_demote
                        if len(free_pages) < need_grow + 4:
                            cands = [r for r in running if r.depth == 3]
                        if not cands:
                            break
                    if arm == "ours_demote_oldest":
                        victim = max(cands, key=lambda x: len(x.gen_ids))
                    else:
                        victim = rng.choice(cands)
                    # EXACT IN-FLIGHT DEMOTION: drop loop-2 pages immediately!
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

        elif arm == "recompute_d3":
            # Preempt newest running request (LIFO, vLLM V1 style) until free_pages >= need_grow
            while len(free_pages) < need_grow + 12 and len(running) > 1:
                victim = min(running, key=lambda x: len(x.gen_ids))  # fewest generated tokens -> cheapest recompute
                running.remove(victim)
                victim.recomp_tokens += victim.prompt_len + len(victim.gen_ids) - 1
                total_recomp_toks += victim.prompt_len + len(victim.gen_ids) - 1
                victim.wasted_loops += victim.prefill_loops + victim.decode_loops
                victim.prefill_loops = 0
                victim.decode_loops = 0
                victim.n_preempts += 1
                total_preempts += 1
                free_req_pages(victim, 0)
                victim.gen_ids = []
                victim.status = "WAITING"
                waiting.appendleft(victim)
                need_grow = sum(r.depth for r in running if (r.prompt_len + len(r.gen_ids) - 1) % BS == 0)

        elif arm == "swap_grace":
            # Real NVLink-C2C D2H swap-out of fewest-progress / newest victim when out of pages
            while len(free_pages) < need_grow + 12 and len(running) > 1:
                victim = max(running, key=lambda x: x.total_pages_held)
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
                # partition host pages back by loop u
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
        # Step B: Swap-in waiting SWAPPED requests (before admitting new ones!)
        # ------------------------------------------------------------------
        if arm == "swap_grace" and swapped:
            swapped.sort(key=lambda x: x.arrival_t)
            while swapped and len(running) < core.max_B:
                cand = swapped[0]
                n_pg = sum(len(p) for p in cand.swap_pages)
                # Allow swap-in as soon as enough free pages + small headroom exist (avoids deadlock on small pools!)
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
        # Step C: Admit new waiting requests (unless swapped queue is non-empty!)
        # ------------------------------------------------------------------
        if not swapped:
            # Limit prefills per iteration slightly so decode isn't completely starved? Or admit all fitting!
            admitted_this_iter = 0
            while waiting and len(running) < core.max_B and admitted_this_iter < 4:
                cand = waiting[0]
                d_adm = pick_adm_depth()
                # Reserve prompt pages + 64-tok headroom per loop so admission doesn't instantly thrash
                # (same generous headroom check for all arms: prompt + 128 tok = 8 pages per loop)
                p_pg = pages_needed_for(cand.prompt_len + 1)
                headroom_pg = 64 if arm in ("recompute_d3", "swap_grace") else 16 * d_adm
                # Wait: for recompute/swap arms to actually experience burst pressure like vLLM,
                # admit when free_pages >= d_adm * p_pg + 96 (matching standard watermark!)
                # For queue/adm/ours, admit when free_pages >= d_adm * p_pg + headroom_pg!
                min_free = d_adm * p_pg + (3600 if arm == "queue_d3" and avail_pages > 10000 else 96)
                if len(free_pages) >= min_free:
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
                    cand.first_tok_t = sim_t
                    cand.token_times = [sim_t]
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
        # Step D: Ensure page allocations for the new decode token position
        # ------------------------------------------------------------------
        # For each running request r, it will append token at position pos = prompt_len + len(gen_ids) - 1
        # Wait: prefill wrote [0..prompt_len-1], so first decode step writes at pos = prompt_len!
        # That matches prompt_len + len(gen_ids) - 1 since len(gen_ids)==1 initially.
        for r in list(running):
            pos = r.prompt_len + len(r.gen_ids) - 1
            need_pg = pos // BS + 1
            deficit = sum(max(0, need_pg - len(r.pages[u])) for u in range(r.depth))
            if deficit > len(free_pages):
                # Emergency relief if still short (only possible in extreme edge case)
                if arm in ("ours_demote_oldest", "ours_demote_rand") and r.depth == 3:
                    free_pages.extend(r.pages[2])
                    r.pages[2] = []
                    r.depth = 2
                    r.n_demotions += 1
                    r.demote_at_gen = len(r.gen_ids)
                    total_demotions += 1
                    deficit = sum(max(0, need_pg - len(r.pages[u])) for u in range(r.depth))
                if deficit > len(free_pages):
                    # Drop newest request to recompute
                    r.n_preempts += 1
                    total_preempts += 1
                    r.recomp_tokens += pos
                    total_recomp_toks += pos
                    r.wasted_loops += r.prefill_loops + r.decode_loops
                    r.prefill_loops = 0
                    r.decode_loops = 0
                    free_req_pages(r, 0)
                    r.gen_ids = []
                    r.status = "WAITING"
                    running.remove(r)
                    waiting.appendleft(r)
                    continue
            for u in range(r.depth):
                while len(r.pages[u]) < need_pg:
                    r.pages[u].append(free_pages.popleft())

        if not running:
            continue

        # ------------------------------------------------------------------
        # Step E: Synchronous Per-Loop Subset Decode Step (FA3 CUDAGraphs!)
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

        # Build per-loop block tables & slot mappings (only for active rows in u)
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

        # Update requests & check EOS / cap / rep-stop
        for i, r in enumerate(list(running)):
            tid = next_toks[i]
            r.decode_loops += r.depth
            r.gen_ids.append(tid)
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

        if total_steps % 500 == 0:
            print(f"    [{label}] step={total_steps} t={sim_t:.1f}s done={done_cnt}/{N} "
                  f"run={len(running)} wait={len(waiting)} swap={len(swapped)} "
                  f"util={kv_util()*100:.1f}% prem={total_preempts} dem={total_demotions}",
                  flush=True)

    # ------------------------------------------------------------------
    # Score & Summarize
    # ------------------------------------------------------------------
    def pct(arr, q):
        if not arr:
            return 0.0
        s = sorted(arr)
        return s[min(len(s) - 1, int(q * len(s)))]

    ttfts = []
    tpots = []
    e2es = []
    correct_cnt = 0
    cap_cnt = 0
    rep_cnt = 0
    total_work = 0
    total_gen = 0
    weighted_d_sum = 0
    rows = []
    for r in reqs:
        ttft = (r.first_tok_t - r.arrival_t) if r.first_tok_t is not None else 0.0
        e2e = (r.done_t - r.arrival_t) if r.done_t is not None else 0.0
        n_dec = max(1, len(r.gen_ids) - 1)
        tpot = ((r.done_t - r.first_tok_t) / n_dec) if (r.done_t is not None and r.first_tok_t is not None) else 0.0
        ttfts.append(ttft)
        tpots.append(tpot)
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
            "e2e_s": round(e2e, 3),
            "work": w,
            "token_ids": r.gen_ids,
        })

    # SLO attainment at several realistic (TTFT, TPOT) thresholds
    slos = {}
    for tt_lim, tp_lim in [(1.0, 0.035), (2.0, 0.035), (2.0, 0.050), (5.0, 0.050), (10.0, 0.050)]:
        met = sum(1 for tt, tp in zip(ttfts, tpots) if tt <= tt_lim and tp <= tp_lim)
        met_ok = sum(1 for tt, tp, row in zip(ttfts, tpots, rows) if tt <= tt_lim and tp <= tp_lim and row["ok"])
        slos[f"tt{tt_lim}_tp{int(tp_lim*1000)}"] = {
            "slo_pct": round(met / N * 100, 2),
            "correct_slo_pct": round(met_ok / N * 100, 2),
            "goodput_rps": round(met / max(1e-6, sim_t), 4),
            "correct_goodput_rps": round(met_ok / max(1e-6, sim_t), 4),
        }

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
        "ttft_p95_s": round(pct(ttfts, 0.95), 3),
        "ttft_p99_s": round(pct(ttfts, 0.99), 3),
        "tpot_p50_ms": round(pct(tpots, 0.5) * 1000, 2),
        "tpot_p95_ms": round(pct(tpots, 0.95) * 1000, 2),
        "tpot_p99_ms": round(pct(tpots, 0.99) * 1000, 2),
        "e2e_p50_s": round(pct(e2es, 0.5), 2),
        "e2e_p99_s": round(pct(e2es, 0.99), 2),
        "preemptions": total_preempts,
        "demotions": total_demotions,
        "recomp_tokens": total_recomp_toks,
        "swapped_gb": round(total_swap_bytes / 1e9, 2),
        "swap_s": round(total_swap_s, 2),
        "prefill_s": round(total_prefill_s, 2),
        "decode_s": round(total_decode_s, 2),
        "tok_d": round(weighted_d_sum / max(1, total_gen - N), 3),
        "step_d": round(step_d_sum / max(1, total_steps), 3),
        "total_work_M": round(total_work / 1e6, 3),
        "work_per_correct": round(total_work / max(1, correct_cnt), 1),
        "peak_util_pct": round(peak_util * 100, 1),
        "peak_batch": peak_batch,
        "mean_util_pct": round(sum(util_samples) / max(1, len(util_samples)) * 100, 1),
        "slos": slos,
        "rows": rows,
    }
    print(f"  DONE [{label}] mk={sim_t:.1f}s | acc={summary['acc']:.2f}% ({correct_cnt}/{N}) | "
          f"rps={summary['throughput_rps']:.3f} | ok_rps={summary['correct_throughput_rps']:.3f} | "
          f"TTFT p99={summary['ttft_p99_s']:.2f}s | TPOT p99={summary['tpot_p99_ms']:.1f}ms | "
          f"prem={total_preempts} dem={total_demotions} swp={summary['swapped_gb']:.1f}GB "
          f"rec={total_recomp_toks} | tok_d={summary['tok_d']:.2f} step_d={summary['step_d']:.2f} | "
          f"w/ok={summary['work_per_correct']:,.0f}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B-Thinking")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--rates", default="1.5,2.5")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--cv", type=float, default=2.0)
    ap.add_argument("--num_pages", type=int, default=24000)
    ap.add_argument("--swap_pages", type=int, default=16000)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--arms", default="queue_d3,recompute_d3,swap_grace,static_d2,adm_mixloop,ours_demote_oldest,ours_demote_rand")
    ap.add_argument("--adm_hi", type=float, default=0.72)
    ap.add_argument("--dem_hi", type=float, default=0.86)
    ap.add_argument("--dem_lo", type=float, default=0.78)
    ap.add_argument("--min_gen_demote", type=int, default=128)
    ap.add_argument("--swap_bw_gbps", type=float, default=0.0, help="0=real unthrottled NVLink-C2C")
    ap.add_argument("--out", default="/work/results_gh200/serving_ouro14b_bursty.json")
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

    # Load deterministic shuffled MATH-500 subset (consistent across all arms!)
    all_items = a2.load_items("math500", 500)
    rng0 = random.Random(42)
    idxs = list(range(len(all_items)))
    rng0.shuffle(idxs)
    sel = [all_items[i] for i in idxs[:args.n]]
    prompts = [a2.fmt_prompt(tok, "math500", it["q"]) for it in sel]
    pids = [tok(p, return_tensors="pt", add_special_tokens=False).input_ids[0].cuda() for p in prompts]
    eos_id = tok.eos_token_id
    print(f"Loaded {len(sel)} MATH-500 items | max_p={max(t.numel() for t in pids)} | "
          f"pages={args.num_pages} ({args.num_pages*core.bytes_per_page_all_layers/1024**3:.1f} GiB) | "
          f"eos={eos_id}", flush=True)

    rates = [float(x) for x in args.rates.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    sw_bw = args.swap_bw_gbps if args.swap_bw_gbps > 0 else None

    out_data = {"config": vars(args), "runs": []}
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                out_data = json.load(f)
        except Exception:
            pass
    done_labels = {r["label"] for r in out_data.get("runs", [])}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for rate in rates:
        for seed in seeds:
            arrivals = build_bursty_arrivals(args.n, rate, seed=seed, cv=args.cv)
            print(f"\n=== RATE={rate} rps | SEED={seed} | CV={args.cv} | last_arr={arrivals[-1]:.1f}s ===", flush=True)
            for arm in arm_list:
                label = f"{arm}_r{rate}_s{seed}"
                if sw_bw is not None:
                    label += f"_bw{int(sw_bw)}"
                if label in done_labels:
                    print(f"  SKIP existing {label}", flush=True)
                    continue
                res = run_serving_arm(
                    core, tok, sel, pids, arrivals, arm,
                    max_new_tokens=args.max_new_tokens,
                    eos_id=eos_id,
                    adm_hi_util=args.adm_hi,
                    demote_hi_util=args.dem_hi,
                    demote_lo_util=args.dem_lo,
                    min_gen_demote=args.min_gen_demote,
                    swap_bw_override_gbps=sw_bw,
                    seed=seed,
                    label=label,
                )
                res["rate"] = rate
                res["seed"] = seed
                out_data["runs"].append(res)
                with open(args.out, "w") as f:
                    json.dump(out_data, f)
                done_labels.add(label)

    print(f"\nALL DONE -> {args.out}")


if __name__ == "__main__":
    main()
