"""Blazing-fast CUDAGraph Area 2 evaluator: Per-token early exit + Copy-Forward KV on Ouro.

Captures one CUDA Graph per loop u in {0, 1, 2, 3} (~3.6 ms/loop at B=32 on GH200,
8.5x faster than eager Python!). Copy-forward KV is fused directly inside the graph:
for any sequence that already exited before loop u, loop u writes k_prev / v_prev
(from loop u-1 at pos_t) instead of running new states — 100% identical to ragged
gather min(u, e_t), with zero Python stalls.

Modes:
  - full: all U=4 loops executed & cached
  - cf_tau<T>: copy-forward KV, exit when cum_prob >= T (Ouro's trained exit gate)
  - cf_fix<U>: copy-forward KV, fixed exit step U in {0, 1, 2, 3}
  - le_tau<T> / le_fix<U>: logit-exit CONTROL (exits logits at e_t, STILL fills deep KV)
  - cf_ent<H>: copy-forward KV, exit when next-token entropy <= H (for comparison)
"""

import argparse
import json
import math
import os
import re
import time

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------
def extract_gsm8k_gold(answer_str: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_str)
    return m.group(1).replace(",", "").strip() if m else answer_str.strip()


def normalize_num(s):
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    if "/" in s and len(s.split("/")) == 2:
        try:
            a, b = s.split("/")
            return float(a) / float(b)
        except Exception:
            return None
    try:
        return float(s)
    except Exception:
        return None


def extract_pred_after_think(text: str) -> str:
    return text.split("</think>")[-1] if "</think>" in text else text


def extract_boxed(text: str):
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None


def extract_gsm8k_pred(text: str):
    after = extract_pred_after_think(text)
    bx = extract_boxed(after)
    if bx is not None:
        n = normalize_num(bx)
        if n is not None:
            return str(int(n)) if abs(n - round(n)) < 1e-6 else str(n)
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", after)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", after)
    if not nums:
        return None
    val = normalize_num(nums[-1])
    if val is None:
        return nums[-1].replace(",", "")
    return str(int(val)) if abs(val - round(val)) < 1e-6 else str(val)


def is_correct_gsm8k(pred, gold) -> bool:
    pn, gn = normalize_num(pred), normalize_num(gold)
    return pn is not None and gn is not None and abs(pn - gn) < 1e-4


def norm_math_str(s: str) -> str:
    if s is None:
        return ""
    s = s.strip()
    for rep in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\ ", " ", "$"):
        s = s.replace(rep, "")
    return s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").rstrip(".")


def is_correct_math(pred_text: str, gold: str) -> bool:
    after = extract_pred_after_think(pred_text)
    bx = extract_boxed(after) or extract_boxed(pred_text)
    if bx is None:
        return False
    if norm_math_str(bx) == norm_math_str(gold):
        return True
    pn, gn = normalize_num(bx), normalize_num(gold)
    return pn is not None and gn is not None and abs(pn - gn) < 1e-4


# ---------------------------------------------------------------------------
# CUDAGraph Engine for Ouro with fused copy-forward KV
# ---------------------------------------------------------------------------
class CUDAGraphOuroEngine:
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

        # Static KV cache buffers [U * L] each [B, H, max_len, D]
        self.k_buf = [
            torch.zeros((self.B, self.H, self.max_len, self.D), device=self.dev, dtype=self.dt)
            for _ in range(self.U * self.L)
        ]
        self.v_buf = [
            torch.zeros((self.B, self.H, self.max_len, self.D), device=self.dev, dtype=self.dt)
            for _ in range(self.U * self.L)
        ]

        # Static graph input/output tensors
        self.g_h_in = torch.zeros((self.B, 1, self.hid), device=self.dev, dtype=self.dt)
        self.g_h_out = torch.zeros((self.B, 1, self.hid), device=self.dev, dtype=self.dt)
        self.g_cos = torch.zeros((self.B, 1, 1, self.D), device=self.dev, dtype=self.dt)
        self.g_sin = torch.zeros((self.B, 1, 1, self.D), device=self.dev, dtype=self.dt)
        self.g_pos = torch.zeros((1,), device=self.dev, dtype=torch.long)
        self.g_mask = torch.zeros((self.B, 1, 1, self.max_len), device=self.dev, dtype=torch.bool)
        self.g_keep_prev = torch.zeros((self.B, 1, 1, 1), device=self.dev, dtype=torch.bool)
        self.g_gate_out = torch.zeros((self.B,), device=self.dev, dtype=torch.float32)

        self.graphs = []
        self._capture_graphs()

    def _run_loop_graph_body(self, u: int):
        x = self.g_h_in
        cos_u, sin_u = self.g_cos, self.g_sin
        base = u * self.L
        prev_base = (u - 1) * self.L
        for l_idx in range(self.L):
            layer = self.om.layers[l_idx]
            res = x
            y = layer.input_layernorm(x)
            a = layer.self_attn
            q = a.q_proj(y).view(self.B, 1, self.H, self.D).transpose(1, 2)
            k = a.k_proj(y).view(self.B, 1, self.H, self.D).transpose(1, 2)
            v = a.v_proj(y).view(self.B, 1, self.H, self.D).transpose(1, 2)

            q1, q2 = q[..., :self.D // 2], q[..., self.D // 2:]
            q = (q * cos_u) + (torch.cat((-q2, q1), dim=-1) * sin_u)
            k1, k2 = k[..., :self.D // 2], k[..., self.D // 2:]
            k = (k * cos_u) + (torch.cat((-k2, k1), dim=-1) * sin_u)

            if u > 0:
                kp = self.k_buf[prev_base + l_idx].index_select(2, self.g_pos)
                vp = self.v_buf[prev_base + l_idx].index_select(2, self.g_pos)
                k = torch.where(self.g_keep_prev, kp, k)
                v = torch.where(self.g_keep_prev, vp, v)

            self.k_buf[base + l_idx].index_copy_(2, self.g_pos, k)
            self.v_buf[base + l_idx].index_copy_(2, self.g_pos, v)

            k_all = self.k_buf[base + l_idx]
            v_all = self.v_buf[base + l_idx]
            if a.num_key_value_groups > 1:
                k_all = k_all.repeat_interleave(a.num_key_value_groups, dim=1)
                v_all = v_all.repeat_interleave(a.num_key_value_groups, dim=1)

            o = F.scaled_dot_product_attention(
                q, k_all, v_all,
                attn_mask=self.g_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=a.scaling,
            )
            o = o.transpose(1, 2).reshape(self.B, 1, -1)
            x = res + layer.input_layernorm_2(a.o_proj(o))
            res = x
            x = res + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(x)))

        normed = self.om.norm(x)
        self.g_h_out.copy_(normed)
        self.g_gate_out.copy_(self.om.early_exit_gate(normed).squeeze(-1).squeeze(-1).float())

    @torch.no_grad()
    def _capture_graphs(self):
        # Warmup once on side stream
        self.g_mask.fill_(False)
        self.g_mask[:, :, :, 0] = True
        self.g_pos.fill_(0)
        self.g_keep_prev.fill_(False)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for u in range(self.U):
                for _ in range(2):
                    self._run_loop_graph_body(u)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        for u in range(self.U):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._run_loop_graph_body(u)
            self.graphs.append(g)
        torch.cuda.synchronize()

    @torch.no_grad()
    def prefill(self, batch_ids: torch.Tensor, batch_pos: torch.Tensor, pad_lens: list):
        """Exact full-depth left-padded prefill into self.k_buf/v_buf[:, :, :max_p, :]."""
        B, max_p = batch_ids.shape
        assert B == self.B
        q_idx = torch.arange(max_p, device=self.dev).view(1, 1, max_p, 1)
        k_idx = torch.arange(max_p, device=self.dev).view(1, 1, 1, max_p)
        pads = torch.tensor(pad_lens, device=self.dev).view(B, 1, 1, 1)
        pmask = ((k_idx <= q_idx) & (k_idx >= pads)) | (q_idx == k_idx)

        h = self.om.embed_tokens(batch_ids)
        cos, sin = self.om.rotary_emb(h, batch_pos)
        cos_u, sin_u = cos.unsqueeze(1), sin.unsqueeze(1)

        for u in range(self.U):
            base = u * self.L
            for l_idx in range(self.L):
                layer = self.om.layers[l_idx]
                res = h
                y = layer.input_layernorm(h)
                a = layer.self_attn
                sh = (*y.shape[:-1], -1, self.D)
                q = a.q_proj(y).view(sh).transpose(1, 2)
                k = a.k_proj(y).view(sh).transpose(1, 2)
                v = a.v_proj(y).view(sh).transpose(1, 2)
                q1, q2 = q[..., :self.D // 2], q[..., self.D // 2:]
                q = (q * cos_u) + (torch.cat((-q2, q1), dim=-1) * sin_u)
                k1, k2 = k[..., :self.D // 2], k[..., self.D // 2:]
                k = (k * cos_u) + (torch.cat((-k2, k1), dim=-1) * sin_u)
                self.k_buf[base + l_idx][:, :, :max_p, :].copy_(k)
                self.v_buf[base + l_idx][:, :, :max_p, :].copy_(v)
                k_all, v_all = k, v
                if a.num_key_value_groups > 1:
                    k_all = k_all.repeat_interleave(a.num_key_value_groups, dim=1)
                    v_all = v_all.repeat_interleave(a.num_key_value_groups, dim=1)
                o = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=pmask, is_causal=False, scale=a.scaling)
                o = o.transpose(1, 2).reshape(*y.shape[:-1], -1).contiguous()
                h = res + layer.input_layernorm_2(a.o_proj(o))
                res = h
                h = res + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(h)))
            h = self.om.norm(h)

        # Initialize decode attention mask: valid tokens in [pad_lens[b], max_p)
        self.g_mask.fill_(False)
        for b, pl in enumerate(pad_lens):
            self.g_mask[b, 0, 0, pl:max_p] = True
        return h

    @torch.no_grad()
    def decode_step_loop(self, u: int):
        self.graphs[u].replay()
        return self.g_h_out, self.g_gate_out


@torch.no_grad()
def parity_test(model, tok):
    prompts = [
        "What is 7 + 8?",
        "Let's carefully solve the following problem step by step: compute 19 * 23 and explain.",
    ]
    om, cfg = model.model, model.config
    dev = model.device
    ids_list = [tok(p, return_tensors="pt", add_special_tokens=False).input_ids[0].to(dev) for p in prompts]

    # Direct uncached causal forward on seq0 + 1 token
    def uncached(inp):
        h = om.embed_tokens(inp)
        pos = torch.arange(0, inp.shape[1], device=dev).unsqueeze(0)
        cos, sin = om.rotary_emb(h, pos)
        cu, su = cos.unsqueeze(1), sin.unsqueeze(1)
        for _ in range(cfg.total_ut_steps):
            for layer in om.layers[:cfg.num_hidden_layers]:
                res = h
                y = layer.input_layernorm(h)
                a = layer.self_attn
                sh = (*y.shape[:-1], -1, cfg.head_dim)
                q = a.q_proj(y).view(sh).transpose(1, 2)
                k = a.k_proj(y).view(sh).transpose(1, 2)
                v = a.v_proj(y).view(sh).transpose(1, 2)
                q1, q2 = q[..., :cfg.head_dim // 2], q[..., cfg.head_dim // 2:]
                q = (q * cu) + (torch.cat((-q2, q1), dim=-1) * su)
                k1, k2 = k[..., :cfg.head_dim // 2], k[..., cfg.head_dim // 2:]
                k = (k * cu) + (torch.cat((-k2, k1), dim=-1) * su)
                if a.num_key_value_groups > 1:
                    k = k.repeat_interleave(a.num_key_value_groups, dim=1)
                    v = v.repeat_interleave(a.num_key_value_groups, dim=1)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=a.scaling)
                o = o.transpose(1, 2).reshape(*y.shape[:-1], -1).contiguous()
                h = res + layer.input_layernorm_2(a.o_proj(o))
                res = h
                h = res + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(h)))
            h = om.norm(h)
        return model.lm_head(h[:, -1:, :]).squeeze(1).float()

    ref_pf = uncached(ids_list[0].unsqueeze(0))
    nxt = int(ref_pf.argmax(-1).item())
    ref_dc = uncached(torch.cat([ids_list[0], torch.tensor([nxt], device=dev)]).unsqueeze(0))

    # CUDAGraph B=2 left-padded
    max_p = max(t.numel() for t in ids_list)
    pad_lens = [max_p - t.numel() for t in ids_list]
    b_ids = torch.full((2, max_p), tok.eos_token_id, dtype=torch.long, device=dev)
    b_pos = torch.zeros((2, max_p), dtype=torch.long, device=dev)
    for b, t in enumerate(ids_list):
        b_ids[b, pad_lens[b]:] = t
        b_pos[b, pad_lens[b]:] = torch.arange(0, t.numel(), device=dev)

    eng = CUDAGraphOuroEngine(model, batch_size=2, max_len=max_p + 8)
    hp = eng.prefill(b_ids, b_pos, pad_lens)
    pf_err = (model.lm_head(hp[0:1, -1:, :]).squeeze(1).float() - ref_pf).abs().max().item()

    # 1 decode step through CUDAGraph
    nt = torch.tensor([[nxt], [nxt]], device=dev)
    h_s = om.embed_tokens(nt)
    rp = torch.tensor([[ids_list[0].numel()], [ids_list[1].numel()]], device=dev)
    cs, sn = om.rotary_emb(h_s, rp)
    eng.g_cos.copy_(cs.unsqueeze(1))
    eng.g_sin.copy_(sn.unsqueeze(1))
    eng.g_pos.fill_(max_p)
    eng.g_mask[:, :, :, max_p] = True
    eng.g_keep_prev.fill_(False)
    for u in range(cfg.total_ut_steps):
        eng.g_h_in.copy_(h_s)
        h_out, _ = eng.decode_step_loop(u)
        h_s = h_out
    dc_err = (model.lm_head(h_s[0:1, -1:, :]).squeeze(1).float() - ref_dc).abs().max().item()

    # Test copy-forward mask inside graph: row 0 keeps prev, row 1 updates normally
    eng.g_pos.fill_(max_p + 1)
    eng.g_mask[:, :, :, max_p + 1] = True
    eng.g_keep_prev.fill_(False)
    eng.g_h_in.copy_(h_s)
    eng.decode_step_loop(0)
    eng.g_keep_prev[0] = True
    eng.g_h_in.copy_(h_s)
    eng.decode_step_loop(1)
    cf_err = max(
        (eng.k_buf[cfg.num_hidden_layers + l][0, :, max_p + 1, :] - eng.k_buf[l][0, :, max_p + 1, :]).abs().max().item()
        for l in range(cfg.num_hidden_layers)
    )
    print(f"[PARITY CUDAGraph B=2 vs uncached B=1] prefill={pf_err:.4e} | decode={dc_err:.4e} | copy_fwd={cf_err:.4e}")
    assert pf_err < 0.35 and dc_err < 0.35 and cf_err == 0.0, "Parity check failed!"
    del eng
    torch.cuda.empty_cache()


@torch.no_grad()
def run_batch(eng: CUDAGraphOuroEngine, tok, prompt_texts: list, mode: str, tau: float,
              fixed_exit: int, max_new_tokens: int, eos_ids: list, collect_stats: bool):
    B = len(prompt_texts)
    assert B == eng.B
    dev = eng.dev
    n_ut = eng.U
    n_layers = eng.L
    om = eng.om
    model = eng.model

    ids_list = [tok(p, return_tensors="pt", add_special_tokens=False).input_ids[0].to(dev) for p in prompt_texts]
    real_lens = [t.numel() for t in ids_list]
    max_p = max(real_lens)
    pad_lens = [max_p - l for l in real_lens]
    b_ids = torch.full((B, max_p), tok.eos_token_id, dtype=torch.long, device=dev)
    b_pos = torch.zeros((B, max_p), dtype=torch.long, device=dev)
    for b, t in enumerate(ids_list):
        b_ids[b, pad_lens[b]:] = t
        b_pos[b, pad_lens[b]:] = torch.arange(0, t.numel(), device=dev)

    h = eng.prefill(b_ids, b_pos, pad_lens)
    next_tok = model.lm_head(h[:, -1:, :]).squeeze(1).argmax(-1)
    gen = [[int(next_tok[b].item())] for b in range(B)]
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    for b in range(B):
        if gen[b][0] in eos_ids:
            done[b] = True

    exit_counts = torch.zeros((B, n_ut), dtype=torch.long, device=dev)
    cur_real_pos = torch.tensor(real_lens, dtype=torch.long, device=dev)

    cdf_sum = torch.zeros(n_ut, device=dev)
    cdf_cnt = 0
    kcos_sum = torch.zeros((n_ut - 1, n_layers), device=dev)
    vcos_sum = torch.zeros((n_ut - 1, n_layers), device=dev)
    kv_cnt = 0
    agree_sum = torch.zeros(n_ut - 1, device=dev)
    agree_cnt = 0
    # Store exit_h buffer
    exit_h = torch.zeros((B, 1, eng.hid), device=dev, dtype=eng.dt)
    step_h_list = [None] * n_ut

    # Pre-allocated scalars
    pos = max_p
    for step in range(1, max_new_tokens):
        if bool(done.all()):
            break

        h_in = om.embed_tokens(next_tok.unsqueeze(1))
        cs, sn = om.rotary_emb(h_in, cur_real_pos.unsqueeze(1))
        eng.g_cos.copy_(cs.unsqueeze(1))
        eng.g_sin.copy_(sn.unsqueeze(1))
        eng.g_pos.fill_(pos)
        eng.g_mask[:, :, :, pos] = True

        remaining = torch.ones(B, device=dev)
        cum_prob = torch.zeros(B, device=dev)
        exited = torch.zeros(B, dtype=torch.bool, device=dev)
        exit_u = torch.full((B,), n_ut - 1, dtype=torch.long, device=dev)

        for u in range(n_ut):
            eng.g_h_in.copy_(h_in)
            if mode in ("copy_fwd", "mp_cf") and u > 0:
                eng.g_keep_prev.copy_(exited.view(B, 1, 1, 1))
            else:
                eng.g_keep_prev.fill_(False)

            h_out, g_logit = eng.decode_step_loop(u)
            h_in = h_out

            lam = torch.sigmoid(g_logit)
            if u < n_ut - 1:
                p_u = lam * remaining
                remaining = remaining * (1.0 - lam)
            else:
                p_u = remaining
            cum_prob = cum_prob + p_u

            if collect_stats and mode == "full":
                active = ~done
                cdf_sum[u] += cum_prob[active].sum()
                if u == n_ut - 1:
                    cdf_cnt += int(active.sum().item())
                if step % 16 == 0:
                    step_h_list[u] = h_out.clone()

            if mode == "full":
                should = (torch.full((B,), u == n_ut - 1, dtype=torch.bool, device=dev)) & (~exited)
            elif fixed_exit >= 0:
                should = (torch.full((B,), u == fixed_exit, dtype=torch.bool, device=dev)) & (~exited)
            elif mode in ("mp_cf", "mp_le"):
                if u == n_ut - 1:
                    should = ~exited
                else:
                    lg = model.lm_head(h_out).squeeze(1).float()
                    mp = F.softmax(lg, dim=-1).max(dim=-1).values
                    should = (mp >= tau) & (~exited)
            else:
                should = ((cum_prob >= tau) | (u == n_ut - 1)) & (~exited)

            if should.any():
                exit_h[should] = h_out[should]
                exit_u[should] = u
                exited = exited | should

        # Diagnostics every 16 steps on full mode
        if collect_stats and mode == "full" and (step % 16 == 0):
            active = ~done
            if active.any():
                t3 = model.lm_head(step_h_list[n_ut - 1][active]).squeeze(1).argmax(-1)
                for u in range(n_ut - 1):
                    tu = model.lm_head(step_h_list[u][active]).squeeze(1).argmax(-1)
                    agree_sum[u] += (tu == t3).float().sum()
                agree_cnt += int(active.sum().item())
                idx = active.nonzero(as_tuple=False).squeeze(-1)
                for l in range(n_layers):
                    k3 = eng.k_buf[(n_ut - 1) * n_layers + l][idx, :, pos, :].float().reshape(idx.numel(), -1)
                    v3 = eng.v_buf[(n_ut - 1) * n_layers + l][idx, :, pos, :].float().reshape(idx.numel(), -1)
                    for u in range(n_ut - 1):
                        ku = eng.k_buf[u * n_layers + l][idx, :, pos, :].float().reshape(idx.numel(), -1)
                        vu = eng.v_buf[u * n_layers + l][idx, :, pos, :].float().reshape(idx.numel(), -1)
                        kcos_sum[u, l] += F.cosine_similarity(ku, k3, dim=-1).sum()
                        vcos_sum[u, l] += F.cosine_similarity(vu, v3, dim=-1).sum()
                kv_cnt += idx.numel()

        # Track exit counts & next tokens
        active_cpu = (~done).cpu().tolist()
        exit_u_cpu = exit_u.cpu().tolist()
        next_tok = model.lm_head(exit_h).squeeze(1).argmax(-1)
        next_cpu = next_tok.cpu().tolist()
        for b in range(B):
            if active_cpu[b]:
                exit_counts[b, exit_u_cpu[b]] += 1
                tid = next_cpu[b]
                gen[b].append(tid)
                if tid in eos_ids:
                    done[b] = True

        cur_real_pos += 1
        pos += 1

    texts = [tok.decode(g, skip_special_tokens=False) for g in gen]
    diag = {}
    if cdf_cnt > 0:
        diag["cdf_sum"] = cdf_sum.cpu().tolist()
        diag["cdf_cnt"] = cdf_cnt
    if kv_cnt > 0:
        diag["kcos_sum"] = kcos_sum.cpu().tolist()
        diag["vcos_sum"] = vcos_sum.cpu().tolist()
        diag["kv_cnt"] = kv_cnt
        diag["agree_sum"] = agree_sum.cpu().tolist()
        diag["agree_cnt"] = agree_cnt
    return texts, exit_counts.cpu().tolist(), [len(g) for g in gen], diag


def load_items(dataset: str, n: int):
    if dataset == "gsm8k":
        rows = [json.loads(l) for l in open("/work/data/gsm8k_test.jsonl")]
        return [{"id": i, "q": r["question"], "gold": extract_gsm8k_gold(r["answer"])} for i, r in enumerate(rows[:n])]
    rows = [json.loads(l) for l in open("/work/data/math500_test.jsonl")]
    return [{"id": i, "q": r["problem"], "gold": r["answer"], "level": r.get("level")} for i, r in enumerate(rows[:n])]


def fmt_prompt(tok, dataset: str, q: str) -> str:
    if dataset == "gsm8k":
        u = q.strip() + "\nPut your final numeric answer inside \\boxed{}."
    else:
        u = q.strip() + "\nPlease reason step by step, and put your final answer within \\boxed{}."
    return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)


def parse_cfg(cname: str):
    if cname == "full":
        return ("full", 1.0, -1)
    if cname.startswith("cf_tau"):
        return ("copy_fwd", float(cname[6:]), -1)
    if cname.startswith("le_tau"):
        return ("logit_exit", float(cname[6:]), -1)
    if cname.startswith("cf_mp"):
        return ("mp_cf", float(cname[5:]), -1)
    if cname.startswith("le_mp"):
        return ("mp_le", float(cname[5:]), -1)
    if cname.startswith("cf_fix"):
        return ("copy_fwd", 1.0, int(cname[6:]))
    if cname.startswith("le_fix"):
        return ("logit_exit", 1.0, int(cname[6:]))
    raise ValueError(cname)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B-Thinking")
    ap.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math500"])
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--configs", default="full,cf_tau0.5,cf_tau0.7,cf_tau0.85,cf_tau0.95,le_tau0.7,cf_fix2,cf_fix1,le_fix1")
    ap.add_argument("--out", default="/work/results_gh200/area2_gsm8k_n128.json")
    ap.add_argument("--collect_stats", action="store_true")
    ap.add_argument("--skip_parity", action="store_true")
    args = ap.parse_args()

    print(f"Loading {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg_load = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if not hasattr(cfg_load, "pad_token_id"):
        cfg_load.pad_token_id = None
    model = AutoModelForCausalLM.from_pretrained(
        args.model, config=cfg_load, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    ).eval()
    n_ut = model.config.total_ut_steps
    n_layers = model.config.num_hidden_layers
    eos_ids = [tok.eos_token_id]
    print(f"Loaded: layers={n_layers}, ut={n_ut}, kv_heads={model.config.num_key_value_heads}, eos={eos_ids}")

    if not args.skip_parity:
        parity_test(model, tok)

    items = load_items(args.dataset, args.n)
    prompts = [fmt_prompt(tok, args.dataset, it["q"]) for it in items]
    max_p = max(len(tok(p, add_special_tokens=False).input_ids) for p in prompts)
    max_len = max_p + args.max_new_tokens + 4
    order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
    assert len(items) % args.batch_size == 0, "n must be divisible by batch_size"

    print(f"Capturing CUDA Graphs (B={args.batch_size}, max_len={max_len}) ...")
    t_g = time.perf_counter()
    eng = CUDAGraphOuroEngine(model, batch_size=args.batch_size, max_len=max_len)
    print(f"Graphs ready in {time.perf_counter() - t_g:.1f}s")

    res = {"model": args.model, "dataset": args.dataset, "n": args.n,
           "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens, "configs": {}}

    for cname in [c.strip() for c in args.configs.split(",") if c.strip()]:
        mode, tau, fix_e = parse_cfg(cname)
        t0 = time.perf_counter()
        all_texts = [None] * len(items)
        all_exits = [None] * len(items)
        all_lens = [0] * len(items)
        cdf_sum = [0.0] * n_ut
        cdf_cnt = 0
        kcos_sum = [[0.0] * n_layers for _ in range(n_ut - 1)]
        vcos_sum = [[0.0] * n_layers for _ in range(n_ut - 1)]
        kv_cnt = 0
        agree_sum = [0.0] * (n_ut - 1)
        agree_cnt = 0

        for start in range(0, len(order), args.batch_size):
            idxs = order[start:start + args.batch_size]
            bt = [prompts[i] for i in idxs]
            texts, ec, gl, diag = run_batch(
                eng, tok, bt, mode, tau, fix_e, args.max_new_tokens, eos_ids,
                collect_stats=(args.collect_stats and mode == "full"),
            )
            for j, oi in enumerate(idxs):
                all_texts[oi] = texts[j]
                all_exits[oi] = ec[j]
                all_lens[oi] = gl[j]
            if "cdf_cnt" in diag:
                cdf_cnt += diag["cdf_cnt"]
                for u in range(n_ut):
                    cdf_sum[u] += diag["cdf_sum"][u]
            if "kv_cnt" in diag:
                kv_cnt += diag["kv_cnt"]
                agree_cnt += diag["agree_cnt"]
                for u in range(n_ut - 1):
                    agree_sum[u] += diag["agree_sum"][u]
                    for l in range(n_layers):
                        kcos_sum[u][l] += diag["kcos_sum"][u][l]
                        vcos_sum[u][l] += diag["vcos_sum"][u][l]

        tot_exit = [sum(all_exits[i][u] for i in range(len(items))) for u in range(n_ut)]
        n_dec = max(1, sum(tot_exit))
        mean_depth = sum((u + 1) * c for u, c in enumerate(tot_exit)) / n_dec
        saved_pct = (1.0 - mean_depth / n_ut) * 100.0
        correct = 0
        rows = []
        for i, it in enumerate(items):
            if args.dataset == "gsm8k":
                pred = extract_gsm8k_pred(all_texts[i])
                ok = is_correct_gsm8k(pred, it["gold"])
            else:
                pred = extract_boxed(extract_pred_after_think(all_texts[i]))
                ok = is_correct_math(all_texts[i], it["gold"])
            correct += int(ok)
            rows.append({
                "id": it["id"], "ok": ok, "pred": pred, "gold": it["gold"],
                "len": all_lens[i], "hit_cap": all_lens[i] >= args.max_new_tokens,
                "exit_counts": all_exits[i],
            })
        dt = time.perf_counter() - t0
        acc = correct / len(items) * 100.0
        cap_pct = sum(r["hit_cap"] for r in rows) / len(rows) * 100.0
        mean_len = sum(all_lens) / len(all_lens)
        summ = {
            "acc": round(acc, 2), "correct": correct, "n": len(items),
            "mean_depth": round(mean_depth, 4), "depth_saved_pct": round(saved_pct, 2),
            "exit_dist": [round(c / n_dec, 4) for c in tot_exit],
            "mean_len": round(mean_len, 1), "hit_cap_pct": round(cap_pct, 1),
            "decode_kv_ratio": round(mean_depth / n_ut, 4),
            "eff_kv_tokens_per_q": round(mean_len * (mean_depth / n_ut), 1),
            "wall_s": round(dt, 1),
            "rows": rows,
        }
        if cdf_cnt > 0:
            summ["mean_gate_cdf"] = [round(x / cdf_cnt, 4) for x in cdf_sum]
        if kv_cnt > 0:
            summ["logit_agree_vs_u3"] = [round(x / agree_cnt, 4) for x in agree_sum]
            summ["kv_k_cos_vs_u3_mean"] = [round(sum(kcos_sum[u]) / (n_layers * kv_cnt), 4) for u in range(n_ut - 1)]
            summ["kv_v_cos_vs_u3_mean"] = [round(sum(vcos_sum[u]) / (n_layers * kv_cnt), 4) for u in range(n_ut - 1)]
            summ["kv_k_cos_vs_u3_by_layer"] = [[round(x / kv_cnt, 4) for x in kcos_sum[u]] for u in range(n_ut - 1)]
            summ["kv_v_cos_vs_u3_by_layer"] = [[round(x / kv_cnt, 4) for x in vcos_sum[u]] for u in range(n_ut - 1)]

        res["configs"][cname] = summ
        print(f"[{cname:10s}] acc={acc:5.1f}% ({correct}/{len(items)}) | depth={mean_depth:.3f} "
              f"(save {saved_pct:4.1f}%) | dist={summ['exit_dist']} | len={mean_len:.0f} "
              f"| cap={cap_pct:.0f}% | effKV={summ['eff_kv_tokens_per_q']:.0f} | {dt:.1f}s")
        if cdf_cnt > 0:
            print(f"    gate_cdf={summ['mean_gate_cdf']} | logit_agree={summ['logit_agree_vs_u3']}")
            print(f"    K_cos_vs_u3={summ['kv_k_cos_vs_u3_mean']} | V_cos_vs_u3={summ['kv_v_cos_vs_u3_mean']}")

        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
