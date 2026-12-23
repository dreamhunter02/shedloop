# Reproduction & Experiments Guide

This document describes the exact hardware, software, commands, and result files for every experiment in **ShedLoop**.

## 1. Environment

- **GPU:** 1x NVIDIA GH200 480GB (95.1 GiB HBM3, 480 GiB Grace LPDDR5X over NVLink-C2C)
- **Container / Stack:** `vllm/vllm-openai:nightly`
  - PyTorch `2.14.0+cu132`
  - CUDA `13.2`
  - Triton `3.8.0`
  - Transformers `5.27.1`
  - Hopper FlashAttention-3 via `vllm.vllm_flash_attn.flash_attn_varlen_func(..., fa_version=3, deterministic=True)`
- **Models (Hugging Face):**
  - `ByteDance/Ouro-1.4B-Thinking` (24 layers, 16 KV heads, `head_dim=128`, 3.0 MiB per 16-token page)
  - `ByteDance/Ouro-2.6B-Thinking` (48 layers, 16 KV heads, `head_dim=128`, 6.0 MiB per 16-token page)
- **Dataset:** `MATH-500` (`math500_test.jsonl`, placed at `/work/data/` inside the container)
- **Determinism settings:** `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `allow_tf32=False`, `torch.use_deterministic_algorithms(True, warn_only=True)`.
- **Note on `results/*_metrics.json`:** Large raw `token_ids` arrays were stripped when packaging this repository to keep clone size fast (~2.4 MB total). Every summary scalar and per-item metric (`ok`, `prompt_len`, `len`, `hit_cap`, `ttft_s`, `tpot_ms`, `max_gap_s`, `work`, `preempts`, `dem_at`, etc.) is preserved verbatim.

---

## 2. Experiment 1 — Hopper FA3 Kernel Exactness & Cost Curve (Table 1 / Fig. 2)

Verifies:
1. NaN-poisoned demoted loop-2 pages stay untouched in the layer-0 key pool.
2. Mixed-depth rows (`8` at `d=3`, `8` at `d=2`) match pure-batch runs (`max_abs_diff = 0.000000`).
3. Bit-exact deterministic repetition (`exact_det = True`).
4. Single-loop cost across `(B_sub, ctx_len)` and mixed-depth step cost (`B in {32, 48, 64}, ctx=2048`), showing the `+2.82 ms` fixed floor from `M=0 -> M=1`.

```bash
python3 scripts/stage2_fa3_kernel_bench.py
```

- **Output:** `results/stage2_fa3_kernel_bench.json`
- **Key verified numbers (`B=64, ctx=2048`):** `M=64: 29.467 ms`, `M=32: 26.139 ms`, `M=1: 22.499 ms`, `M=0: 19.680 ms` (`1.50x`, `+2.82 ms` cliff).

---

## 3. Experiment 2 — NVLink-C2C Swap-to-Grace Bandwidth (Table 1)

Measured contiguous pinned host <-> GPU HBM3 transfers for `Ouro-1.4B` KV footprints:

| Config | Size (MB) | D2H (ms) | D2H (GB/s) | H2D (ms) | H2D (GB/s) |
|---|---:|---:|---:|---:|---:|
| `d=3, L=512` | 302.0 | 1.03 | 292.5 | 0.85 | 354.5 |
| `d=3, L=1024` | 604.0 | 2.05 | 294.5 | 1.68 | 359.7 |
| `d=3, L=2048` | 1208.0 | 4.08 | 295.8 | 3.25 | 371.8 |
| `d=3, L=4096` | 2415.9 | 8.13 | 297.3 | 6.35 | 380.3 |
| `d=2, L=2048` | 805.3 | 2.71 | 296.7 | 2.22 | 363.3 |

---

## 4. Experiment 3 — Fair 8-Arm Live Serving Benchmark on GH200 (Table 2 / Fig. 3)

Runs all policies in the same engine, shared 24,000-page FA3 pool (70.3 GiB), uniform 96-page admission watermark, fewest-generated-tokens emergency eviction, original first-token timestamp tracking, LIFO swap-to-Grace (16,000 pinned host pages = 46.9 GiB), and identical 4-repeat repetition stopper (`w in {16, 32, 64}`).

```bash
python3 -u scripts/ouro_serving_engine_v2.py \
  --n 160 --rates 2.0 --seeds 0 --cv 2.0 \
  --num_pages 24000 --swap_pages 16000 \
  --max_new_tokens 4096 \
  --out /work/results_gh200/serving_v2_fair_r20_s0.json
```

- **Outputs:** `results/serving_v2_fair_r20_s0_metrics.json`, `logs/final_pipeline.log`
- **Summary (`r=2.0, s=0`, SLO: TTFT <= 2 s, TPOT <= 35 ms, max stall gap <= 2 s):**
  - `queue_d3`: `okGP=0.170`, `acc=63.75%`, `GAP99=47.96s`, `prem=574`
  - `recompute_d3`: `okGP=0.138`, `acc=61.88%`, `GAP99=38.35s`, `prem=753`
  - `recompute_d3_trig` (early trigger without admission backoff): `okGP=0.052`, `acc=64.38%`, `GAP99=25.01s`, `prem=3172`
  - `swap_grace` (LIFO C2C): `okGP=0.241`, `acc=63.75%`, `GAP99=98.13s`, `swp=131.4GB` (`swap_s=17.35s`, eff. `7.6 GB/s` layer-by-layer indexed copy)
  - `adm_mixloop` (`tau_adm=0.72`): `okGP=0.172`, `acc=59.38%`, `GAP99=26.10s`, `prem=797`
  - `static_d2`: `okGP=0.608`, `acc=54.37%`, `GAP99=0.23s`, `prem=0`
  - `ours_demote_oldest`: `okGP=0.608`, `acc=58.75%`, `GAP99=0.33s`, `dem=84`, `prem=0`
  - `ours_demote_rand`: `okGP=0.623`, `acc=59.38%`, `GAP99=0.33s`, `dem=94`, `prem=0`

*(Earlier v1 multi-rate run logs before the F1–F5 fairness fixes are archived for completeness in `results/serving_ouro14b_n160_r12_r20_metrics.json` and `logs/serving_ouro14b_n160_r12_r20.log`; do not mix v1 and v2 numbers.)*

---

## 5. Experiment 4 — Simulated BurstGPT Replay (Table 3 / Fig. 4)

Runs completely on CPU (`$0` GPU cost). Download `BurstGPT_1.csv` from https://github.com/HPMLL/BurstGPT into `traces/BurstGPT_1.csv`, then run:

```bash
python3 scripts/stage0_cpu_pregate.py
```

- **Window selection rule (fixed):** non-overlapping 10-minute windows with `250 <= N <= 600` (692 candidates); select top 3 by inter-arrival CV (`12.58, 10.14, 10.00`) + 2 random windows (`seed=42`, CV `0.59, 2.31`). Window 0 is tuning reference; Table 3 averages strictly over the **4 held-out windows** (indices `1..4`).
- **Latency model:** bilinear interpolation of `results/stage2_fa3_kernel_bench.json`.
- **Demotion outcome model:** log-nearest logged `t0` from `results/t0_sweep_ouro14b_n500_metrics.json`.
- **Output:** `results/stage0_cpu_pregate.json`

---

## 6. Experiment 5 — Length Inflation at Token Cap 8,192 (Table 4 / Fig. 5a)

```bash
python3 -u scripts/run_fast_eval.py \
  --model ByteDance/Ouro-1.4B-Thinking \
  --n 300 --shuffle_seed 42 --batch_size 16 --num_pages 25500 \
  --max_new_tokens 8192 --arms adm_d3,adm_d2 \
  --out /work/results_gh200/cap8192_ouro14b_n300.json

# Reproduce exact McNemar, work, and integrated KV slot-step summary:
python3 scripts/verify_cap8192_kv.py
```

- **Outputs:** `results/cap8192_ouro14b_n300_metrics.json`, `results/cap8192_n300_summary.json`, `logs/final_pipeline.log`
- **Verified findings:** `d=3` `75.67%` (`227/300`) vs `d=2` `64.00%` (`192/300`), exact McNemar `+41/-6` (`p = 1.77e-7`), mean generated length `3,644.7` vs `3,036.5` (`1.20x`), actual work saved `20.44%` (vs `33.33%` naive; `38.7%` evaporated), actual integrated KV slot-steps saved `8.40%` (`7.177B` vs `7.835B`; `74.8%` evaporated).

---

## 7. Experiment 6 — Front-Loading Depth & Scale Checks (Fig. 5b)

1. **Fixed-slot `EFFICIENT_ATTENTION` exact gate (`Ouro-1.4B`, `n=500, cap=4096, B=16`, `pre512=500/500` exact):**
   ```bash
   python3 -u scripts/demote_math500_gate.py --n 500 --batch_size 16 --max_new_tokens 4096
   ```
   - Outputs: `results/demote_math500_n500_cap4096_metrics.json`, `logs/demote_math500_n500_cap4096.log`
2. **FA3 `t0` sweep (`Ouro-1.4B`, `n=500, cap=4096, B=32`):**
   ```bash
   python3 -u scripts/run_fast_eval.py --model ByteDance/Ouro-1.4B-Thinking \
     --n 500 --batch_size 32 --num_pages 25500 --max_new_tokens 4096 \
     --arms adm_d3,adm_d2,dem_3to2_128,dem_3to2_256,dem_3to2_512,dem_3to2_1024 \
     --out /work/results_gh200/t0_sweep_ouro14b_n500.json
   ```
   - Outputs: `results/t0_sweep_ouro14b_n500_metrics.json`, `logs/pipeline_s3s4.log`
3. **`cap=8192` demotion check (`Ouro-1.4B`, `n=100, B=16`):**
   ```bash
   python3 -u scripts/run_fast_eval.py --model ByteDance/Ouro-1.4B-Thinking \
     --n 100 --shuffle_seed 42 --batch_size 16 --num_pages 25500 \
     --max_new_tokens 8192 --arms adm_d3,adm_d2,dem_3to2_512 \
     --out /work/results_gh200/cap8192_ouro14b_n100.json
   ```
   - Outputs: `results/cap8192_ouro14b_n100_metrics.json`, `logs/pipeline_s3s4.log`
4. **`Ouro-2.6B` scale check (`n=500, cap=4096, B=16`, 12,600 6-MiB pages = 73.8 GiB):**
   ```bash
   python3 -u scripts/run_fast_eval.py --model ByteDance/Ouro-2.6B-Thinking \
     --n 500 --batch_size 16 --num_pages 12600 --max_new_tokens 4096 \
     --arms adm_d3,adm_d2,dem_3to2_512 \
     --out /work/results_gh200/gate_ouro26b_n500.json
   ```
   - Outputs: `results/gate_ouro26b_n500_metrics.json`, `logs/pipeline_s3s4.log`
   - Verified: `adm_d3` `68.00%`, `adm_d2` `64.20%`, `dem_3to2_512` `64.00%` (`-1.28 pts` vs equal-compute static mix `65.28%`).

---

## 8. Regenerating Figures

```bash
uv run --with matplotlib --with numpy python3 scripts/make_figures.py
```

Figures are written to `figures_out/` (both 300 DPI PNG and vector PDF).
