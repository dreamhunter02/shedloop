# ShedLoop

Code, experiment scripts, logs, and verified results for **ShedLoop: Exploring Load-Aware Depth Demotion of In-Flight Requests for Looped Language Model Serving**.

## What Is In This Repository

- `scripts/` — Hopper FlashAttention-3 paged-KV serving engine (`ouro_serving_engine_v2.py`), kernel exactness/cost benchmark (`stage2_fa3_kernel_bench.py`), batched evaluator (`run_fast_eval.py`), fixed-slot exactness gate (`demote_math500_gate.py`), CPU BurstGPT trace-replay simulator (`stage0_cpu_pregate.py`), summary verification (`verify_cap8192_kv.py`), and plotting script (`make_figures.py`).
- `results/` — Verified summary JSONs and compact per-item metrics JSONs (raw `token_ids` arrays omitted to keep the repository lightweight at ~2.4 MB; full metrics and run summaries are preserved verbatim).
- `logs/` — Raw execution logs from the GH200 runs.
- `EXPERIMENTS.md` — Step-by-step reproduction instructions, hardware/software specs, exact commands, and mapping from every result file to the paper tables and figures.

## Quick Verification (No GPU Required)

Regenerate all four quantitative figures and verify the `cap=8192 (n=300)` accounting directly from `results/`:

```bash
python3 scripts/verify_cap8192_kv.py
uv run --with matplotlib --with numpy python3 scripts/make_figures.py
```

## Note on Models & Overlap

All experiments use open `ByteDance/Ouro-1.4B-Thinking` and `ByteDance/Ouro-2.6B-Thinking` checkpoints on `MATH-500`. Exact in-flight demotion requires per-loop KV caches and does not apply to last-loop-only KV architectures.
