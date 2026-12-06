# Phase 0 spike report (gate G0)

Kaggle GPU T4 x2 notebook, Version #3, Save & Run All. One GPU (`CUDA_VISIBLE_DEVICES=0`). Wall 10,899 s (3 h 2 min), exit 0, no stages skipped. Raw dumps: `docs/spike_g0_kaggle_summary.json`, `docs/spike_g0_kaggle_results.json`. Scene in the prompt was on. `TEMPLATE` / `TEMPLATE_HASH` were not changed.

## Machine and pins

Tesla T4, 14.562 GB (nvidia-smi: two T4s, 15360 MiB each, driver 580.178.04). Capability (7, 5). `is_bf16_supported()` was true; all loads used float16. Python 3.13.16, OpenJDK 21.0.12.1. Packages: torch 2.11.0+cu130, transformers 5.20.2, accelerate 1.16.0, peft 0.21.2, bitsandbytes 0.50.2, trl 1.19.0, alfworld 0.4.2, textworld 1.8.0, numpy 2.1.3.

## Games and replay

Catalog: **3,827** games (train 3,553, valid_seen 140, valid_unseen 134). Train by type: pick_and_place 790, look_at_obj_in_light 308, pick_heat_then_place_in_recep 459, pick_cool_then_place_in_recep 533, pick_clean_then_place_in_recep 650, pick_two_obj_and_place 813.

Replay: **100/100 games matched**, 0 mismatches, 900 prefixes, 800 steps (280 no-ops). Median reset 1.907 s, median step 0.0527 s (0.0890 s on 520 valid steps). Resume check passed (killed during wake, resumed, 4 episodes).

## Baseline (30 games, max 40 steps, batch 1, gut off)

Every episode hit the 40-step cap. Success **0/30** on both models, **0% on all six types**.

| | 0.5B | 1.5B |
|---|---:|---:|
| First-step parse failures | 28/30 (93.3%) | 0/30 (0%), 29 piped |
| Episode parse-fail / piped / no-op rate | 0.454 / 0.272 / 0.918 | 0.000 / 0.262 / 0.866 |
| Seconds / episode (mean) | 118.33 | 89.81 |
| Generate tokens/s | 18.92 | 16.35 |
| Peak GB | 0.506 | 1.195 |
| Layers kept (feature dim) | 12, 15, 19, 21 (3,584) | 14, 18, 22, 25 (6,144) |
| Hidden size / depth | 896 / 24 | 1,536 / 28 |
| Capture overhead | −0.54% (budget 5%) | 0.20% (budget 5%) |
| Cosine min (generate vs forward) | 1.0000 | 1.0000 |

0.5B post-action features were null on the capture prompts (no parsed action span). 1.5B post-feature shape was 6,144.

**1.5B batch** (8 games, 40 steps): batch 1 41.22 ep/h (peak 1.194 GB), batch 4 97.09 ep/h (1.447 GB), batch 8 **142.49 ep/h** (1.874 GB, all fit). Effective seconds/episode at batch 8: **25.265 s** (= 3600 / 142.48987991235214). Success stayed 0.

## QLoRA smoke (1.5B) and reload

200 × 1,536-token examples, 1 epoch, LoRA r=16, 18,464,768 trainable params. Peak **6.424 GB / 14.562 GB** (headroom 8.138 GB). Median step 2.513 s. Loss 13.223 → 11.936, all finite. Night extrapolation (2 epochs): 800 examples 1.117 h (4,021 s); 1,500 examples 2.094 h (7,539 s). Note: those steps are 1,536 tokens; real examples will be shorter.

Reload in a fresh process: `reload_ok` true, **`argmax_match` false**, `max_abs_diff` **0.051635**. Open item, not a code fix in this commit. The reference logits are taken in the training process after `prepare_model_for_kbit_training` (fp32 norms, gradient checkpointing) and LoRA training, then `eval()`. The reload path is a clean `load_model(quantize=True)` plus `PeftModel.from_pretrained`, without that prepare step. A CPU fp32 tiny-Llama + LoRA check (no k-bit) got exact equality between same-object `eval()` logits and a fresh adapter load (`max_abs_diff` 0), so a generic save/load bug is unlikely. Train-mode vs `eval()` on that toy model differed by 0.0028 and still matched argmax; the spike already calls `eval()` on both sides. Leading hypothesis: k-bit prepare / NF4 requantization numeric drift. A measurement-only follow-up is to recapture the reference through the same fresh-process load path.

## Cycle projection (same formula as `scripts/spike_gpu.py`)

Measured 150-day / 150-dream / 16 skill-A/B / 100-canary, 40-step episodes, 1.5B batch 8: day 3,789.74 s + dreams 3,789.74 s + skill 404.24 s + probe 1,033.94 s + canary 2,526.50 s = 11,544.16 s (3.207 h) before QLoRA. With qlora_800: **4.324 h**. With qlora_1500: **5.301 h**. 0.5B (batch 1, no QLoRA measured): **13.910 h**.

`configs/full.yaml` keeps 1.5B, parallel 8, and layers [14, 18, 22, 25]. Lever order: fewer day episodes first (60, and 60 dream continuations), then a shorter cap (20; linear 20/40 of the measured 25.265 s/ep, **approximate** because every baseline episode hit 40). pool_size 600 (canary 100 + dev 100). Arithmetic at 12.6324760826 s/ep: day 757.95 s + dreams 757.95 s + skill 202.12 s + probe 206.79 s + canary 1,263.25 s = 3,188.05 s (0.886 h) + qlora_800 **2.003 h**, + qlora_1500 **2.980 h**. Both ≤ 3 h. Day=60 at 40 steps would fit qlora_800 (2.888 h) but not qlora_1500 (3.865 h), which is why the cap was cut.

## Decision and gate

Model: Qwen/Qwen2.5-1.5B-Instruct (NF4, fp16). All six task types stay in play (none reached 5%). Batch 8. Step cap 20 (approx.). Day 60.

**NO-GO.** Replay passed (100/100). Baseline failed (0/30, 0 types at 5%). QLoRA memory passed (6.424 / 14.562 GB). Projected 150-episode cycle failed (4.32 h / 5.30 h). The 0.5B T4 first-step parse failure rate was 93.3%, against 1/6 (16.7%) in the earlier CPU fp32 dry run with scene in the prompt (`/workspace/hunch_spike/cpu_dry2`, 6 games). A hash-safe assistant prefill of `Thought:` was proposed earlier and has **not** been applied.

**Next step (spec no-go #1), plan only, not measured:** supervised fine-tune on about 150 expert train trajectories so the model learns the action grammar, then freeze that as adapter v0. Later updates stay self-generated. Source: gold plans in the ALFWorld trial folders (`traj_data.json` / expert walkthroughs), about 25 games per type. Format: the existing hashed template plus the current scene, labels as `Thought:` / `Action:` lines, seq len 1,536 (or shorter if the traces fit), LoRA r=16, α=32, lr 1e-4, NF4, 1–2 epochs. Re-measure the same 30-game baseline. Success target: at least 5% on three or more task types. If that still fails, drop to the three easiest types next.
