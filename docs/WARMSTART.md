# Phase 0 warm-start (adapter v0)

Status: wired, not yet run on the T4. Main is still the G0 no-go commit `5a719de`. No probes and no experiment matrix in this phase.

Run: `notebooks/phase0_warmstart_kaggle.ipynb` (Kaggle T4, Save & Run All) → `scripts/warmstart_gpu.py`.

## 1. Action example and adapter round-trip

**Template.** The 1.5B copied the piped example list on 29 of 30 first steps. The `Action:` line in the hashed `TEMPLATE` now shows one legal command:

```
-Action: <one command, for example: go to countertop 1 | take apple 1 from countertop 1 |
-open fridge 1 | heat apple 1 with microwave 1 | put apple 1 in/on countertop 1>
+Action: <one command, for example: go to countertop 1>
```

`TEMPLATE_HASH` changes from `9839516e72b1…` to `95b98f35ae201408f9316fa6361ed8b7652c816f2f4e9ca4d5d5af52bd1bbc38` (pinned in `tests/test_expert.py`). No probe had been fit on the old hash. The old list also taught an illegal command: ALFWorld 0.4.2 places objects with `move X to Y`, not `put X in/on Y`.

**Reload mismatch (spike: `max_abs_diff` 0.0516, top-1 differs).** The reference logits came from the training process after `peft.prepare_model_for_kbit_training`, which casts every non-4-bit weight (embeddings, RMSNorms, tied `lm_head`) to fp32. The reload (`load_model` + `PeftModel.from_pretrained`) keeps them fp16. The probe was 64 random token ids, where the top two logits are nearly tied, so a small numeric drift flipped top-1. This is a measurement mismatch, not a save/load bug.

**Check now.** `load_adapter_model` (in `hunch/agent/heuristic.py`) is the one inference load path. `roundtrip_smoke` trains 10 QLoRA steps on real expert examples, saves the adapter, and runs `warmstart_gpu.py dump-logits` in two fresh processes (A = reference, B = check) on real prompts teacher-forced over the reply. It also reports in-process logits three ways: eval with fp32 casts (old reference), under fp16 autocast, and with the fp32 casts undone (`fp16_recast`, which should match the reload if the cause above is right). Hard gate: top-1 matches between A and B, and the adapter changes the logits against the base model. If either fails, the run stops before SFT. The same check runs again on adapter v0.

## 2. Adapter v0

Expert data comes from the `walkthrough` gold plan in each train trial's `game.tw-pddl`. Each plan is stepped through `AlfworldEnv`, and every example is the baseline prompt (`build_prompt`, history window 8, scene on) with `Thought: … / Action: <expert command>` as the target. A plan with any noop, or without a win, is dropped. Every game in the 30-game baseline pool and in the 60-game easy-three reserve is excluded.

CPU extraction on the box (`ALFWORLD_DATA` json_2.1.1, seed 0, 25 per type):

| | value |
|---|---|
| trajectories | 150 (25 per type), 150 tried, 0 rejected; gold-plan replay 100% |
| step examples | 858 (pick_and_place 104, look 88, heat 148, cool 154, clean 156, two_obj 208) |
| plan length | mean 5.72, median 6, max 10 steps |
| tokens, prompt + target (Qwen2.5 tokenizer, chat template) | median 261, p95 409, p99 473, max 584; 235,755 total |
| target tokens | median 27, max 43 |
| targets that parse back to the expert action | 858 / 858, none piped |
| overlap with the baseline 30 / eval reserve | 0 / 0 |

Training: Qwen2.5-1.5B-Instruct, NF4 + double quant, fp16 compute, LoRA r16, alpha 32, dropout 0.05, all linear projections, lr 1e-4 (warmup, then linear decay), paged 8-bit AdamW, micro-batch 4 padded to the longest, grad accumulation 2, loss on the reply only. Epochs: 2 if two epochs fit in 2 h at the smoke run's seconds per token, else 1. The adapter is saved once to `adapter_v0` with `FROZEN.json` (sha256, settings) and is never trained again.

Known limit: gold plans walk straight to the object, so they show no search and no recovery from a noop.

## 3. Re-measure

Same 30 games (5 per type, seed 0), 40 steps, scene on, sampled at temperature 0.7 like the baseline, batch 8 (the baseline used batch 1, so the sampling draws differ). Gate: at least 5% on 3 or more types. If it fails, the three easiest types (highest success, then the usual ALFWorld order) are measured on 10 games each from the reserve, in the same run. The projection is recomputed from these timings at 40 steps and at the measured mean and median step counts. Configs are not changed by the script.

## T4 result (Kaggle Version #1, commit `ccd9d36`, Tesla T4, 2053 s)

Run: https://www.kaggle.com/code/namanraii23/hunch-phase0-warmstart

| Step | Result |
|---|---|
| Prompt | `TEMPLATE_HASH` `95b98f35ae20…`, no pipe in the template, scene on |
| Extract | 150 trajectories, 858 examples, 25 per type, 0 overlap with eval pools |
| Round-trip, smoke | fresh B vs fresh A: max abs diff 0.0, top-1 agree 48/48, pass |
| Adapter v0 SFT | 2 epochs, 216 steps, loss 1.5624 → 0.0059, 593 s, peak 7.13 GB, frozen |
| Round-trip, v0 | fresh B vs fresh A: max abs diff 0.0, top-1 agree 1.0, pass |
| Re-measure, 30 games, 40 steps, batch 8 | 5/30 (16.7%); pick_and_place 1/5, cool 1/5, clean 3/5, look 0/5, heat 0/5, two_obj 0/5 |
| Gate | 3 types at or above 5%: pass. Easy-three fallback not run. |
| Other rates | parse failures 0.0, piped actions 0.0, noop 0.894 |

The five wins ended in 4 to 6 steps. The other 25 episodes ran all 40 steps.

The in-process training model still differs from the fresh reload (max abs diff about 1.0 on the smoke, top-1 agree 47/48; about 1.6 on v0, top-1 agree 1.0), and undoing the fp32 casts (`fp16_recast`) did not close that gap. So the earlier fp32-cast explanation is not confirmed. Two fresh reloads through the same load path agree exactly, which is the check Naman asked for.

Cycle projection at batch 8: at 40 steps, 2.30 h (QLoRA night on 800 examples) or 2.44 h (1,500); at the measured mean of 34.27 steps, 1.99 h or 2.13 h. `configs/full.yaml` now uses `max_steps: 40`, `day_episodes: 60`, `pool_size: 3553`.
