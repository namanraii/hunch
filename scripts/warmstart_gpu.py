"""Phase 0 warm-start on one T4: fix check, adapter round-trip, adapter v0, re-measure.

Naman's order, nothing more (no probes, no experiment matrix):

  1. prompt_check     the hashed template now shows one legal command; record TEMPLATE_HASH
     extract          ~150 clean expert trajectories (25 per type) from the train gold plans,
                      stepped through ALFWorld; disjoint from every evaluation game
     roundtrip_smoke  short QLoRA run on real expert examples -> save -> reload the adapter in
                      two fresh processes through `load_adapter_model` and compare logits.
                      HARD GATE: top-1 must match between the two fresh reloads, and the
                      adapter must change the logits. Otherwise stop before any SFT.
  2. sft_v0           SFT adapter v0 (NF4, fp16 compute, r16, alpha 32, lr 1e-4, 1 or 2
                      epochs chosen from measured timing). Saved once, frozen, never trained again.
     roundtrip_v0     the same fresh-process check on adapter v0
  3. remeasure_30     the same 30 baseline games (5 per type, seed 0), 40 steps, scene on
     remeasure_easy3  only if fewer than 3 types reach 5%: the 3 easiest types, 10 games each
     project          cycle projection from the new timings

Every stage writes `<out>/stages/<name>/result.json` and a DONE marker, so a rerun resumes.

    python scripts/warmstart_gpu.py --out /kaggle/working/warmstart --max-wall 41000
    python scripts/warmstart_gpu.py --out /tmp/ws_dry --cpu --model 0.5b --per-type 2 \
        --games 6 --max-steps 4 --smoke-steps 2 --sft-max-steps 4
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hunch.agent.expert import (  # noqa: E402
    ExpertExample,
    collect_expert,
    collection_stats,
    encode_example,
    from_jsonl,
    to_jsonl,
)
from hunch.agent.heuristic import (  # noqa: E402
    TransformersPolicy,
    load_adapter_model,
    load_model,
    parse_reply,
)
from hunch.agent.prompts import TEMPLATE, TEMPLATE_HASH  # noqa: E402
from hunch.envs.alfworld_env import TASK_TYPES, AlfworldEnv, GameEntry, build_catalog  # noqa: E402
from spike_gpu import (  # noqa: E402
    MODELS,
    Stages,
    cuda,
    peak_gb,
    pick_games,
    reset_peak,
    run_episodes,
    summarize,
    sync,
    write_json,
)

ROOT = Path(__file__).resolve().parent.parent
# Standard ALFWorld difficulty order, used only to break ties when picking the easy three.
EASY_ORDER = (
    "pick_and_place",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place",
)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class GateFailed(RuntimeError):
    """A hard gate failed. Later stages must not run."""


def _torch() -> Any:
    import torch

    return torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pctl(values: list[int], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    k = (len(ordered) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo))


def reserve_pools(
    catalog: list[GameEntry], baseline: list[GameEntry], per_type: int, seed: int
) -> dict[str, list[GameEntry]]:
    """Per type: the 5 baseline games plus fresh train games up to `per_type` (seed fixed).

    Reserved for the easy-three fallback. Every reserved game is excluded from SFT data,
    so whichever three types turn out easiest, their 10 games are disjoint from training.
    """
    rng = random.Random(seed)
    base_ids = {g.game_id for g in baseline}
    pools: dict[str, list[GameEntry]] = {}
    for task_type in TASK_TYPES:
        kept = [g for g in baseline if g.task_type == task_type]
        rest = sorted(
            (
                e
                for e in catalog
                if e.split == "train" and e.task_type == task_type and e.game_id not in base_ids
            ),
            key=lambda e: e.game_id,
        )
        kept.extend(rng.sample(rest, max(0, per_type - len(kept))))
        pools[task_type] = kept
    return pools


# ---------------------------------------------------------------------------- logits
def probe_inputs(tokenizer: Any, examples: list[ExpertExample], n: int, positions: int) -> dict:
    """Fixed token ids for the logit comparison: real prompts, teacher-forced on the reply."""
    picked: list[ExpertExample] = []
    seen: set[str] = set()
    for ex in examples:
        if ex.step >= 1 and ex.task_type not in seen:
            picked.append(ex)
            seen.add(ex.task_type)
        if len(picked) >= n:
            break
    rows = []
    for ex in picked:
        ids, labels = encode_example(tokenizer, ex.prompt, ex.target)
        start = labels.index(next(x for x in labels if x != -100)) - 1
        rows.append(
            {
                "game_id": ex.game_id,
                "step": ex.step,
                "input_ids": ids,
                "first": start,
                "positions": min(positions, len(ids) - start - 1),
            }
        )
    return {"rows": rows}


def compute_logits(model: Any, probes: dict, *, autocast: bool = False) -> np.ndarray:
    """Logits at the last prompt token and the first reply positions, stacked [P, vocab]."""
    torch = _torch()
    device = next(model.parameters()).device
    outs = []
    for row in probes["rows"]:
        ids = torch.tensor([row["input_ids"]], device=device)
        with torch.no_grad():
            if autocast and device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(input_ids=ids, use_cache=False).logits
            else:
                logits = model(input_ids=ids, use_cache=False).logits
        first, k = row["first"], row["positions"]
        outs.append(logits[0, first : first + k].float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def compare(ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    diff = np.abs(ref - got)
    ref_top = ref.argmax(-1)
    got_top = got.argmax(-1)
    srt = np.sort(ref, axis=-1)
    margin = srt[:, -1] - srt[:, -2]
    bad = np.nonzero(ref_top != got_top)[0]
    return {
        "positions": int(ref.shape[0]),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "argmax_match": bool(len(bad) == 0),
        "argmax_agree_frac": float((ref_top == got_top).mean()),
        "ref_min_top1_margin": float(margin.min()),
        "mismatches": [{"pos": int(i), "ref_top1_margin": float(margin[i])} for i in bad[:20]],
    }


def dump_logits_main(argv: list[str]) -> None:
    """Fresh-process half of the round-trip: load through `load_adapter_model` and dump."""
    parser = argparse.ArgumentParser(prog="warmstart_gpu.py dump-logits")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cpu-dtype", default="float32")
    args = parser.parse_args(argv)
    torch = _torch()
    torch.manual_seed(0)
    probes = json.loads(args.probes.read_text())
    model, _tok = load_adapter_model(
        args.model, args.adapter, quantize=not args.cpu, dtype=args.cpu_dtype
    )
    adapted = compute_logits(model, probes)
    with model.disable_adapter():
        base = compute_logits(model, probes)
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    np.savez(args.out, adapted=adapted, base=base)
    print(json.dumps({"ok": True, "param_dtypes": dtypes, "positions": int(adapted.shape[0])}))


def fresh_dump(args: argparse.Namespace, adapter: Path, probes: Path, out: Path) -> dict:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "dump-logits",
        "--model",
        args.model_name,
        "--adapter",
        str(adapter),
        "--probes",
        str(probes),
        "--out",
        str(out),
    ]
    if args.cpu:
        cmd += ["--cpu", "--cpu-dtype", args.cpu_dtype]
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    if proc.returncode != 0:
        raise GateFailed(f"fresh reload failed:\n{proc.stderr[-3000:]}")
    last = [line for line in proc.stdout.splitlines() if line.startswith("{")][-1]
    info: dict[str, Any] = json.loads(last)
    info["seconds"] = time.time() - started
    return info


def recast_like_reload(model: Any, dtype: Any) -> int:
    """Undo `prepare_model_for_kbit_training` on the frozen base: fp32 non-4-bit -> load dtype.

    LoRA weights stay fp32, exactly as `PeftModel.from_pretrained` loads them.
    """
    torch = _torch()
    count = 0
    for name, param in model.named_parameters():
        if "lora_" in name or param.__class__.__name__ == "Params4bit":
            continue
        if param.dtype == torch.float32 and dtype != torch.float32:
            param.data = param.data.to(dtype)
            count += 1
    return count


def roundtrip(
    args: argparse.Namespace,
    tag: str,
    adapter: Path,
    probes_path: Path,
    inproc: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Two fresh reloads (A = reference through the load path, B = check) plus in-process."""
    work = args.out / "roundtrip" / tag
    work.mkdir(parents=True, exist_ok=True)
    info_a = fresh_dump(args, adapter, probes_path, work / "fresh_a.npz")
    info_b = fresh_dump(args, adapter, probes_path, work / "fresh_b.npz")
    a = np.load(work / "fresh_a.npz")
    b = np.load(work / "fresh_b.npz")
    result: dict[str, Any] = {
        "adapter": str(adapter),
        "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
        "fresh_a": info_a,
        "fresh_b": info_b,
        "fresh_b_vs_fresh_a": compare(a["adapted"], b["adapted"]),
        "adapter_effect_vs_base": compare(a["base"], a["adapted"]),
        "in_process_vs_fresh_a": {k: compare(a["adapted"], v) for k, v in inproc.items()},
    }
    gate = result["fresh_b_vs_fresh_a"]["argmax_match"]
    effect = result["adapter_effect_vs_base"]["max_abs_diff"] > 0.0
    result["gate"] = {
        "fresh_reload_top1_match": gate,
        "adapter_changes_logits": effect,
        "pass": bool(gate and effect),
    }
    if "fp16_recast" in inproc:
        result["root_cause_check"] = {
            "recast_matches_reload_top1": result["in_process_vs_fresh_a"]["fp16_recast"][
                "argmax_match"
            ],
            "note": "in-process model with prepare_model_for_kbit_training's fp32 casts undone",
        }
    write_json(work / "compare.json", result)
    # Full-vocab logit dumps are ~60 MB each; compare.json keeps every number that matters.
    for name in ("fresh_a.npz", "fresh_b.npz"):
        (work / name).unlink(missing_ok=True)
    return result


# ---------------------------------------------------------------------------- training
def micro_batches(lengths: list[int], micro: int, seed: int, chunk: int = 64) -> list[list[int]]:
    """Shuffle, then sort by length inside chunks so padding to the longest stays small."""
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    batches: list[list[int]] = []
    for start in range(0, len(order), chunk):
        part = sorted(order[start : start + chunk], key=lambda i: lengths[i])
        batches.extend(part[i : i + micro] for i in range(0, len(part), micro))
    rng.shuffle(batches)
    return batches


def collate(encoded: list[tuple[list[int], list[int]]], idx: list[int], pad: int) -> Any:
    torch = _torch()
    width = max(len(encoded[i][0]) for i in idx)
    ids = torch.full((len(idx), width), pad, dtype=torch.long)
    labels = torch.full((len(idx), width), -100, dtype=torch.long)
    mask = torch.zeros((len(idx), width), dtype=torch.long)
    for row, i in enumerate(idx):
        x, y = encoded[i]
        ids[row, : len(x)] = torch.tensor(x)
        labels[row, : len(y)] = torch.tensor(y)
        mask[row, : len(x)] = 1
    return ids, labels, mask


class Trainer:
    """QLoRA on the 1.5B: NF4 + double quant, fp16 compute, r16, alpha 32, paged 8-bit AdamW."""

    def __init__(self, args: argparse.Namespace) -> None:
        import peft

        self.args = args
        torch = _torch()
        torch.manual_seed(args.seed)
        model, tok = load_model(args.model_name, quantize=not args.cpu, dtype=args.cpu_dtype)
        self.load_dtype = torch.float16 if not args.cpu else getattr(torch, args.cpu_dtype)
        model.config.use_cache = False
        model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lora = peft.LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGETS,
        )
        self.model = peft.get_peft_model(model, lora)
        self.tok = tok
        self.trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def train(
        self,
        encoded: list[tuple[list[int], list[int]]],
        *,
        epochs: int,
        max_steps: int | None,
        lr: float,
        tag: str,
    ) -> dict[str, Any]:
        torch = _torch()
        args = self.args
        params = [p for p in self.model.parameters() if p.requires_grad]
        if cuda():
            import bitsandbytes as bnb

            optimizer = bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=0.0)
        else:
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        lengths = [len(x) for x, _ in encoded]
        per_epoch = math.ceil(math.ceil(len(encoded) / args.micro_batch) / args.grad_accum)
        total = per_epoch * epochs if max_steps is None else min(max_steps, per_epoch * epochs)
        warm = max(1, min(10, total // 20))

        def schedule(step: int) -> float:
            if step < warm:
                return (step + 1) / warm
            return max(0.0, (total - step) / max(1, total - warm))

        sched = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        scaler = torch.amp.GradScaler("cuda", enabled=cuda())
        pad = int(self.tok.pad_token_id)
        self.model.train()
        reset_peak()
        step = 0
        losses: list[float] = []
        step_times: list[float] = []
        step_tokens: list[int] = []
        epoch_seconds: list[float] = []
        tokens_seen = 0
        started = time.perf_counter()
        for epoch in range(epochs):
            e0 = time.perf_counter()
            batches = micro_batches(lengths, args.micro_batch, args.seed + epoch)
            for b0 in range(0, len(batches), args.grad_accum):
                if step >= total:
                    break
                group = batches[b0 : b0 + args.grad_accum]
                sync()
                t0 = time.perf_counter()
                loss_sum = 0.0
                toks = 0
                for idx in group:
                    ids, labels, mask = collate(encoded, idx, pad)
                    ids, labels, mask = (t.to(self.model.device) for t in (ids, labels, mask))
                    with torch.autocast("cuda", dtype=torch.float16, enabled=cuda()):
                        out = self.model(input_ids=ids, attention_mask=mask, labels=labels)
                    scaler.scale(out.loss / len(group)).backward()
                    loss_sum += float(out.loss.detach()) / len(group)
                    toks += int(mask.sum())
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                sched.step()
                sync()
                step_times.append(time.perf_counter() - t0)
                step_tokens.append(toks)
                tokens_seen += toks
                losses.append(loss_sum)
                step += 1
                if step % 10 == 0 or step == 1 or step == total:
                    print(
                        f"  [{tag}] epoch {epoch} step {step}/{total} loss {loss_sum:.4f} "
                        f"{step_times[-1]:.2f}s lr {sched.get_last_lr()[0]:.2e} "
                        f"peak {peak_gb() or 0:.2f}GB",
                        flush=True,
                    )
            epoch_seconds.append(time.perf_counter() - e0)
        seconds = time.perf_counter() - started
        warm_times = step_times[2:] if len(step_times) > 4 else step_times
        warm_tokens = step_tokens[2:] if len(step_tokens) > 4 else step_tokens
        return {
            "optimizer_steps": step,
            "planned_steps": total,
            "epochs": epochs,
            "micro_batch": args.micro_batch,
            "grad_accum": args.grad_accum,
            "lr": lr,
            "warmup_steps": warm,
            "train_seconds": seconds,
            "epoch_seconds": epoch_seconds,
            "tokens_seen": tokens_seen,
            "seconds_per_token": sum(warm_times) / max(1, sum(warm_tokens)),
            "seconds_per_step_median": statistics.median(step_times) if step_times else None,
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "loss_last10_mean": statistics.mean(losses[-10:]) if losses else None,
            "all_losses_finite": all(math.isfinite(x) for x in losses),
            "peak_gb": peak_gb(),
            "trainable_params": self.trainable,
        }

    def inprocess_logits(self, probes: dict) -> dict[str, np.ndarray]:
        """The three in-process views. The last one mutates the model, so it runs last."""
        model = self.model
        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        views = {
            "train_numerics_no_autocast": compute_logits(model, probes, autocast=False),
            "train_numerics_autocast_fp16": compute_logits(model, probes, autocast=True),
        }
        self.recast = recast_like_reload(model, self.load_dtype)
        views["fp16_recast"] = compute_logits(model, probes, autocast=False)
        return views

    def close(self) -> None:
        del self.model
        gc.collect()
        if cuda():
            _torch().cuda.empty_cache()


# ---------------------------------------------------------------------------- run
class Warmstart:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out: Path = args.out
        self.stages = Stages(self.out)
        cache = self.out / "catalog.json"
        if cache.exists():
            self.catalog = [GameEntry(**row) for row in json.loads(cache.read_text())]
        else:
            self.catalog = build_catalog()
            write_json(cache, [e.__dict__ for e in self.catalog])
        self.baseline = pick_games(self.catalog, args.games, args.seed)
        self.reserve = reserve_pools(self.catalog, self.baseline, args.easy_per_type, args.seed)
        self.eval_ids = {g.game_id for g in self.baseline} | {
            g.game_id for pool in self.reserve.values() for g in pool
        }
        write_json(
            self.out / "eval_games.json",
            {
                "baseline_30": [g.__dict__ for g in self.baseline],
                "easy_reserve": {t: [g.game_id for g in p] for t, p in self.reserve.items()},
            },
        )
        self.t0 = time.time()
        self.deadline = (self.t0 + args.max_wall) if args.max_wall else None
        self.probes_path = self.out / "probes.json"
        self.data_path = self.out / "expert" / "expert_examples.jsonl"
        self.baseline_ref = self._spike_ref()

    def past_wall(self) -> bool:
        return self.deadline is not None and time.time() >= self.deadline

    def _spike_ref(self) -> dict[str, Any]:
        path = ROOT / "docs" / "spike_g0_kaggle_results.json"
        if not path.exists():
            return {}
        data: dict[str, Any] = json.loads(path.read_text())
        return data

    def _tokenizer(self) -> Any:
        import transformers

        return transformers.AutoTokenizer.from_pretrained(self.args.model_name)

    def _encoded(self) -> tuple[list[ExpertExample], list[tuple[list[int], list[int]]]]:
        examples = from_jsonl(self.data_path)
        tok = self._tokenizer()
        encoded = [encode_example(tok, ex.prompt, ex.target) for ex in examples]
        keep = [i for i, (x, _) in enumerate(encoded) if len(x) <= self.args.max_seq_len]
        return [examples[i] for i in keep], [encoded[i] for i in keep]

    # stages ----------------------------------------------------------------------------
    def stage_prompt_check(self) -> dict[str, Any]:
        action_line = [line for line in TEMPLATE.splitlines() if line.startswith("Action:")]
        return {
            "template_hash": TEMPLATE_HASH,
            "action_line": action_line,
            "pipe_in_template": " | " in TEMPLATE,
            "scene_in_prompt": True,
        }

    def stage_extract(self) -> dict[str, Any]:
        env = AlfworldEnv()
        started = time.time()
        col = collect_expert(
            env,
            self.catalog,
            per_type=self.args.per_type,
            seed=self.args.seed,
            exclude=self.eval_ids,
        )
        env.close()
        stats = collection_stats(col)
        stats["extract_seconds"] = time.time() - started
        train_ids = {t.game_id for t in col.trajectories}
        stats["overlap_with_baseline_30"] = len(train_ids & {g.game_id for g in self.baseline})
        stats["overlap_with_eval_reserve"] = len(train_ids & self.eval_ids)
        stats["all_train_split"] = all(gid.split("/")[1] == "train" for gid in train_ids)
        if stats["overlap_with_eval_reserve"]:
            raise GateFailed("expert games overlap the evaluation games")
        n = to_jsonl(col.trajectories, self.data_path)
        write_json(self.out / "expert" / "rejected.json", col.rejected)
        write_json(self.out / "expert" / "train_games.json", sorted(train_ids))
        examples = from_jsonl(self.data_path)
        parsed = [parse_reply(ex.target) for ex in examples]
        stats["targets_parse_ok"] = sum(
            p.ok and p.action == ex.action and not p.piped
            for p, ex in zip(parsed, examples, strict=True)
        )
        stats["targets_total"] = n
        if stats["targets_parse_ok"] != n:
            raise GateFailed("some SFT targets do not parse back to the expert action")
        tok = self._tokenizer()
        lens: list[int] = []
        target_lens: list[int] = []
        for ex in examples:
            ids, labels = encode_example(tok, ex.prompt, ex.target)
            lens.append(len(ids))
            target_lens.append(sum(1 for y in labels if y != -100))
        stats["tokens"] = {
            "prompt_plus_target": {
                "median": pctl(lens, 0.5),
                "p95": pctl(lens, 0.95),
                "p99": pctl(lens, 0.99),
                "max": max(lens),
                "mean": statistics.mean(lens),
                "total": sum(lens),
            },
            "target": {"median": pctl(target_lens, 0.5), "max": max(target_lens)},
            "over_max_seq_len": sum(1 for x in lens if x > self.args.max_seq_len),
            "max_seq_len": self.args.max_seq_len,
        }
        write_json(self.probes_path, probe_inputs(tok, examples, 4, self.args.probe_positions))
        return stats

    def stage_roundtrip_smoke(self) -> dict[str, Any]:
        _examples, encoded = self._encoded()
        probes = json.loads(self.probes_path.read_text())
        trainer = Trainer(self.args)
        train = trainer.train(
            encoded, epochs=1, max_steps=self.args.smoke_steps, lr=1e-4, tag="smoke"
        )
        adapter = self.out / "adapter_smoke"
        trainer.model.save_pretrained(str(adapter))
        inproc = trainer.inprocess_logits(probes)
        recast = trainer.recast
        trainer.close()
        rt = roundtrip(self.args, "smoke", adapter, self.probes_path, inproc)
        rt["train"] = train
        rt["params_recast_to_load_dtype"] = recast
        rt["root_cause"] = (
            "The spike's reference logits came from the training process after "
            "prepare_model_for_kbit_training, which casts every non-4-bit weight (embeddings, "
            "RMSNorms, tied lm_head) to fp32. The reload keeps them fp16. The probe was random "
            "token ids, where the top-2 logits are nearly tied, so a ~0.05 drift flipped top-1. "
            "Here the reference goes through the same load path in a fresh process."
        )
        if not rt["gate"]["pass"]:
            write_json(self.out / "stages" / "roundtrip_smoke" / "diagnostics.json", rt)
            raise GateFailed(f"adapter round-trip gate failed: {json.dumps(rt['gate'])}")
        return rt

    def _choose_epochs(self, encoded: list[tuple[list[int], list[int]]]) -> dict[str, Any]:
        if self.args.epochs in ("1", "2"):
            return {"epochs": int(self.args.epochs), "rule": "fixed by --epochs"}
        smoke = (self.stages.result("roundtrip_smoke") or {}).get("train") or {}
        spt = smoke.get("seconds_per_token")
        tokens = sum(len(x) for x, _ in encoded)
        est = tokens * spt if spt else None
        budget = self.args.sft_budget_hours * 3600
        epochs = 2 if est is not None and 2 * est <= budget else 1
        return {
            "epochs": epochs,
            "estimated_seconds_per_epoch": est,
            "budget_seconds": budget,
            "rule": "2 epochs if 2 x (tokens x smoke seconds/token) fits the budget, else 1",
        }

    def stage_sft_v0(self) -> dict[str, Any]:
        examples, encoded = self._encoded()
        adapter = self.out / "adapter_v0"
        if (adapter / "FROZEN.json").exists():
            raise GateFailed("adapter_v0 is already frozen; refusing to train it again")
        choice = self._choose_epochs(encoded)
        probes = json.loads(self.probes_path.read_text())
        trainer = Trainer(self.args)
        train = trainer.train(
            encoded,
            epochs=choice["epochs"],
            max_steps=self.args.sft_max_steps,
            lr=1e-4,
            tag="sft_v0",
        )
        trainer.model.save_pretrained(str(adapter))
        inproc = trainer.inprocess_logits(probes)
        trainer.close()
        np.savez(self.out / "roundtrip" / "v0_inprocess.npz", **inproc)
        frozen = {
            "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
            "base_model": self.args.model_name,
            "quant": "nf4+double_quant" if not self.args.cpu else f"none/{self.args.cpu_dtype}",
            "compute_dtype": "float16",
            "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": LORA_TARGETS},
            "lr": 1e-4,
            "epochs": choice["epochs"],
            "examples": len(examples),
            "trajectories": len({ex.game_id for ex in examples}),
            "template_hash": TEMPLATE_HASH,
            "scene_in_prompt": True,
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "note": "frozen; do not keep training this adapter",
        }
        write_json(adapter / "FROZEN.json", frozen)
        return {
            "epoch_choice": choice,
            "examples": len(examples),
            "train": train,
            "frozen": frozen,
            "seconds_per_example_epoch": train["train_seconds"]
            / max(1, len(examples) * choice["epochs"]),
        }

    def stage_roundtrip_v0(self) -> dict[str, Any]:
        loaded = np.load(self.out / "roundtrip" / "v0_inprocess.npz")
        inproc = {k: loaded[k] for k in loaded.files}
        rt = roundtrip(self.args, "v0", self.out / "adapter_v0", self.probes_path, inproc)
        (self.out / "roundtrip" / "v0_inprocess.npz").unlink(missing_ok=True)
        if not rt["gate"]["pass"]:
            write_json(self.out / "stages" / "roundtrip_v0" / "diagnostics.json", rt)
            raise GateFailed(f"adapter v0 round-trip failed: {json.dumps(rt['gate'])}")
        return rt

    def _measure(self, games: list[GameEntry], name: str) -> dict[str, Any]:
        model, tok = load_adapter_model(
            self.args.model_name,
            str(self.out / "adapter_v0"),
            quantize=not self.args.cpu,
            dtype=self.args.cpu_dtype,
        )
        policy = TransformersPolicy(
            self.args.model_name,
            model=model,
            tokenizer=tok,
            max_new_tokens=self.args.max_new_tokens,
            temperature=0.7,
            scene_in_prompt=True,
            seed=self.args.seed,
        )
        jsonl = self.out / "remeasure" / f"{name}.jsonl"
        run = run_episodes(
            policy,
            games,
            batch=self.args.eval_batch,
            max_steps=self.args.max_steps,
            jsonl=jsonl,
            seed=self.args.seed,
            deadline=self.deadline,
        )
        rows = run["rows"]
        summary = summarize(rows)
        steps = [r["n_steps"] for r in rows]
        wins = [r["n_steps"] for r in rows if r["success"]]
        wall = run["wall_seconds_this_session"]
        n_session = run["episodes_this_session"]
        del policy, model
        gc.collect()
        if cuda():
            _torch().cuda.empty_cache()
        return {
            "adapter": "adapter_v0",
            "games": len(games),
            "episodes": len(rows),
            "max_steps": self.args.max_steps,
            "batch": self.args.eval_batch,
            "decoding": "sampled, temperature 0.7, same as the baseline",
            "scene_in_prompt": True,
            "template_hash": TEMPLATE_HASH,
            "summary": summary,
            "steps_median": statistics.median(steps) if steps else None,
            "steps_mean": statistics.mean(steps) if steps else None,
            "success_steps_median": statistics.median(wins) if wins else None,
            "success_steps_max": max(wins) if wins else None,
            "wall_seconds_this_session": wall,
            "episodes_this_session": n_session,
            "steps_this_session": sum(r["n_steps"] for r in rows[len(rows) - n_session :]),
            "seconds_per_episode_effective": wall / n_session if n_session else None,
            "peak_gb": run["peak_gb_this_session"],
            "jsonl": str(jsonl),
            "stopped_early": len(rows) < len(games),
            "gate_types_at_or_above_5pct": summary.get("types_at_or_above_5pct", []),
            "gate_pass": len(summary.get("types_at_or_above_5pct", [])) >= 3,
        }

    def stage_remeasure_30(self) -> dict[str, Any]:
        result = self._measure(self.baseline, "v0_baseline30")
        ref = (self.baseline_ref.get("baseline_1.5b") or {}).get("summary") or {}
        result["spike_baseline_1.5b"] = {
            "success_overall": ref.get("success_overall"),
            "success_by_type": ref.get("success_by_type"),
            "noop_rate": ref.get("noop_rate"),
            "piped_action_rate": ref.get("piped_action_rate"),
            "mean_steps": ref.get("mean_steps"),
        }
        return result

    def easy_three(self, measured: dict[str, Any]) -> list[str]:
        by_type = measured["summary"].get("success_by_type", {})
        rows = []
        for t in TASK_TYPES:
            jsonl = Path(measured["jsonl"])
            noop = [
                json.loads(line)["noop_rate"]
                for line in jsonl.read_text().splitlines()
                if line.strip() and json.loads(line)["task_type"] == t
            ]
            succ = (by_type.get(t) or {}).get("success") or 0.0
            rows.append((-succ, EASY_ORDER.index(t), statistics.mean(noop) if noop else 1.0, t))
        return [r[3] for r in sorted(rows)[:3]]

    def stage_remeasure_easy3(self) -> dict[str, Any]:
        first = self.stages.result("remeasure_30") or {}
        types = self.easy_three(first)
        games = [g for t in types for g in self.reserve[t]]
        result = self._measure(games, "v0_easy3")
        result["types"] = types
        result["selection"] = "highest success, then ALFWorld easy order, then lowest noop rate"
        train_ids = set(json.loads((self.out / "expert" / "train_games.json").read_text()))
        result["overlap_with_train"] = len(train_ids & {g.game_id for g in games})
        result["gate_pass"] = len(result["gate_types_at_or_above_5pct"]) >= 3
        return result

    def stage_project(self) -> dict[str, Any]:
        import yaml

        cfg = yaml.safe_load((ROOT / "configs" / "full.yaml").read_text())
        day = int(cfg["env"]["day_episodes"])
        dreams = int(cfg["sleep"]["dream"]["max_continuations"])
        ab = 2 * int(cfg["sleep"]["distill"]["ab_games"])
        canary = int(cfg["env"]["canary_games"])
        sft = self.stages.result("sft_v0") or {}
        spe_ex = sft.get("seconds_per_example_epoch")
        fwd = (self.baseline_ref.get("capture_1.5b") or {}).get("forward_tokens_per_second")
        out: dict[str, Any] = {
            "inputs": {
                "day_episodes": day,
                "dream_continuations": dreams,
                "skill_ab_episodes": ab,
                "canary_games": canary,
                "sft_seconds_per_example_epoch": spe_ex,
                "forward_tokens_per_second_spike": fwd,
            }
        }
        for name in ("remeasure_30", "remeasure_easy3"):
            m = self.stages.result(name)
            if not m or not m.get("episodes_this_session"):
                continue
            per_step = m["wall_seconds_this_session"] / max(1, m["steps_this_session"])
            prompt_tokens = m["summary"]["mean_prompt_tokens_per_episode"]
            scen: dict[str, Any] = {}
            for label, steps in (
                ("cap40_every_episode_runs_40", float(self.args.max_steps)),
                ("measured_mean_steps", float(m["steps_mean"])),
                ("measured_median_steps", float(m["steps_median"])),
            ):
                spe = per_step * steps
                probe_per_ep = prompt_tokens * (steps / m["steps_mean"]) / fwd if fwd else 0.0
                probe = day * probe_per_ep
                rows = {
                    "day": day * spe,
                    "dreams": dreams * spe,
                    "skill_ab": ab * spe,
                    "canary": canary * spe,
                    "probe_refresh": probe,
                }
                fixed = sum(rows.values())
                q = {
                    k: (n * 2 * spe_ex if spe_ex else None)
                    for k, n in (("800", 800), ("1500", 1500))
                }
                entry: dict[str, Any] = {
                    "steps_per_episode": steps,
                    "seconds_per_episode_effective": spe,
                    "rows_seconds": rows,
                    "qlora_night_seconds": q,
                }
                for k, v in q.items():
                    if v is None:
                        continue
                    total = fixed + v
                    entry[f"total_hours_qlora_{k}"] = total / 3600
                    room = 3 * 3600 - (dreams + ab + canary) * spe - v
                    entry[f"max_day_episodes_within_3h_qlora_{k}"] = (
                        max(0, int(room // (spe + probe_per_ep))) if spe else None
                    )
                scen[label] = entry
            out[name] = {
                "batch": m["batch"],
                "seconds_per_step_effective": per_step,
                "scenarios": scen,
            }
        out["note"] = (
            "seconds per step is wall / steps for this session at the measured batch; QLoRA "
            "night = examples x 2 epochs x measured SFT seconds per example-epoch; probe refresh "
            "uses the spike's measured forward tokens/s. Configs are not changed by this script."
        )
        return out


def write_summary(ws: Warmstart, gate_error: str | None) -> dict[str, Any]:
    get = ws.stages.result
    ext = get("extract") or {}
    smoke = get("roundtrip_smoke") or {}
    v0rt = get("roundtrip_v0") or {}
    sft = get("sft_v0") or {}
    r30 = get("remeasure_30") or {}
    easy = get("remeasure_easy3") or {}

    def rt_view(rt: dict[str, Any]) -> dict[str, Any]:
        if not rt:
            return {}
        return {
            "gate": rt.get("gate"),
            "fresh_b_vs_fresh_a": rt.get("fresh_b_vs_fresh_a"),
            "adapter_effect_max_abs": (rt.get("adapter_effect_vs_base") or {}).get("max_abs_diff"),
            "in_process_vs_fresh_a": {
                k: {kk: v.get(kk) for kk in ("max_abs_diff", "argmax_match", "argmax_agree_frac")}
                for k, v in (rt.get("in_process_vs_fresh_a") or {}).items()
            },
        }

    def m_view(m: dict[str, Any]) -> dict[str, Any]:
        s = m.get("summary") or {}
        return {
            k: m.get(k)
            for k in (
                "types",
                "games",
                "episodes",
                "batch",
                "max_steps",
                "steps_mean",
                "steps_median",
                "seconds_per_episode_effective",
                "gate_pass",
                "gate_types_at_or_above_5pct",
                "stopped_early",
                "overlap_with_train",
            )
            if k in m
        } | {
            "success_overall": s.get("success_overall"),
            "success_by_type": {
                k: v.get("success") for k, v in (s.get("success_by_type") or {}).items()
            },
            "noop_rate": s.get("noop_rate"),
            "parse_failure_rate": s.get("parse_failure_rate"),
            "piped_action_rate": s.get("piped_action_rate"),
        }

    summary = {
        "template_hash": TEMPLATE_HASH,
        "prompt_check": get("prompt_check"),
        "extract": {
            k: ext.get(k)
            for k in (
                "trajectories",
                "examples",
                "by_type",
                "gold_replay_success_rate",
                "rejected",
                "overlap_with_baseline_30",
                "overlap_with_eval_reserve",
                "targets_parse_ok",
                "targets_total",
                "tokens",
                "plan_steps",
            )
        },
        "roundtrip_smoke": rt_view(smoke),
        "sft_v0": {
            "epoch_choice": sft.get("epoch_choice"),
            "examples": sft.get("examples"),
            "train": sft.get("train"),
            "adapter_sha256": (sft.get("frozen") or {}).get("adapter_sha256"),
        }
        if sft
        else {},
        "roundtrip_v0": rt_view(v0rt),
        "remeasure_30": m_view(r30) if r30 else {},
        "spike_baseline_1.5b": r30.get("spike_baseline_1.5b"),
        "remeasure_easy3": m_view(easy) if easy else {},
        "gate": {
            "baseline30_pass": r30.get("gate_pass"),
            "easy3_pass": easy.get("gate_pass") if easy else None,
        },
        "projection": get("project"),
        "gate_error": gate_error,
        "elapsed_seconds": time.time() - ws.t0,
    }
    write_json(ws.out / "summary.json", summary)
    merged = {
        p.parent.name: json.loads(p.read_text())
        for p in sorted((ws.out / "stages").glob("*/result.json"))
    }
    merged["gate_error"] = gate_error
    write_json(ws.out / "results.json", merged)
    return summary


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "dump-logits":
        dump_logits_main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="1.5b", choices=sorted(MODELS))
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--per-type", type=int, default=25)
    parser.add_argument("--easy-per-type", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-steps", type=int, default=10)
    parser.add_argument("--sft-max-steps", type=int, default=None)
    parser.add_argument("--epochs", default="auto", choices=["auto", "1", "2"])
    parser.add_argument("--sft-budget-hours", type=float, default=2.0)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--probe-positions", type=int, default=12)
    parser.add_argument("--max-wall", type=float, default=None)
    parser.add_argument("--stages", nargs="+", default=None, help="run only these stages")
    parser.add_argument("--cpu", action="store_true", help="dry run: no bnb, fp32, tiny sizes")
    parser.add_argument("--cpu-dtype", default="float32")
    args = parser.parse_args()
    args.model_name = MODELS[args.model]
    args.out.mkdir(parents=True, exist_ok=True)
    ws = Warmstart(args)
    order: list[tuple[str, Callable[[], dict[str, Any]]]] = [
        ("prompt_check", ws.stage_prompt_check),
        ("extract", ws.stage_extract),
        ("roundtrip_smoke", ws.stage_roundtrip_smoke),
        ("sft_v0", ws.stage_sft_v0),
        ("roundtrip_v0", ws.stage_roundtrip_v0),
        ("remeasure_30", ws.stage_remeasure_30),
    ]
    gate_error: str | None = None
    skipped: list[str] = []
    try:
        for name, fn in order:
            if args.stages and name not in args.stages:
                continue
            if ws.past_wall():
                skipped.append(name)
                continue
            ws.stages.run(name, fn)
        r30 = ws.stages.result("remeasure_30")
        easy_wanted = not args.stages or "remeasure_easy3" in args.stages
        if r30 and not r30.get("gate_pass") and easy_wanted:
            if ws.past_wall():
                skipped.append("remeasure_easy3")
            else:
                ws.stages.run("remeasure_easy3", ws.stage_remeasure_easy3)
    except GateFailed as exc:
        gate_error = str(exc)
        print(f"[GATE] {gate_error}", flush=True)
    if ws.stages.result("remeasure_30"):
        result = ws.stage_project()
        write_json(args.out / "stages" / "project" / "result.json", result)
    if skipped:
        write_json(args.out / "stages" / "wall" / "result.json", {"skipped": skipped})
    summary = write_summary(ws, gate_error)
    print(json.dumps(summary, indent=2, default=str))
    if gate_error:
        sys.exit(2)


if __name__ == "__main__":
    main()
