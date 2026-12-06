"""Phase 0 GPU spike: spec steps 3-7. Every stage is resumable.

Each stage writes `<out>/stages/<name>/result.json` and then a `DONE` marker. A rerun
skips finished stages, and the baseline resumes from its per-episode JSONL, so a Colab
disconnect loses at most one episode.

    python scripts/spike_gpu.py --out /content/drive/MyDrive/hunch/spike
    python scripts/spike_gpu.py --out /tmp/dry --cpu --models 0.5b --games 2 --max-steps 4 \
        --no-scene-in-prompt

Stages, in order:
  load_<m>      num_hidden_layers, hidden_size, layers kept, load time, peak memory
  capture_<m>   cosine(generate hidden, second forward) and capture overhead
  parse_<m>     one greedy step on every baseline game (stable parse check)
  baseline_<m>  30 games, max 40 steps, gut off, no skills, JSONL per episode
  batch_1.5b    batch 1 / 4 / 8 on a handful of games (OOM is a result)
  qlora_1.5b    QLoRA smoke test, adapter saved, reference logits saved
  reload_1.5b   adapter reloaded in a fresh process, logits compared
  project       full-cycle projection from the measurements
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from hunch.agent.heuristic import TransformersPolicy, gut_layers, load_model
from hunch.envs.alfworld_env import TASK_TYPES, AlfworldEnv, GameEntry, build_catalog
from hunch.types import Context

MODELS = {"0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "1.5b": "Qwen/Qwen2.5-1.5B-Instruct"}
GB = 1024**3


# ---------------------------------------------------------------------------- utilities
def _torch() -> Any:
    import torch

    return torch


def cuda() -> bool:
    return bool(_torch().cuda.is_available())


def reset_peak() -> None:
    if cuda():
        _torch().cuda.synchronize()
        _torch().cuda.reset_peak_memory_stats()


def peak_gb() -> float | None:
    if not cuda():
        return None
    _torch().cuda.synchronize()
    return float(_torch().cuda.max_memory_allocated()) / GB


def sync() -> None:
    if cuda():
        _torch().cuda.synchronize()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.replace(path)


class Stages:
    def __init__(self, out: Path) -> None:
        self.out = out
        self.root = out / "stages"

    def done(self, name: str) -> bool:
        return (self.root / name / "DONE").exists()

    def result(self, name: str) -> dict[str, Any] | None:
        path = self.root / name / "result.json"
        if not path.exists():
            return None
        data: dict[str, Any] = json.loads(path.read_text())
        return data

    def run(self, name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any] | None:
        if self.done(name):
            print(f"[skip] {name} already DONE")
            return self.result(name)
        print(f"[run ] {name}", flush=True)
        started = time.time()
        try:
            payload = fn()
        except Exception as exc:  # noqa: BLE001 - every failure is recorded, then re-raised
            write_json(
                self.root / name / "error.json",
                {"error": repr(exc), "traceback": traceback.format_exc()},
            )
            raise
        payload["stage_seconds"] = time.time() - started
        write_json(self.root / name / "result.json", payload)
        (self.root / name / "DONE").write_text("done\n")
        print(json.dumps(payload, indent=2, default=str), flush=True)
        return payload


def pick_games(catalog: list[GameEntry], n: int, seed: int) -> list[GameEntry]:
    """n train games, as even as possible over the six types (30 -> 5 each), fixed seed."""
    train = [entry for entry in catalog if entry.split == "train"]
    rng = random.Random(seed)
    per_type = max(1, n // len(TASK_TYPES))
    picked: list[GameEntry] = []
    for task_type in TASK_TYPES:
        pool = [entry for entry in train if entry.task_type == task_type]
        picked.extend(rng.sample(pool, min(per_type, len(pool))))
    rest = [entry for entry in train if entry not in picked]
    while len(picked) < n and rest:
        picked.append(rest.pop(rng.randrange(len(rest))))
    return picked[:n]


def make_ctx(obs: Any, window: int = 8) -> Context:
    return Context(
        task=obs.task,
        task_type=obs.task_type,
        window=window,
        observation=obs.text,
        initial_observation=obs.text,
        game_id=obs.game_id,
    )


# ---------------------------------------------------------------------------- episodes
def run_episodes(
    policy: TransformersPolicy,
    games: list[GameEntry],
    *,
    batch: int,
    max_steps: int,
    jsonl: Path | None,
    seed: int,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Lock-step rollouts. One JSONL row per episode, written the moment it ends.

    If `deadline` (epoch seconds) is reached, in-flight episodes finish and no new
    ones are started, so a wall-clock stop still keeps the JSONL rows already written.
    """
    done_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    if jsonl is not None and jsonl.exists():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows.append(row)
                done_ids.add(row["game_id"])
    queue = [entry for entry in games if entry.game_id not in done_ids]
    envs = [AlfworldEnv() for _ in range(min(batch, max(1, len(queue))))]
    slots: list[dict[str, Any] | None] = [None] * len(envs)
    gen_tokens = 0
    gen_seconds = 0.0
    reset_peak()
    wall = time.perf_counter()
    episode_index = len(done_ids)

    def fill(slot: int) -> None:
        nonlocal episode_index
        if not queue or (deadline is not None and time.time() >= deadline):
            queue.clear()
            slots[slot] = None
            return
        entry = queue.pop(0)
        if batch == 1:
            policy.set_episode(seed + episode_index)
        episode_index += 1
        obs = envs[slot].reset(entry.game_id)
        slots[slot] = {
            "entry": entry,
            "ctx": make_ctx(obs),
            "steps": 0,
            "noops": 0,
            "parse_failures": 0,
            "piped": 0,
            "trace": [],
            "tokens_out": 0,
            "tokens_in": 0,
            "success": False,
            "start": time.perf_counter(),
        }

    if batch > 1:
        policy.set_episode(seed)
    for slot in range(len(envs)):
        fill(slot)
    while any(slot is not None for slot in slots):
        live = [i for i, slot in enumerate(slots) if slot is not None]
        ctxs = [slots[i]["ctx"] for i in live]  # type: ignore[index]
        before = policy.stats.generate_seconds
        results = policy.act_batch(ctxs, want_hidden=True)
        gen_seconds += policy.stats.generate_seconds - before
        flags = policy.last_parse_flags
        for k, i in enumerate(live):
            state = slots[i]
            assert state is not None
            result = results[k]
            stepped = envs[i].step(result.action)
            state["ctx"].append(result.action, stepped.observation)
            state["steps"] += 1
            state["noops"] += int(stepped.is_noop)
            state["parse_failures"] += int(not flags[k])
            state["piped"] += int(policy.last_piped_flags[k])
            state["trace"].append(
                {
                    "reply": policy.last_texts[k],
                    "action": result.action,
                    "observation": stepped.observation,
                    "noop": stepped.is_noop,
                }
            )
            state["tokens_out"] += result.tokens_out
            state["tokens_in"] += result.tokens_in
            gen_tokens += result.tokens_out
            if stepped.success:
                state["success"] = True
            if stepped.done or state["steps"] >= max_steps:
                entry = state["entry"]
                row = {
                    "game_id": entry.game_id,
                    "task_type": entry.task_type,
                    "success": state["success"],
                    "n_steps": state["steps"],
                    "noop_rate": state["noops"] / state["steps"],
                    "parse_failures": state["parse_failures"],
                    "piped_actions": state["piped"],
                    "tokens": state["tokens_out"],
                    "tokens_in": state["tokens_in"],
                    "seconds": time.perf_counter() - state["start"],
                    "batch": batch,
                    "model": policy.model_name,
                }
                rows.append(row)
                if jsonl is not None:
                    jsonl.parent.mkdir(parents=True, exist_ok=True)
                    with jsonl.open("a") as handle:
                        handle.write(json.dumps(row) + "\n")
                        handle.flush()
                    # Debug trace: model replies, actions, env feedback. No admissible list.
                    traces = jsonl.with_name(jsonl.stem + "_traces.jsonl")
                    with traces.open("a") as handle:
                        trace = {"game_id": entry.game_id, "task": state["ctx"].task}
                        trace["steps"] = state["trace"]
                        handle.write(json.dumps(trace) + "\n")
                print(
                    f"  ep {len(rows):3d} {entry.task_type:32s} success={row['success']} "
                    f"steps={row['n_steps']} noop={row['noop_rate']:.2f} "
                    f"parse_fail={row['parse_failures']} {row['seconds']:.1f}s",
                    flush=True,
                )
                fill(i)
    for env in envs:
        env.close()
    return {
        "rows": rows,
        "wall_seconds_this_session": time.perf_counter() - wall,
        "episodes_this_session": len(rows) - len(done_ids),
        "gen_tokens_this_session": gen_tokens,
        "gen_seconds_this_session": gen_seconds,
        "peak_gb_this_session": peak_gb(),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    total_steps = sum(row["n_steps"] for row in rows)
    by_type: dict[str, Any] = {}
    for task_type in TASK_TYPES:
        sub = [row for row in rows if row["task_type"] == task_type]
        by_type[task_type] = {
            "n": len(sub),
            "success": (sum(row["success"] for row in sub) / len(sub)) if sub else None,
        }
    seconds = [row["seconds"] for row in rows]
    return {
        "episodes": len(rows),
        "success_overall": sum(row["success"] for row in rows) / len(rows),
        "success_by_type": by_type,
        "noop_rate": sum(row["noop_rate"] * row["n_steps"] for row in rows) / total_steps,
        "parse_failure_rate": sum(row["parse_failures"] for row in rows) / total_steps,
        "piped_action_rate": sum(row.get("piped_actions", 0) for row in rows) / total_steps,
        "steps_total": total_steps,
        "mean_steps": total_steps / len(rows),
        "seconds_per_episode_mean": statistics.mean(seconds),
        "seconds_per_episode_median": statistics.median(seconds),
        "mean_prompt_tokens_per_episode": statistics.mean(row["tokens_in"] for row in rows),
        "mean_gen_tokens_per_episode": statistics.mean(row["tokens"] for row in rows),
        "types_at_or_above_5pct": [
            name for name, v in by_type.items() if v["success"] is not None and v["success"] >= 0.05
        ],
    }


# ---------------------------------------------------------------------------- stages
class Spike:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out: Path = args.out
        self.stages = Stages(self.out)
        cache = self.out / "catalog.json"
        if cache.exists():
            self.catalog = [GameEntry(**row) for row in json.loads(cache.read_text())]
        else:
            # Walking ~3.8k game files over Drive FUSE is slow, so do it once per Drive.
            self.catalog = build_catalog()
            write_json(cache, [entry.__dict__ for entry in self.catalog])
        self.games = pick_games(self.catalog, args.games, args.seed)
        write_json(
            self.out / "baseline_games.json",
            [{"game_id": g.game_id, "task_type": g.task_type} for g in self.games],
        )
        self._policy: TransformersPolicy | None = None
        self._policy_tag: str | None = None
        self.t0 = time.time()
        self.deadline = (self.t0 + args.max_wall) if args.max_wall is not None else None

    def past_wall(self) -> bool:
        return self.deadline is not None and time.time() >= self.deadline

    # model lifecycle -------------------------------------------------------------------
    def policy(self, tag: str) -> TransformersPolicy:
        if self._policy is not None and self._policy_tag == tag:
            return self._policy
        self.unload()
        model, tokenizer = load_model(
            MODELS[tag], quantize=not self.args.cpu, dtype=self.args.cpu_dtype
        )
        self._policy = TransformersPolicy(
            MODELS[tag],
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=self.args.max_new_tokens,
            temperature=0.7,
            scene_in_prompt=self.args.scene_in_prompt,
            seed=self.args.seed,
        )
        self._policy_tag = tag
        return self._policy

    def unload(self) -> None:
        self._policy = None
        self._policy_tag = None
        gc.collect()
        if cuda():
            _torch().cuda.empty_cache()

    # stages ----------------------------------------------------------------------------
    def stage_load(self, tag: str) -> dict[str, Any]:
        self.unload()
        reset_peak()
        start = time.perf_counter()
        policy = self.policy(tag)
        sync()
        seconds = time.perf_counter() - start
        config = policy.model.config
        return {
            "model": MODELS[tag],
            "num_hidden_layers": int(config.num_hidden_layers),
            "hidden_size": int(config.hidden_size),
            "layers_kept": policy.layers,
            "layers_rule": "int(f * num_hidden_layers) for f in (0.5, 0.65, 0.8, 0.9)",
            "feature_dim_pre": policy.feature_dim,
            "load_seconds": seconds,
            "peak_gb_after_load": peak_gb(),
            "quantized_nf4": not self.args.cpu,
            "device": str(next(policy.model.parameters()).device),
        }

    def _start_contexts(self, n: int) -> list[Context]:
        env = AlfworldEnv()
        ctxs = [make_ctx(env.reset(entry.game_id)) for entry in self.games[:n]]
        env.close()
        return ctxs

    def stage_capture(self, tag: str) -> dict[str, Any]:
        torch = _torch()
        policy = self.policy(tag)
        ctxs = self._start_contexts(self.args.capture_prompts)
        cosines: list[list[float]] = []
        fwd_tokens = 0
        fwd_seconds = 0.0
        for ctx in ctxs:
            prompt = policy.prompt_for(ctx)
            inputs, out = policy.generate([prompt], greedy=True, capture=True)
            gen_vec = [out.hidden_states[0][layer][0, -1, :].float() for layer in policy.layers]
            sync()
            start = time.perf_counter()
            with torch.no_grad():
                fwd = policy.model(**inputs, output_hidden_states=True)
            sync()
            fwd_seconds += time.perf_counter() - start
            fwd_tokens += int(inputs["input_ids"].shape[1])
            row = []
            for layer, vec in zip(policy.layers, gen_vec, strict=True):
                ref = fwd.hidden_states[layer][0, -1, :].float()
                row.append(float(torch.nn.functional.cosine_similarity(vec, ref, dim=0)))
            cosines.append(row)
        # Overhead: identical greedy act() with and without hidden capture, interleaved.
        with_cap: list[float] = []
        without: list[float] = []
        shape = None
        for repeat in range(self.args.overhead_repeats):
            for ctx in ctxs:
                for capture in (True, False) if repeat % 2 == 0 else (False, True):
                    policy.set_episode(0)
                    sync()
                    start = time.perf_counter()
                    result = policy.act_batch([ctx], want_hidden=capture, greedy=True)[0]
                    sync()
                    elapsed = time.perf_counter() - start
                    if capture:
                        with_cap.append(elapsed)
                        shape = None if result.hidden is None else list(result.hidden.shape)
                    else:
                        without.append(elapsed)
        post = policy.last_post
        flat = [c for row in cosines for c in row]
        overhead = (sum(with_cap) - sum(without)) / sum(without) * 100.0
        return {
            "layers": policy.layers,
            "pre_feature_shape": shape,
            "post_feature_shape": None if post is None else list(post.shape),
            "cosine_min": min(flat),
            "cosine_mean": statistics.mean(flat),
            "cosine_per_prompt_layer": cosines,
            "capture_overhead_pct": overhead,
            "overhead_budget_pct": 5.0,
            "within_budget": overhead < 5.0,
            "seconds_with_capture": sum(with_cap),
            "seconds_without_capture": sum(without),
            "forward_tokens_per_second": fwd_tokens / fwd_seconds if fwd_seconds else None,
            "note": "saved features are taken from generate(), not from the second forward",
        }

    def stage_parse(self, tag: str) -> dict[str, Any]:
        policy = self.policy(tag)
        ctxs = self._start_contexts(len(self.games))
        failures = 0
        piped = 0
        samples = []
        for start in range(0, len(ctxs), 8):
            chunk = ctxs[start : start + 8]
            results = policy.act_batch(chunk, want_hidden=False, greedy=True)
            failures += sum(not ok for ok in policy.last_parse_flags)
            piped += sum(policy.last_piped_flags)
            for result, text in zip(results, policy.last_texts, strict=True):
                if len(samples) < 6:
                    samples.append({"action": result.action, "text": text})
        return {
            "greedy_first_step_prompts": len(ctxs),
            "greedy_parse_failures": failures,
            "greedy_parse_failure_rate": failures / len(ctxs),
            "greedy_piped_actions": piped,
            "examples": samples,
        }

    def stage_baseline(self, tag: str) -> dict[str, Any]:
        policy = self.policy(tag)
        jsonl = self.out / "baseline" / f"{tag}.jsonl"
        run = run_episodes(
            policy,
            self.games,
            batch=1,
            max_steps=self.args.max_steps,
            jsonl=jsonl,
            seed=self.args.seed,
            deadline=self.deadline,
        )
        summary = summarize(run["rows"])
        tps = (
            run["gen_tokens_this_session"] / run["gen_seconds_this_session"]
            if run["gen_seconds_this_session"]
            else None
        )
        spe = summary.get("seconds_per_episode_mean")
        return {
            "model": MODELS[tag],
            "summary": summary,
            "tokens_per_second_generate": tps,
            "peak_gb": run["peak_gb_this_session"],
            "seconds_per_episode": spe,
            "episodes_per_hour": (3600.0 / spe) if spe else None,
            "max_steps": self.args.max_steps,
            "batch": 1,
            "jsonl": str(jsonl),
            "scene_in_prompt": self.args.scene_in_prompt,
            "stopped_early": len(run["rows"]) < len(self.games),
            "note": "tokens/s is generated tokens over time inside generate() this session",
        }

    def stage_batch(self, tag: str) -> dict[str, Any]:
        torch = _torch()
        policy = self.policy(tag)
        games = self.games[: self.args.batch_games]
        results: dict[str, Any] = {}
        for batch in self.args.batch_sizes:
            gc.collect()
            if cuda():
                torch.cuda.empty_cache()
            try:
                run = run_episodes(
                    policy,
                    games,
                    batch=batch,
                    max_steps=self.args.max_steps,
                    jsonl=None,
                    seed=self.args.seed,
                    deadline=self.deadline,
                )
                wall = run["wall_seconds_this_session"]
                summary = summarize(run["rows"])
                results[str(batch)] = {
                    "ok": True,
                    "episodes": len(run["rows"]),
                    "wall_seconds": wall,
                    "episodes_per_hour": len(run["rows"]) / wall * 3600.0,
                    "peak_gb": run["peak_gb_this_session"],
                    "success_overall": summary["success_overall"],
                    "mean_steps": summary["mean_steps"],
                }
            except torch.cuda.OutOfMemoryError as exc:
                results[str(batch)] = {"ok": False, "oom": True, "error": str(exc)[:300]}
            print(f"  batch {batch}: {results[str(batch)]}", flush=True)
        fits = [int(b) for b, r in results.items() if r.get("ok")]
        return {
            "model": MODELS[tag],
            "games": len(games),
            "max_steps": self.args.max_steps,
            "by_batch": results,
            "largest_batch_that_fits": max(fits) if fits else None,
        }

    def stage_qlora(self, tag: str) -> dict[str, Any]:
        self.unload()
        import bitsandbytes as bnb
        import peft
        import torch

        model, tokenizer = load_model(MODELS[tag], quantize=True)
        model.config.use_cache = False
        model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lora = peft.LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = peft.get_peft_model(model, lora)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = bnb.optim.PagedAdamW8bit(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4
        )
        scaler = torch.amp.GradScaler("cuda")
        gen = torch.Generator().manual_seed(self.args.seed)
        vocab = int(model.config.vocab_size)
        seq = self.args.seq_len
        data = torch.randint(
            0, min(vocab, len(tokenizer)), (self.args.qlora_examples, seq), generator=gen
        )
        model.train()
        reset_peak()
        step_times: list[float] = []
        losses: list[float] = []
        for epoch in range(self.args.qlora_epochs):
            for index in range(self.args.qlora_examples):
                ids = data[index : index + 1].to(model.device)
                sync()
                start = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=ids, labels=ids)
                scaler.scale(out.loss).backward()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                sync()
                step_times.append(time.perf_counter() - start)
                losses.append(float(out.loss.detach()))
                if index % 25 == 0:
                    print(
                        f"  epoch {epoch} step {index} loss {losses[-1]:.3f} "
                        f"{step_times[-1]:.2f}s peak {peak_gb():.2f}GB",
                        flush=True,
                    )
        peak = peak_gb()
        total_gb = float(torch.cuda.get_device_properties(0).total_memory) / GB
        adapter_dir = self.out / "adapter_qlora_smoke"
        model.save_pretrained(str(adapter_dir))
        model.eval()
        probe = data[0:1, :64].to(model.device)
        with torch.no_grad():
            logits = model(input_ids=probe).logits[0, -8:].float().cpu().numpy()
        np.save(self.out / "qlora_ref_logits.npy", logits)
        np.save(self.out / "qlora_probe_ids.npy", probe.cpu().numpy())
        warm = step_times[3:] if len(step_times) > 6 else step_times
        sec_step = statistics.median(warm)
        night = {
            str(n): {
                "examples": n,
                "epochs": 2,
                "steps": n * 2,
                "seconds": n * 2 * sec_step,
                "hours": n * 2 * sec_step / 3600,
            }
            for n in (800, 1500)
        }
        del model, optimizer
        self.unload()
        return {
            "model": MODELS[tag],
            "seq_len": seq,
            "examples": self.args.qlora_examples,
            "epochs": self.args.qlora_epochs,
            "micro_batch": 1,
            "trainable_params": trainable,
            "peak_gb": peak,
            "gpu_total_gb": total_gb,
            "headroom_gb": total_gb - peak if peak is not None else None,
            "seconds_per_step_median": sec_step,
            "seconds_per_step_mean": statistics.mean(warm),
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "all_losses_finite": all(math.isfinite(x) for x in losses),
            "adapter_dir": str(adapter_dir),
            "night_extrapolation": night,
            "note": "one optimizer step = one 1536-token sequence; real examples are shorter",
        }

    def stage_reload(self, tag: str) -> dict[str, Any]:
        self.unload()
        code = (
            "import sys, json, numpy as np, torch, peft\n"
            "from hunch.agent.heuristic import load_model\n"
            "out = sys.argv[1]; name = sys.argv[2]\n"
            "model, tok = load_model(name, quantize=True)\n"
            "model = peft.PeftModel.from_pretrained(model, out + '/adapter_qlora_smoke')\n"
            "model.eval()\n"
            "ids = torch.tensor(np.load(out + '/qlora_probe_ids.npy')).to(model.device)\n"
            "with torch.no_grad():\n"
            "    got = model(input_ids=ids).logits[0, -8:].float().cpu().numpy()\n"
            "ref = np.load(out + '/qlora_ref_logits.npy')\n"
            "print(json.dumps({'max_abs_diff': float(np.abs(got - ref).max()),\n"
            "  'argmax_match': bool((got.argmax(-1) == ref.argmax(-1)).all())}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code, str(self.out), MODELS[tag]],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return {"reload_ok": False, "stderr": proc.stderr[-2000:]}
        last = [line for line in proc.stdout.splitlines() if line.startswith("{")][-1]
        compare = json.loads(last)
        return {"reload_ok": True, "fresh_process": True, **compare}

    def stage_project(self) -> dict[str, Any]:
        get = self.stages.result
        qlora = get("qlora_1.5b") or {}
        batch = get("batch_1.5b") or {}
        out: dict[str, Any] = {}
        for tag in ("0.5b", "1.5b"):
            base = get(f"baseline_{tag}")
            cap = get(f"capture_{tag}")
            if not base:
                continue
            spe_batch1 = base["seconds_per_episode"]
            kept = 1
            spe = spe_batch1
            if tag == "1.5b" and batch.get("largest_batch_that_fits"):
                kept = int(batch["largest_batch_that_fits"])
                spe = 3600.0 / batch["by_batch"][str(kept)]["episodes_per_hour"]
            prompt_tokens = base["summary"]["mean_prompt_tokens_per_episode"] * 150
            fwd_tps = (cap or {}).get("forward_tokens_per_second")
            probe = prompt_tokens / fwd_tps if fwd_tps else None
            night = (qlora.get("night_extrapolation") or {}) if tag == "1.5b" else {}
            q_hi = night.get("1500", {}).get("seconds")
            q_lo = night.get("800", {}).get("seconds")
            rows = {
                "day_150_episodes": 150 * spe,
                "dreams_150_continuations": 150 * spe,
                "skill_ab_16_episodes": 16 * spe,
                "qlora_night_1500": q_hi,
                "qlora_night_800": q_lo,
                "probe_refresh": probe,
                "canary_100_games": 100 * spe,
            }
            fixed = sum(v for k, v in rows.items() if v is not None and not k.startswith("qlora"))
            total_hi = fixed + (q_hi or 0.0)
            total_lo = fixed + (q_lo or 0.0)
            out[tag] = {
                "batch_kept": kept,
                "seconds_per_episode_effective": spe,
                "rows_seconds": rows,
                "total_hours_with_qlora_1500": total_hi / 3600,
                "total_hours_with_qlora_800": total_lo / 3600,
                "qlora_measured_for_this_model": bool(q_hi),
                "fits_3h_worst_case": total_hi / 3600 <= 3.0 if q_hi else None,
                "notes": "skill A/B = 2 arms x ab_games 8; probe refresh = 150 x mean prompt "
                "tokens per episode / measured forward tokens/s",
            }
        return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["0.5b", "1.5b"])
    parser.add_argument("--stages", nargs="+", default=None, help="subset of stage names")
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--capture-prompts", type=int, default=6)
    parser.add_argument("--overhead-repeats", type=int, default=2)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--batch-games", type=int, default=8)
    parser.add_argument("--qlora-examples", type=int, default=200)
    parser.add_argument("--qlora-epochs", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=1536)
    parser.add_argument(
        "--scene-in-prompt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append the current scene after the hashed template. On by default.",
    )
    parser.add_argument(
        "--max-wall",
        type=float,
        default=None,
        help="Stop starting new stages and new baseline episodes after this many seconds.",
    )
    parser.add_argument("--cpu", action="store_true", help="dry run: no bnb, no QLoRA")
    parser.add_argument("--cpu-dtype", default="float32")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    spike = Spike(args)
    wanted = set(args.stages) if args.stages else None
    skipped_for_wall: list[str] = []

    def want(name: str) -> bool:
        return wanted is None or name in wanted or name.split("_")[0] in wanted

    def run_named(name: str, fn: Callable[[], dict[str, Any]]) -> None:
        if not want(name):
            return
        if spike.past_wall():
            print(f"[skip] {name} max-wall reached", flush=True)
            skipped_for_wall.append(name)
            return
        spike.stages.run(name, fn)

    for tag in args.models:
        for kind, fn in (
            ("load", spike.stage_load),
            ("capture", spike.stage_capture),
            ("parse", spike.stage_parse),
            ("baseline", spike.stage_baseline),
        ):
            run_named(f"{kind}_{tag}", lambda fn=fn, tag=tag: fn(tag))
        if tag == "1.5b":
            run_named("batch_1.5b", lambda: spike.stage_batch("1.5b"))
        spike.unload()
    if "1.5b" in args.models and not args.cpu:
        run_named("qlora_1.5b", lambda: spike.stage_qlora("1.5b"))
        run_named("reload_1.5b", lambda: spike.stage_reload("1.5b"))
    if skipped_for_wall:
        write_json(
            args.out / "stages" / "wall" / "result.json",
            {
                "stopped_early": True,
                "skipped_stages": skipped_for_wall,
                "max_wall_seconds": args.max_wall,
                "elapsed_seconds": time.time() - spike.t0,
            },
        )
        print(f"[wall] skipped {skipped_for_wall}", flush=True)
    if want("project"):
        # Projection always recomputes from whatever stages exist, even after a wall stop.
        result = spike.stage_project()
        write_json(args.out / "stages" / "project" / "result.json", result)
        print(json.dumps(result, indent=2))
    merged = {
        path.parent.name: json.loads(path.read_text())
        for path in sorted((args.out / "stages").glob("*/result.json"))
    }
    merged["layers_rule_check"] = {"28": gut_layers(28), "24": gut_layers(24)}
    if skipped_for_wall:
        merged["stopped_early"] = True
        merged["skipped_stages"] = skipped_for_wall
    write_json(args.out / "results.json", merged)
    print(f"wrote {args.out / 'results.json'}")


if __name__ == "__main__":
    main()
