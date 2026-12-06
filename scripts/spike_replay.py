"""Phase 0 replay proof and env timings. Needs alfworld and ALFWORLD_DATA.

Live pass: for N training games, step a mix of admissible commands and garbage strings,
recording every StepResult. Replay pass (in a fresh Python process): for every prefix,
`AlfworldEnv().replay(game_id, prefix)` must return the same scene and state_id, and a
full re-step must reproduce every observation, noop flag, success flag, and state_id.

The admissible list is read here only by the test harness to pick valid actions. The
agent never sees it.

    python scripts/spike_replay.py --out /path/replay.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from hunch.envs.alfworld_env import AlfworldEnv, build_catalog, catalog_counts
from hunch.types import NOOP_OBSERVATION

GARBAGE = [
    "dance",
    "fly to the moon",
    "take unicorn 1 from countertop 1",
    "go to fridge 99",
    "asdf qwerty",
    "open the pod bay doors",
    "",
    "put nothing in/on nowhere",
]


def _record(step: Any) -> dict[str, Any]:
    return {
        "observation": step.observation,
        "is_noop": step.is_noop,
        "success": step.success,
        "done": step.done,
        "state_id": step.state_id,
    }


def live_pass(n_games: int, n_actions: int, seed: int, garbage_frac: float) -> dict[str, Any]:
    catalog = build_catalog()
    train = [entry for entry in catalog if entry.split == "train"]
    rng = random.Random(seed)
    games = rng.sample(train, n_games)
    env = AlfworldEnv()
    reset_times: list[float] = []
    step_times: list[float] = []
    valid_step_times: list[float] = []
    episodes: list[dict[str, Any]] = []
    for entry in games:
        start = time.perf_counter()
        obs = env.reset(entry.game_id)
        reset_times.append(time.perf_counter() - start)
        actions: list[str] = []
        steps: list[dict[str, Any]] = []
        scenes = [obs.text]
        state_ids = [obs.state_id]
        for _ in range(n_actions):
            admissible = sorted(env._admissible)  # harness only, never shown to the agent
            if rng.random() < garbage_frac or not admissible:
                action = rng.choice(GARBAGE)
            else:
                action = rng.choice(admissible)
            start = time.perf_counter()
            step = env.step(action)
            elapsed = time.perf_counter() - start
            step_times.append(elapsed)
            if not step.is_noop:
                valid_step_times.append(elapsed)
            actions.append(action)
            steps.append(_record(step))
            if step.observation != NOOP_OBSERVATION:
                scenes.append(step.observation)
            else:
                scenes.append(scenes[-1])
            state_ids.append(step.state_id)
            if step.done:
                break
        episodes.append(
            {
                "game_id": entry.game_id,
                "task_type": entry.task_type,
                "task": obs.task,
                "initial": obs.text,
                "actions": actions,
                "steps": steps,
                "scenes": scenes,
                "state_ids": state_ids,
            }
        )
    env.close()
    return {
        "catalog": catalog_counts(catalog),
        "seed": seed,
        "n_games": n_games,
        "n_actions": n_actions,
        "garbage_frac": garbage_frac,
        "episodes": episodes,
        "timing": {
            "n_resets": len(reset_times),
            "median_reset_s": statistics.median(reset_times),
            "n_steps": len(step_times),
            "median_step_s": statistics.median(step_times),
            "median_step_first100_s": statistics.median(step_times[:100]),
            "n_valid_steps": len(valid_step_times),
            "median_valid_step_s": statistics.median(valid_step_times)
            if valid_step_times
            else None,
        },
    }


def replay_pass(live: dict[str, Any]) -> dict[str, Any]:
    env = AlfworldEnv()
    mismatches: list[dict[str, Any]] = []
    games_ok = 0
    prefixes_checked = 0
    steps_checked = 0
    for episode in live["episodes"]:
        ok = True
        game_id = episode["game_id"]
        actions = episode["actions"]
        for length in range(len(actions) + 1):
            obs = env.replay(game_id, actions[:length])
            prefixes_checked += 1
            want_scene = episode["scenes"][length]
            want_state = episode["state_ids"][length]
            if obs.text != want_scene or obs.state_id != want_state:
                ok = False
                mismatches.append(
                    {
                        "game_id": game_id,
                        "prefix": length,
                        "kind": "replay",
                        "got": [obs.text, obs.state_id],
                        "want": [want_scene, want_state],
                    }
                )
            if length == 0 and (obs.task != episode["task"] or obs.text != episode["initial"]):
                ok = False
                mismatches.append({"game_id": game_id, "prefix": 0, "kind": "reset"})
        env.reset(game_id)
        for index, action in enumerate(actions):
            got = _record(env.step(action))
            steps_checked += 1
            if got != episode["steps"][index]:
                ok = False
                mismatches.append(
                    {
                        "game_id": game_id,
                        "step": index,
                        "kind": "restep",
                        "got": got,
                        "want": episode["steps"][index],
                    }
                )
        games_ok += int(ok)
    env.close()
    return {
        "games": len(live["episodes"]),
        "games_matching": games_ok,
        "prefixes_checked": prefixes_checked,
        "steps_checked": steps_checked,
        "mismatches": mismatches[:50],
        "n_mismatches": len(mismatches),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--actions", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--garbage-frac", type=float, default=0.35)
    parser.add_argument("--replay-from", type=Path, default=None)
    args = parser.parse_args()
    if args.replay_from is not None:
        live = json.loads(args.replay_from.read_text())
        result = replay_pass(live)
        args.out.write_text(json.dumps(result, indent=2))
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    live_path = args.out.with_name(args.out.stem + "_live.json")
    replay_path = args.out.with_name(args.out.stem + "_replay.json")
    started = time.time()
    live = live_pass(args.games, args.actions, args.seed, args.garbage_frac)
    live_path.write_text(json.dumps(live, indent=2))
    # Fresh process: nothing cached in memory can make the replay look better than it is.
    subprocess.run(
        [sys.executable, __file__, "--out", str(replay_path), "--replay-from", str(live_path)],
        check=True,
    )
    replay = json.loads(replay_path.read_text())
    n_steps = sum(len(ep["actions"]) for ep in live["episodes"])
    n_noop = sum(step["is_noop"] for ep in live["episodes"] for step in ep["steps"])
    summary = {
        "catalog": live["catalog"],
        "timing": live["timing"],
        "replay": {k: v for k, v in replay.items() if k != "mismatches"},
        "first_mismatches": replay["mismatches"][:5],
        "actions_total": n_steps,
        "actions_noop": n_noop,
        "wall_seconds": time.time() - started,
        "passed": replay["games_matching"] == replay["games"] and replay["n_mismatches"] == 0,
    }
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
