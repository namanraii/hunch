"""One command runs the night. A finished phase is skipped on the next launch."""

from __future__ import annotations

import random
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from hunch.agent.heuristic import HeuristicPolicy, TransformersPolicy
from hunch.agent.prompts import TEMPLATE_HASH
from hunch.config import HunchConfig
from hunch.envs.alfworld_env import AlfworldEnv
from hunch.envs.household import make_spec, split_game_ids, take_games
from hunch.envs.mock_env import MockEnv
from hunch.eval.metrics import noop_rate, success_rate, summarize
from hunch.eval.stats import bootstrap_mean_ci
from hunch.gut.serve import ColdGut, load_gut
from hunch.memory.skill_store import SkillStore
from hunch.orchestrator.c0 import C0Engine, Mirror
from hunch.orchestrator.registry import Registry
from hunch.orchestrator.state import RunState, load_state, save_state
from hunch.records import EpisodeLog, episode_record, step_record
from hunch.sleep.dataset import build_dataset
from hunch.sleep.distill import distill_skills
from hunch.sleep.dream import Dream, dream_replays, triage_view
from hunch.sleep.gate import judge
from hunch.sleep.refresh import refit_probes
from hunch.sleep.report import write_report
from hunch.sleep.train import train_adapter
from hunch.sleep.triage import select_replay
from hunch.storage import load_wake, read_json, read_jsonl, write_features, write_json, write_jsonl
from hunch.textutil import file_sha256
from hunch.ui.dashboard import write_dashboard
from hunch.wake.runner import RolloutConfig, run_batch

PHASES_SLEEP = ["wake", "eval", "triage", "dream", "distill", "train", "refresh", "gate"]


def run_cycles(
    config: HunchConfig,
    run_dir: Path,
    seed: int,
    cycles: int | None = None,
    mirror: Path | None = None,
) -> RunState:
    """Run until `cycles` nights exist. Re-invoking the same directory resumes.

    `mirror` (alfworld runs) is a second copy of the run directory, for example on a mounted
    Google Drive: an empty run directory is restored from it, and it is refreshed every
    `env.mirror_every_min` minutes and after every phase.
    """
    target = config.cycles if cycles is None else cycles
    run_dir.mkdir(parents=True, exist_ok=True)
    copy = Mirror(run_dir, mirror, config.env.mirror_every_min)
    restored = copy.restore()
    if restored:
        print(f"restored {restored} files from {mirror}", flush=True)
    state = load_state(
        run_dir / "state.json",
        condition=config.condition,
        seed=seed,
        failure_prob=config.model.initial_failure_prob,
        template_hash=TEMPLATE_HASH,
    )
    skills = SkillStore(run_dir / "skills.sqlite")
    registry = Registry(run_dir / "registry.sqlite")
    save_state(run_dir / "state.json", state)
    try:
        while state.next_cycle < target:
            if config.env.kind == "alfworld":
                _run_c0_cycle(config, run_dir, state, registry, state.next_cycle, copy)
            else:
                skills = _run_cycle(config, run_dir, state, skills, registry, state.next_cycle)
            state.next_cycle += 1
            save_state(run_dir / "state.json", state)
            copy.sync()
        if config.env.kind != "alfworld":
            write_dashboard(run_dir)
    finally:
        skills.close()
        registry.close()
        copy.sync()  # after the stores are closed, so the mirror has their final bytes
    return state


def _run_c0_cycle(
    config: HunchConfig,
    run_dir: Path,
    state: RunState,
    registry: Registry,
    cycle: int,
    mirror: Mirror,
) -> None:
    """C0 on ALFWorld: wake (the training draw) then eval (dev / valid_seen / valid_unseen).

    Gut off, sleep off, frozen adapter v0. A phase directory is never wiped: committed
    episodes inside it survive a kill and the rerun continues from the next game.
    """
    if state.probe_dir is not None:
        raise RuntimeError("C0 loads no probe, but this run state points at one")
    engine = C0Engine(config, run_dir, state.seed, mirror)
    for phase in ("wake", "eval"):
        phase_dir = run_dir / f"cycle_{cycle:03d}" / phase
        if (phase_dir / "DONE").exists():
            registry.mark_phase(cycle, phase, "done")
            continue
        phase_dir.mkdir(parents=True, exist_ok=True)
        (phase_dir / "PARTIAL").write_text("partial\n")
        payload: dict[str, Any] = {"phase": phase, "template_hash": state.template_hash}
        if phase == "wake":
            games = engine.train_games()
            metrics = engine.run_split(
                phase_dir, games, _rollout(config, state, cycle, "train"), state.seed
            )
            payload.update(pool_cursor=0, episodes=len(games), metrics=metrics["overall"])
        else:
            for split in config.env.eval_splits:
                games = engine.splits[split]
                metrics = engine.run_split(
                    phase_dir / split, games, _rollout(config, state, cycle, split), state.seed + 1
                )
                payload[split] = metrics["overall"]
        payload["adapter_id"] = engine.adapter_id
        _finish(phase_dir, payload)
        registry.mark_phase(cycle, phase, "done")
        mirror.sync()


def _phases(config: HunchConfig) -> list[str]:
    if not config.sleep.enabled:
        return ["wake", "eval"]
    phases = ["wake", "eval", "triage"]
    if config.sleep.dream.enabled:
        phases.append("dream")
    phases.extend(["distill", "train", "refresh", "gate"])
    return phases


def _run_cycle(
    config: HunchConfig,
    run_dir: Path,
    state: RunState,
    skills: SkillStore,
    registry: Registry,
    cycle: int,
) -> SkillStore:
    phases = _phases(config)
    for phase in phases:
        phase_dir = run_dir / f"cycle_{cycle:03d}" / phase
        if not _begin(phase_dir):
            registry.mark_phase(cycle, phase, "done")
            continue
        if phase == "wake":
            payload = _wake(config, run_dir, state, skills, cycle, phase_dir)
        elif phase == "eval":
            payload = _eval_dev(config, run_dir, state, skills, cycle, phase_dir)
        elif phase == "triage":
            payload = _triage(config, run_dir, state, cycle, phase_dir)
        elif phase == "dream":
            payload = _dream(config, run_dir, state, skills, cycle, phase_dir)
        elif phase == "distill":
            skills, payload = _distill(config, run_dir, state, skills, cycle, phase_dir)
        elif phase == "train":
            payload = _train(config, run_dir, state, cycle, phase_dir, half_lr=False)
        elif phase == "refresh":
            payload = _refresh(config, run_dir, state, cycle, phase_dir, attempt="probes")
        elif phase == "gate":
            skills, payload = _gate(config, run_dir, state, skills, registry, cycle, phase_dir)
        else:
            raise ValueError(phase)
        _finish(phase_dir, payload)
        registry.mark_phase(cycle, phase, "done")
    if config.sleep.enabled:
        write_report(run_dir / f"cycle_{cycle:03d}")
    return skills


def _begin(phase_dir: Path) -> bool:
    if (phase_dir / "DONE").exists():
        return False
    if phase_dir.exists():
        shutil.rmtree(phase_dir)
    phase_dir.mkdir(parents=True)
    (phase_dir / "PARTIAL").write_text("partial\n")
    return True


def _finish(phase_dir: Path, payload: dict[str, Any]) -> None:
    files: dict[str, str] = {}
    for path in sorted(phase_dir.rglob("*")):
        if path.is_file() and path.name not in {"PARTIAL", "DONE"}:
            files[str(path.relative_to(phase_dir))] = file_sha256(str(path))
    payload = {**payload, "files": files}
    write_json(phase_dir / "DONE", payload)
    partial = phase_dir / "PARTIAL"
    if partial.exists():
        partial.unlink()


def _policy(config: HunchConfig, failure_prob: float, seed: int) -> HeuristicPolicy:
    if config.model.backend == "transformers":
        # The Qwen policy is built by hunch.orchestrator.c0 (load_adapter_model on the frozen
        # adapter) for env.kind=alfworld. The mock household has no Qwen path.
        raise RuntimeError(
            f"{TransformersPolicy.__name__} for {config.model.name} runs with env.kind=alfworld "
            "through python -m hunch run (the C0 engine), not on the mock household."
        )
    if config.model.backend != "mock":
        raise ValueError(f"unknown backend {config.model.backend}")
    if config.env.kind == "alfworld":
        # ALFWorld runs go through the C0 engine (run_cycles), never through MockEnv here.
        raise RuntimeError(
            f"{AlfworldEnv.__name__} runs through hunch.orchestrator.c0 (python -m hunch run); "
            "this mock path would build the mock household."
        )
    return HeuristicPolicy(failure_prob, seed, config.gut.feature_dim)


def _rollout(config: HunchConfig, state: RunState, cycle: int, split: str) -> RolloutConfig:
    return RolloutConfig(
        max_steps=config.env.max_steps,
        loop_window=config.env.loop_window,
        wake=config.wake,
        feature_dim=config.gut.feature_dim,
        condition=config.condition,
        cycle=cycle,
        adapter_id=state.adapter_id,
        probe_id=state.probe_dir,
        skill_version=state.skill_version,
        token_cap=config.sleep.distill.token_cap,
        split=split,
        online_episodes=config.gut.online_episodes,
    )


def _gut(run_dir: Path, state: RunState) -> object:
    if state.probe_dir is None or state.adapter_id is None:
        return ColdGut()
    return load_gut(run_dir / state.probe_dir, state.adapter_id, state.template_hash)


def _splits(config: HunchConfig) -> dict[str, list[str]]:
    return split_game_ids(config.env.pool_size, config.env.canary_games, config.env.dev_games)


def _cursor(run_dir: Path, cycle: int) -> int:
    if cycle == 0:
        return 0
    done = run_dir / f"cycle_{cycle - 1:03d}" / "wake" / "DONE"
    if not done.exists():
        return 0
    return int(read_json(done)["pool_cursor"])


def _wake(
    config: HunchConfig,
    run_dir: Path,
    state: RunState,
    skills: SkillStore,
    cycle: int,
    phase_dir: Path,
) -> dict[str, Any]:
    splits = _splits(config)
    games, cursor = take_games(
        splits["train"], config.env.day_episodes, state.seed, _cursor(run_dir, cycle)
    )
    write_json(phase_dir / "games.json", {"games": games, "pool_cursor": cursor})
    logs = run_batch(
        games,
        policy=_policy(config, state.failure_prob, state.seed),
        gut=_gut(run_dir, state),
        skills=skills,
        rollout=_rollout(config, state, cycle, "train"),
        base_seed=state.seed,
        parallel=config.env.parallel,
    )
    _dump_logs(phase_dir, logs)
    for episode in logs:
        for skill_id in {sid for step in episode.steps for sid in step.skill_ids}:
            skills.record_use(skill_id, episode.success, cycle)
    point, low, high = bootstrap_mean_ci(
        [1.0 if episode.success else 0.0 for episode in logs], state.seed
    )
    return {"phase": "wake", "pool_cursor": cursor, "success": point, "ci": [low, high]}


def _eval_dev(
    config: HunchConfig,
    run_dir: Path,
    state: RunState,
    skills: SkillStore,
    cycle: int,
    phase_dir: Path,
) -> dict[str, Any]:
    games = _splits(config)["dev"]
    logs = run_batch(
        games,
        policy=_policy(config, state.failure_prob, state.seed),
        gut=_gut(run_dir, state),
        skills=skills,
        rollout=_rollout(config, state, cycle, "dev"),
        base_seed=state.seed + 1,
        parallel=config.env.parallel,
    )
    summary = summarize(logs)
    point, low, high = bootstrap_mean_ci(
        [1.0 if episode.success else 0.0 for episode in logs], state.seed + 1
    )
    payload = {**summary, "success_ci": [low, high], "success_mean": point}
    write_json(phase_dir / "metrics.json", payload)
    return {"phase": "eval", "success": point}


def _triage(
    config: HunchConfig, run_dir: Path, state: RunState, cycle: int, phase_dir: Path
) -> dict[str, Any]:
    episodes = load_wake(run_dir / f"cycle_{cycle:03d}" / "wake")
    selection = select_replay(
        [triage_view(episode) for episode in episodes],
        replay_frac=config.sleep.replay_frac,
        quotas=config.sleep.quotas,
        task_cap=config.sleep.task_cap,
        false_alarm_tau=config.sleep.false_alarm_threshold,
        seed=state.seed,
    )
    payload = {
        "ordered_ids": selection.ordered_ids,
        "by_category": selection.by_category,
        "false_alarm_ids": selection.false_alarm_ids,
    }
    write_json(phase_dir / "selection.json", payload)
    return {"phase": "triage", "n": len(selection.ordered_ids)}


def _dream(
    config: HunchConfig,
    run_dir: Path,
    state: RunState,
    skills: SkillStore,
    cycle: int,
    phase_dir: Path,
) -> dict[str, Any]:
    episodes = load_wake(run_dir / f"cycle_{cycle:03d}" / "wake")
    selection = read_json(run_dir / f"cycle_{cycle:03d}" / "triage" / "selection.json")
    selected = set(selection["ordered_ids"])
    failed = [
        episode for episode in episodes if episode.episode_id in selected and not episode.success
    ]
    dreams = dream_replays(
        failed,
        env=MockEnv(),
        policy=_policy(config, state.failure_prob, state.seed),
        skills=skills,
        modes=config.sleep.dream.modes,
        per_pivot=config.sleep.dream.per_pivot,
        max_pivots=config.sleep.dream.max_pivots,
        max_continuations=config.sleep.dream.max_continuations,
        max_verified=config.sleep.dream.max_verified,
        max_steps=config.sleep.dream.max_steps,
        tau=config.sleep.false_alarm_threshold,
        token_cap=config.sleep.distill.token_cap,
        seed=state.seed,
    )
    write_jsonl(phase_dir / "dreams.jsonl", [asdict(dream) for dream in dreams])
    verified = sum(1 for dream in dreams if dream.verified)
    return {"phase": "dream", "continuations": len(dreams), "verified": verified}


def _distill(
    config: HunchConfig,
    run_dir: Path,
    state: RunState,
    skills: SkillStore,
    cycle: int,
    phase_dir: Path,
) -> tuple[SkillStore, dict[str, Any]]:
    _restore_or_snapshot(run_dir, skills, cycle)
    skills = SkillStore(run_dir / "skills.sqlite")
    episodes = load_wake(run_dir / f"cycle_{cycle:03d}" / "wake")
    dreams = _load_dreams(run_dir, cycle)
    day_ids = {episode.game_id for episode in episodes}
    train_ids = [game_id for game_id in _splits(config)["train"] if game_id not in day_ids]

    def games_for(task_type: str) -> list[str]:
        matched = [game_id for game_id in train_ids if make_spec(game_id).task_type == task_type]
        rng = random.Random(state.seed + cycle)
        rng.shuffle(matched)
        return matched[: config.sleep.distill.ab_games]

    def eval_rates(game_ids: list[str], skill_text: str | None) -> tuple[float, float]:
        if not game_ids:
            return 0.0, 0.0
        quiet = config.wake.model_copy(update={"levels": [], "k_start": 0})
        rollout = _rollout(config, state, cycle, "train")
        rollout.wake = quiet
        logs = run_batch(
            game_ids,
            policy=_policy(config, state.failure_prob, state.seed),
            gut=ColdGut(),
            skills=None,
            rollout=rollout,
            base_seed=state.seed + 3,
            parallel=1,
            skill_override=None if skill_text is None else [skill_text],
        )
        return success_rate(logs), noop_rate(logs)

    reports = distill_skills(
        episodes,
        dreams,
        skills,
        eval_rates=eval_rates,
        games_for=games_for,
        cycle=cycle,
        merge_cosine=config.sleep.distill.merge_cosine,
        decay=config.sleep.distill.decay,
        min_uses=config.sleep.distill.min_uses,
        cap=config.sleep.distill.max_skills,
    )
    write_json(phase_dir / "skills.json", reports)
    return skills, {"phase": "distill", "candidates": len(reports)}


def _train(
    config: HunchConfig,
    run_dir: Path,
    state: RunState,
    cycle: int,
    phase_dir: Path,
    half_lr: bool,
) -> dict[str, Any]:
    episodes = load_wake(run_dir / f"cycle_{cycle:03d}" / "wake")
    selection = read_json(run_dir / f"cycle_{cycle:03d}" / "triage" / "selection.json")
    chosen = set(selection["ordered_ids"])
    selected_episodes = [episode for episode in episodes if episode.episode_id in chosen]
    dreams = [dream for dream in _load_dreams(run_dir, cycle) if dream.verified]
    rows = build_dataset(
        selected_episodes,
        dreams,
        _accepted_rehearsal(run_dir),
        rehearsal_frac=config.sleep.train.rehearsal_frac,
        seed=state.seed + cycle,
    )
    write_jsonl(phase_dir / "dataset.jsonl", rows)
    record = train_adapter(
        rows,
        parent_id=state.adapter_id,
        parent_failure_prob=state.failure_prob,
        cycle=cycle,
        config=config.sleep.train.model_dump(),
        fault_inject=config.sleep.train.fault_inject,
        half_lr=half_lr,
        improvement_step=config.sleep.train.improvement_step,
    )
    name = "adapter_retry.json" if half_lr else "adapter.json"
    write_json(phase_dir / name, record)
    return {"phase": "train", "adapter_id": record["id"], "n_rows": record["n_rows"]}


def _refresh(
    config: HunchConfig,
    run_dir: Path,
    state: RunState,
    cycle: int,
    phase_dir: Path,
    attempt: str,
    adapter: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if adapter is None:
        adapter = _read_adapter(run_dir, cycle, retries=0)
    selection = read_json(run_dir / f"cycle_{cycle:03d}" / "triage" / "selection.json")
    ids = set(selection["ordered_ids"]) | set(selection["false_alarm_ids"])
    out = phase_dir / attempt
    previous = None if state.probe_dir is None else run_dir / state.probe_dir
    summary = refit_probes(
        run_dir / f"cycle_{cycle:03d}" / "wake",
        out,
        episode_ids=ids,
        adapter_id=str(adapter["id"]),
        template_hash=state.template_hash,
        layers=config.gut.layers,
        calibrate=config.gut.calibrate,
        seed=state.seed,
        previous_dir=previous,
    )
    return {"phase": "refresh", "probe_dir": str(out.relative_to(run_dir)), **summary}


def _gate(
    config: HunchConfig,
    run_dir: Path,
    state: RunState,
    skills: SkillStore,
    registry: Registry,
    cycle: int,
    phase_dir: Path,
) -> tuple[SkillStore, dict[str, Any]]:
    skills.close()
    skills = SkillStore(run_dir / "skills.sqlite")
    decision, adapter = _score_candidate(
        config, run_dir, state, skills, cycle, phase_dir, retries=0
    )
    registry.add_adapter(adapter)
    if not decision.accepted:
        retry_dir = run_dir / f"cycle_{cycle:03d}" / "train"
        _train(config, run_dir, state, cycle, retry_dir, half_lr=True)
        retry_adapter = _read_adapter(run_dir, cycle, retries=1)
        _refresh(
            config,
            run_dir,
            state,
            cycle,
            run_dir / f"cycle_{cycle:03d}" / "refresh",
            "probes_retry",
            adapter=retry_adapter,
        )
        decision, adapter = _score_candidate(
            config, run_dir, state, skills, cycle, phase_dir, retries=1
        )
        registry.add_adapter(adapter)
    record_path = _adapter_path(run_dir, cycle, adapter["id"])
    if decision.accepted:
        adapter["status"] = "promoted"
        adapter["canary_metrics"] = {
            "prev_success": decision.prev_success,
            "new_success": decision.new_success,
        }
        write_json(record_path, adapter)
        registry.set_status(str(adapter["id"]), "promoted")
        skills.promote_candidates()
        state.adapter_id = str(adapter["id"])
        state.failure_prob = float(adapter["failure_prob"])
        state.probe_dir = _probe_relative(run_dir, cycle, decision.retries)
        state.skill_version += 1
        registry.add_probes(
            f"probes_{adapter['id']}", str(adapter["id"]), cycle, state.probe_dir or ""
        )
        write_jsonl(phase_dir / "accepted.jsonl", read_jsonl(_dataset_path(run_dir, cycle)))
    else:
        adapter["status"] = "rolled_back"
        write_json(record_path, adapter)
        registry.set_status(str(adapter["id"]), "rolled_back")
        _rollback_skills(run_dir, skills, cycle)
        skills = SkillStore(run_dir / "skills.sqlite")
        _quarantine(run_dir, cycle, decision.reason)
    payload = {
        "phase": "gate",
        "accepted": decision.accepted,
        "reason": decision.reason,
        "retries": decision.retries,
        "success_drop_pts": decision.success_drop_pts,
        "noop_rise_pts": decision.noop_rise_pts,
        "prev_success": decision.prev_success,
        "new_success": decision.new_success,
        "prev_noop": decision.prev_noop,
        "new_noop": decision.new_noop,
        "adapter_id": adapter["id"],
    }
    write_json(phase_dir / "decision.json", payload)
    return skills, payload


def _score_candidate(
    config: HunchConfig,
    run_dir: Path,
    state: RunState,
    skills: SkillStore,
    cycle: int,
    phase_dir: Path,
    retries: int,
) -> tuple[Any, dict[str, Any]]:
    adapter = _read_adapter(run_dir, cycle, retries=retries)
    games = _splits(config)["canary"]
    snapshot = _snapshot_path(run_dir, cycle)
    previous_store = SkillStore(snapshot) if snapshot.exists() else skills
    prev_logs = run_batch(
        games,
        policy=_policy(config, state.failure_prob, state.seed),
        gut=_gut(run_dir, state),
        skills=previous_store,
        rollout=_rollout(config, state, cycle, "canary"),
        base_seed=state.seed + 9,
        parallel=config.env.parallel,
    )
    if previous_store is not skills:
        previous_store.close()
    probe_rel = _probe_relative(run_dir, cycle, retries)
    candidate_gut = load_gut(run_dir / probe_rel, str(adapter["id"]), state.template_hash)
    new_logs = run_batch(
        games,
        policy=_policy(config, float(adapter["failure_prob"]), state.seed),
        gut=candidate_gut,
        skills=skills,
        rollout=_rollout(config, state, cycle, "canary"),
        base_seed=state.seed + 9,
        parallel=config.env.parallel,
    )
    decision = judge(
        success_rate(prev_logs),
        success_rate(new_logs),
        noop_rate(prev_logs),
        noop_rate(new_logs),
        config.sleep.gate.max_drop_pts,
        retries=retries,
    )
    del phase_dir
    return decision, adapter


def _dump_logs(phase_dir: Path, logs: list[EpisodeLog]) -> None:
    write_jsonl(phase_dir / "episodes.jsonl", [episode_record(episode) for episode in logs])
    steps: list[dict[str, Any]] = []
    for episode in logs:
        steps.extend(step_record(episode, step) for step in episode.steps)
    write_jsonl(phase_dir / "steps.jsonl", steps)
    write_features(phase_dir / "features", logs)


def _load_dreams(run_dir: Path, cycle: int) -> list[Dream]:
    path = run_dir / f"cycle_{cycle:03d}" / "dream" / "dreams.jsonl"
    return [Dream(**row) for row in read_jsonl(path)]


def _accepted_rehearsal(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for decision_path in sorted(run_dir.glob("cycle_*/gate/decision.json")):
        decision = read_json(decision_path)
        if not decision.get("accepted"):
            continue
        rows.extend(read_jsonl(decision_path.parent / "accepted.jsonl"))
    return rows


def _restore_or_snapshot(run_dir: Path, skills: SkillStore, cycle: int) -> None:
    snapshot = _snapshot_path(run_dir, cycle)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    skills.close()
    live = run_dir / "skills.sqlite"
    if snapshot.exists():
        shutil.copy(snapshot, live)
    else:
        shutil.copy(live, snapshot)


def _rollback_skills(run_dir: Path, skills: SkillStore, cycle: int) -> None:
    snapshot = _snapshot_path(run_dir, cycle)
    skills.close()
    if snapshot.exists():
        shutil.copy(snapshot, run_dir / "skills.sqlite")


def _snapshot_path(run_dir: Path, cycle: int) -> Path:
    return run_dir / "snapshots" / f"cycle_{cycle:03d}_skills.sqlite"


def _read_adapter(run_dir: Path, cycle: int, retries: int) -> dict[str, Any]:
    name = "adapter_retry.json" if retries else "adapter.json"
    payload = read_json(run_dir / f"cycle_{cycle:03d}" / "train" / name)
    if not isinstance(payload, dict):
        raise ValueError("adapter record is not an object")
    return payload


def _adapter_path(run_dir: Path, cycle: int, adapter_id: str) -> Path:
    train_dir = run_dir / f"cycle_{cycle:03d}" / "train"
    retry = train_dir / "adapter_retry.json"
    if retry.exists() and read_json(retry).get("id") == adapter_id:
        return retry
    return train_dir / "adapter.json"


def _dataset_path(run_dir: Path, cycle: int) -> Path:
    return run_dir / f"cycle_{cycle:03d}" / "train" / "dataset.jsonl"


def _probe_relative(run_dir: Path, cycle: int, retries: int) -> str:
    name = "probes_retry" if retries else "probes"
    path = run_dir / f"cycle_{cycle:03d}" / "refresh" / name
    return str(path.relative_to(run_dir))


def _quarantine(run_dir: Path, cycle: int, reason: str) -> None:
    path = run_dir / "quarantine.json"
    current = read_json(path) if path.exists() else {"cycles": []}
    cycles = list(current.get("cycles", []))
    cycles.append({"cycle": cycle, "reason": reason})
    write_json(path, {"cycles": cycles})
