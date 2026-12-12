"""Command line. `run --resume` continues at the first unfinished phase."""

from __future__ import annotations

import argparse
from pathlib import Path

from hunch import __version__
from hunch.config import load_config
from hunch.orchestrator.cycle import run_cycles
from hunch.sleep.report import write_report
from hunch.ui.dashboard import write_dashboard


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hunch")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run one or more wake/sleep cycles")
    run_parser.add_argument("--config", required=True, type=Path)
    run_parser.add_argument("--seed", type=int, default=0)
    run_parser.add_argument("--resume", action="store_true")
    run_parser.add_argument("--run-dir", type=Path)
    run_parser.add_argument("--cycles", type=int)
    run_parser.add_argument(
        "--mirror", type=Path, help="second copy of the run dir (e.g. Google Drive); alfworld"
    )

    eval_parser = sub.add_parser("eval", help="evaluate a finished run on a fixed split")
    eval_parser.add_argument("--config", required=True, type=Path)
    eval_parser.add_argument("--run-dir", required=True, type=Path)
    eval_parser.add_argument("--split", default="dev", choices=["dev", "canary", "seen", "unseen"])
    eval_parser.add_argument("--seed", type=int, default=0)

    report_parser = sub.add_parser("report", help="write sleep reports and the dashboard")
    report_parser.add_argument("--run", required=True, type=Path)

    args = parser.parse_args(argv)
    if args.command == "run":
        _run(args.config, args.seed, args.resume, args.run_dir, args.cycles, args.mirror)
    elif args.command == "eval":
        _eval(args.config, args.run_dir, args.split, args.seed)
    else:
        _report(args.run)


def _run(
    config_path: Path,
    seed: int,
    resume: bool,
    run_dir: Path | None,
    cycles: int | None,
    mirror: Path | None = None,
) -> None:
    del resume  # finished phases are skipped whether or not the flag is passed
    config = load_config(config_path)
    directory = run_dir or Path("runs") / f"{config.condition}_s{seed}"
    state = run_cycles(config, directory, seed, cycles, mirror=mirror)
    print(f"run {directory} through cycle {state.next_cycle - 1}")


def _eval(config_path: Path, run_dir: Path, split: str, seed: int) -> None:
    from hunch.envs.household import split_game_ids
    from hunch.eval.metrics import summarize
    from hunch.eval.stats import bootstrap_mean_ci
    from hunch.orchestrator.cycle import _gut, _policy, _rollout
    from hunch.orchestrator.state import load_state
    from hunch.storage import write_json
    from hunch.wake.runner import run_batch

    config = load_config(config_path)
    state = load_state(
        run_dir / "state.json",
        condition=config.condition,
        seed=seed,
        failure_prob=config.model.initial_failure_prob,
        template_hash="",
    )
    from hunch.agent.prompts import TEMPLATE_HASH

    state.template_hash = state.template_hash or TEMPLATE_HASH
    splits = split_game_ids(config.env.pool_size, config.env.canary_games, config.env.dev_games)
    from hunch.memory.skill_store import SkillStore

    skills = SkillStore(run_dir / "skills.sqlite")
    try:
        logs = run_batch(
            splits[split],
            policy=_policy(config, state.failure_prob, seed),
            gut=_gut(run_dir, state),
            skills=skills,
            rollout=_rollout(config, state, state.next_cycle, split),
            base_seed=seed + 11,
            parallel=config.env.parallel,
        )
    finally:
        skills.close()
    summary = summarize(logs)
    point, low, high = bootstrap_mean_ci(
        [1.0 if episode.success else 0.0 for episode in logs], seed
    )
    payload = {**summary, "split": split, "success_mean": point, "success_ci": [low, high]}
    write_json(run_dir / f"manual_eval_{split}.json", payload)
    print(
        f"{split} success {point:.3f} (95% CI {low:.3f}–{high:.3f}) "
        f"noop {summary['noop_rate']:.3f} over {summary['n_episodes']} games"
    )


def _report(run_dir: Path) -> None:
    wrote = False
    for cycle_dir in sorted(path for path in run_dir.glob("cycle_*") if path.is_dir()):
        path = write_report(cycle_dir)
        print(path)
        wrote = True
    dashboard = write_dashboard(run_dir)
    print(dashboard)
    if not wrote:
        print(f"no sleep cycles in {run_dir}")
