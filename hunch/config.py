"""YAML configs. Unknown keys are errors so a typo cannot silently change a run."""

from __future__ import annotations

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    backend: str = "mock"
    quant: str = "none"
    dtype: str = "float32"
    initial_failure_prob: float = 0.0
    # transformers backend only. `adapter` is a frozen LoRA directory (env vars expand);
    # `adapter_sha256` pins its adapter_model.safetensors.
    adapter: str | None = None
    adapter_sha256: str | None = None
    max_new_tokens: int = 64
    temperature: float = 0.7


class EnvCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = "mock"
    split: str = "train"
    pool_size: int = 240
    canary_games: int = 20
    dev_games: int = 20
    day_episodes: int = 16
    max_steps: int = 40
    parallel: int = 2
    loop_window: int = 5
    # alfworld only. `catalog`: JSON list of {game_id, split, task_type}; null builds it
    # from ALFWORLD_DATA. `holdout`: JSON object of game-id lists kept out of the dev slice
    # and the training draw. `eval_splits`: dev, valid_seen, valid_unseen.
    data_root: str | None = None
    catalog: str | None = None
    holdout: str | None = None
    eval_splits: list[str] = Field(default_factory=lambda: ["dev"])
    # Minutes between copies of the run directory to the mirror (for example Google Drive).
    mirror_every_min: float = 10.0


class GutCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layers: list[int] = Field(default_factory=lambda: [0])
    heads: list[str] = Field(
        default_factory=lambda: ["pre_fail", "pre_noop", "pre_loop", "post_noop"]
    )
    calibrate: str = "isotonic"
    feature_dim: int = 32
    online_episodes: int = 0


class WakeCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    levels: list[int] = Field(default_factory=list)
    budget_per_episode: int = 6
    cooldown: int = 2
    tau_on: dict[str, float] = Field(default_factory=lambda: {"l1": 0.45, "l2": 0.60, "l3": 0.70})
    tau_off: dict[str, float] = Field(default_factory=lambda: {"l1": 0.35, "l2": 0.50, "l3": 0.55})
    k_start: int = 1
    k_nudge: int = 2
    n_cands: int = 3
    sample_temperature: float = 0.7
    loop_penalty_weight: float = 0.3
    history_window: int = 8
    escalate_l2: bool = True


class DreamCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_continuations: int = 150
    per_pivot: int = 4
    max_pivots: int = 2
    temperature: float = 0.8
    modes: list[str] = Field(default_factory=lambda: ["plain", "skill", "hint"])
    max_verified: int = 40
    max_steps: int = 25


class DistillCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ab_games: int = 8
    max_skills: int = 60
    token_cap: int = 400
    merge_cosine: float = 0.88
    decay: float = 0.98
    min_uses: int = 3


class TrainCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int = 16
    alpha: int = 32
    lr: float = 1e-4
    epochs: int = 2
    rehearsal_frac: float = 0.25
    improvement_step: float = 0.05
    fault_inject: bool = False
    max_seq_len: int = 1536


class GateCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_drop_pts: float = 5


class SleepCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    replay_frac: float = 0.6
    quotas: dict[str, float] = Field(
        default_factory=lambda: {"blind": 0.35, "caught": 0.25, "saves": 0.20, "clean": 0.20}
    )
    task_cap: float = 0.40
    false_alarm_threshold: float = 0.45
    dream: DreamCfg = Field(default_factory=DreamCfg)
    distill: DistillCfg = Field(default_factory=DistillCfg)
    train: TrainCfg = Field(default_factory=TrainCfg)
    gate: GateCfg = Field(default_factory=GateCfg)

    @model_validator(mode="after")
    def quotas_sum_to_one(self) -> Self:
        total = sum(self.quotas.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"sleep quotas must sum to 1, got {total}")
        return self


class HunchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    condition: str
    cycles: int = 1
    model: ModelCfg
    env: EnvCfg = Field(default_factory=EnvCfg)
    gut: GutCfg = Field(default_factory=GutCfg)
    wake: WakeCfg = Field(default_factory=WakeCfg)
    sleep: SleepCfg = Field(default_factory=SleepCfg)

    @model_validator(mode="after")
    def splits_fit_in_the_pool(self) -> Self:
        held = self.env.canary_games + self.env.dev_games
        if held >= self.env.pool_size:
            raise ValueError("canary_games + dev_games must be smaller than pool_size")
        return self


def load_config(path: Path) -> HunchConfig:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not contain a mapping")
    return HunchConfig.model_validate(data)
