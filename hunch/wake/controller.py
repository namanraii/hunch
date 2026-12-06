"""Intervention ladder with hysteresis, a cooldown, and a per-episode budget."""

from __future__ import annotations

from hunch.config import WakeCfg
from hunch.types import Decision, Risk


class Controller:
    def __init__(self, config: WakeCfg) -> None:
        self.levels = set(config.levels)
        self.budget = config.budget_per_episode
        self.cooldown = config.cooldown
        self.tau_on = {1: config.tau_on["l1"], 2: config.tau_on["l2"], 3: config.tau_on["l3"]}
        self.tau_off = {1: config.tau_off["l1"], 2: config.tau_off["l2"], 3: config.tau_off["l3"]}
        self.used = 0
        self.cooldown_left = 0
        self.latched = {1: False, 2: False, 3: False}

    def decide(self, risk: Risk) -> Decision:
        self._update(risk)
        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            return Decision(0, "cooldown")
        level = self._hot_level()
        if level == 0:
            return Decision(0, "calm")
        if self.used >= self.budget:
            return Decision(0, "budget")
        self.used += 1
        self.cooldown_left = self.cooldown
        return Decision(level, f"tau_l{level}")

    def _update(self, risk: Risk) -> None:
        scores = {1: risk.p_fail, 2: risk.p_noop, 3: risk.p_loop}
        for level, score in scores.items():
            if level not in self.levels:
                self.latched[level] = False
                continue
            if self.latched[level]:
                if score < self.tau_off[level]:
                    self.latched[level] = False
            elif score >= self.tau_on[level]:
                self.latched[level] = True

    def _hot_level(self) -> int:
        for level in (3, 2, 1):
            if level in self.levels and self.latched[level]:
                return level
        return 0
