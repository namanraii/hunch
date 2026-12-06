"""Online scoring. A probe is never served against a different adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hunch.gut.calibrate import OnlineCalibrator
from hunch.gut.probes import ProbeModel, load_probes
from hunch.types import Risk


class ColdGut:
    """Used before the first probe fit. Scores stay at zero so the ladder stays quiet."""

    def pre(self, hidden: np.ndarray) -> Risk:
        del hidden
        return Risk(0.0, 0.0, 0.0)

    def post(self, feats: np.ndarray) -> float:
        del feats
        return 0.0


class ServingGut:
    def __init__(
        self,
        models: dict[str, ProbeModel],
        adapter_id: str,
        template_hash: str,
        calibrator: OnlineCalibrator | None = None,
    ) -> None:
        self.models = models
        self.adapter_id = adapter_id
        self.template_hash = template_hash
        self.calibrator = calibrator

    def pre(self, hidden: np.ndarray) -> Risk:
        risk = Risk(
            p_fail=self._score("pre_fail", hidden),
            p_noop=self._score("pre_noop", hidden),
            p_loop=self._score("pre_loop", hidden),
        )
        if self.calibrator is None:
            return risk
        return Risk(self.calibrator.apply(risk.p_fail), risk.p_noop, risk.p_loop)

    def post(self, feats: np.ndarray) -> float:
        return self._score("post_noop", feats)

    def observe_outcome(self, score: float, label: int) -> None:
        if self.calibrator is not None:
            self.calibrator.observe(score, label)

    def refit_online(self) -> bool:
        if self.calibrator is None:
            return False
        return self.calibrator.fit()

    def _score(self, name: str, feats: np.ndarray) -> float:
        model = self.models.get(name)
        if model is None:
            return 0.0
        if model.adapter_id != self.adapter_id or model.template_hash != self.template_hash:
            from hunch.gut.probes import ProbeMismatchError

            raise ProbeMismatchError(
                f"{name} belongs to {model.adapter_id} / {model.template_hash}"
            )
        return model.predict_proba(feats)


def load_gut(probe_dir: Path | None, adapter_id: str, template_hash: str) -> ColdGut | ServingGut:
    if probe_dir is None or not (probe_dir / "meta.json").exists():
        return ColdGut()
    models = load_probes(probe_dir, adapter_id, template_hash)
    return ServingGut(models, adapter_id, template_hash)
