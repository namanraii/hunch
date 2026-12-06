import numpy as np
import pytest
from hunch.gut.baselines import self_consistency_disagreement, verbalized_confidence
from hunch.gut.calibrate import OnlineCalibrator
from hunch.gut.probes import (
    ProbeMismatchError,
    expected_calibration_error,
    fit_head,
    layer_auroc,
    load_probes,
    safe_auroc,
    save_probes,
)


def test_linear_probe_beats_a_shuffled_label_control() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=240)
    direction = np.array([1.0, -1.0, 0.5, 0.0, 0.2, -0.3, 0.1, 0.4])
    features = rng.normal(scale=0.4, size=(240, 8)) + labels[:, None] * direction
    groups = np.array([f"g{index // 12}" for index in range(240)])
    model = fit_head(
        features,
        labels,
        groups,
        name="pre_fail",
        adapter_id="ada",
        template_hash="abc",
        layers=[0],
        kind="linear",
        seed=0,
        calibrate="isotonic",
    )
    scores = np.array([model.predict_proba(row) for row in features])
    real = safe_auroc(labels, scores)
    shuffled = labels.copy()
    rng.shuffle(shuffled)
    shuffled_model = fit_head(
        features,
        shuffled,
        groups,
        name="pre_fail",
        adapter_id="ada",
        template_hash="abc",
        layers=[0],
        kind="linear",
        seed=1,
        calibrate="none",
    )
    shuffled_scores = np.array([shuffled_model.predict_proba(row) for row in features])
    decoy = safe_auroc(shuffled, shuffled_scores)
    assert real is not None and decoy is not None
    assert real > 0.85
    assert real > decoy + 0.15


def test_layer_sweep_prefers_the_informative_layer() -> None:
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, size=200)
    groups = np.array([f"g{index // 10}" for index in range(200)])
    signal = rng.normal(scale=0.3, size=(200, 4)) + labels[:, None]
    noise = rng.normal(scale=1.0, size=(200, 4))
    scores = layer_auroc({0: noise, 1: signal}, labels, groups, seed=1)
    assert scores[1] is not None and scores[0] is not None
    assert scores[1] > scores[0]


def test_probe_refuses_a_mismatched_adapter(tmp_path) -> None:  # type: ignore[no-untyped-def]
    features = np.array([[0.0], [1.0], [0.0], [1.0]])
    labels = np.array([0, 1, 0, 1])
    groups = np.array(["a", "a", "b", "b"])
    model = fit_head(
        features,
        labels,
        groups,
        name="pre_fail",
        adapter_id="ada",
        template_hash="tmpl",
        layers=[0],
        kind="linear",
        seed=0,
        calibrate="none",
    )
    save_probes(tmp_path, {"pre_fail": model})
    with pytest.raises(ProbeMismatchError):
        load_probes(tmp_path, "other", "tmpl")


def test_calibration_and_verbalized_baselines() -> None:
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(probs, labels) == pytest.approx(0.0)
    assert verbalized_confidence("I am 80% sure") == pytest.approx(0.8)
    assert self_consistency_disagreement(["a", "a", "b"]) == pytest.approx(1 - 2 / 3)
    calibrator = OnlineCalibrator()
    for score, label in ((0.1, 0), (0.2, 0), (0.8, 1), (0.9, 1)):
        calibrator.observe(score, label)
    assert calibrator.fit()
    assert calibrator.apply(0.1) < calibrator.apply(0.9)
