"""Linear probes are the primary gut. A one-hidden-layer MLP is the comparator."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

from hunch.gut.calibrate import apply_isotonic, fit_isotonic


class ProbeMismatchError(RuntimeError):
    """Raised when a probe is loaded onto a different adapter or prompt template."""


@dataclass
class ProbeModel:
    name: str
    adapter_id: str
    template_hash: str
    layers: list[int]
    kind: str
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray | None
    intercept: float
    constant: float | None
    iso_x: np.ndarray | None
    iso_y: np.ndarray | None
    w0: np.ndarray | None = None
    b0: np.ndarray | None = None
    w1: np.ndarray | None = None
    b1: float = 0.0
    val_auroc: float | None = None

    def predict_proba(self, raw: np.ndarray) -> float:
        if self.constant is not None:
            return float(self.constant)
        features = np.asarray(raw, dtype=np.float64).reshape(-1)
        if features.shape != self.mean.shape:
            raise ProbeMismatchError(
                f"{self.name} expected features {self.mean.shape}, got {features.shape}"
            )
        scaled = (features - self.mean) / self.scale
        if self.kind == "mlp":
            if self.w0 is None or self.b0 is None or self.w1 is None:
                raise ProbeMismatchError(f"{self.name} is missing MLP weights")
            hidden = np.maximum(0.0, scaled @ self.w0 + self.b0)
            logit = float(hidden @ self.w1 + self.b1)
        else:
            if self.coef is None:
                raise ProbeMismatchError(f"{self.name} is missing linear weights")
            logit = float(self.coef @ scaled + self.intercept)
        probability = 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))
        if self.iso_x is not None and self.iso_y is not None:
            probability = apply_isotonic(probability, self.iso_x, self.iso_y)
        return float(min(1.0, max(0.0, probability)))


def safe_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for index in range(n_bins):
        if index == n_bins - 1:
            mask = (probs >= edges[index]) & (probs <= edges[index + 1])
        else:
            mask = (probs >= edges[index]) & (probs < edges[index + 1])
        count = int(mask.sum())
        if count == 0:
            continue
        accuracy = float(labels[mask].mean())
        confidence = float(probs[mask].mean())
        total += (count / len(probs)) * abs(accuracy - confidence)
    return float(total)


def precision_at_recall(
    labels: np.ndarray, scores: np.ndarray, target_recall: float
) -> float | None:
    positives = int(labels.sum())
    if positives == 0:
        return None
    order = np.argsort(-scores)
    hit = 0
    chosen = 0
    for index in order:
        chosen += 1
        hit += int(labels[index])
        if hit / positives >= target_recall:
            return hit / chosen
    return hit / chosen if chosen else None


def lead_time(scores: list[float], threshold: float) -> int | None:
    """Steps between the first alarm and the end of a failed episode."""
    for index, score in enumerate(scores):
        if score >= threshold:
            return len(scores) - 1 - index
    return None


def threshold_for_precision(
    labels: np.ndarray, scores: np.ndarray, target_precision: float
) -> float:
    order = np.argsort(-scores)
    hit = 0
    best = 1.0
    for chosen, index in enumerate(order, start=1):
        hit += int(labels[index])
        precision = hit / chosen
        if precision >= target_precision:
            best = float(scores[index])
        else:
            break
    return best


def _standardize(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return (features - mean) / scale, mean, scale


def _holdout_masks(groups: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray] | None:
    games = sorted(set(groups.tolist()))
    if len(games) < 2:
        return None
    rng = np.random.default_rng(seed)
    order = list(games)
    rng.shuffle(order)
    val_games = set(order[: max(1, len(order) // 5)])
    val = np.array([group in val_games for group in groups])
    train = ~val
    if not train.any() or not val.any():
        return None
    return train, val


def fit_head(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    name: str,
    adapter_id: str,
    template_hash: str,
    layers: list[int],
    kind: str,
    seed: int,
    calibrate: str,
) -> ProbeModel:
    """Fit one head. A single-class label becomes a constant predictor."""
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        value = float(labels[0]) if len(labels) else 0.0
        width = features.shape[1] if features.ndim == 2 and features.shape[0] else 1
        return ProbeModel(
            name=name,
            adapter_id=adapter_id,
            template_hash=template_hash,
            layers=list(layers),
            kind="constant",
            mean=np.zeros(width),
            scale=np.ones(width),
            coef=None,
            intercept=0.0,
            constant=value,
            iso_x=None,
            iso_y=None,
            val_auroc=None,
        )
    masks = _holdout_masks(groups, seed)
    if masks is None:
        train_x, train_y = features, labels
        val_x, val_y = features[:0], labels[:0]
    else:
        train_mask, val_mask = masks
        train_x, train_y = features[train_mask], labels[train_mask]
        val_x, val_y = features[val_mask], labels[val_mask]
        if len(np.unique(train_y)) < 2:
            train_x, train_y = features, labels
            val_x, val_y = features[:0], labels[:0]
    scaled, mean, scale = _standardize(train_x)
    model = ProbeModel(
        name=name,
        adapter_id=adapter_id,
        template_hash=template_hash,
        layers=list(layers),
        kind=kind,
        mean=mean,
        scale=scale,
        coef=None,
        intercept=0.0,
        constant=None,
        iso_x=None,
        iso_y=None,
    )
    if kind == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(32,), max_iter=200, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(scaled, train_y)
        model.w0 = np.asarray(clf.coefs_[0], dtype=np.float64)
        model.b0 = np.asarray(clf.intercepts_[0], dtype=np.float64)
        model.w1 = np.asarray(clf.coefs_[1], dtype=np.float64).reshape(-1)
        model.b1 = float(np.asarray(clf.intercepts_[1]).reshape(-1)[0])
    else:
        linear = LogisticRegression(C=1.0, class_weight="balanced", max_iter=400, random_state=seed)
        linear.fit(scaled, train_y)
        model.coef = np.asarray(linear.coef_, dtype=np.float64)[0]
        model.intercept = float(np.asarray(linear.intercept_, dtype=np.float64)[0])
        model.kind = "linear"
    if len(val_y) and len(np.unique(val_y)) > 1:
        val_scores = np.array([model.predict_proba(row) for row in val_x])
        model.val_auroc = safe_auroc(val_y, val_scores)
        if calibrate == "isotonic":
            # Calibrate the raw probability. fit_isotonic sees predict_proba output,
            # which already includes any previous map, so fit against a copy without it.
            raw_scores = _raw_scores(model, val_x)
            fitted = fit_isotonic(raw_scores, val_y.astype(np.float64))
            if fitted is not None:
                model.iso_x, model.iso_y = fitted
                val_scores = np.array([model.predict_proba(row) for row in val_x])
                model.val_auroc = safe_auroc(val_y, val_scores)
    return model


def _raw_scores(model: ProbeModel, features: np.ndarray) -> np.ndarray:
    saved = (model.iso_x, model.iso_y)
    model.iso_x = None
    model.iso_y = None
    scores = np.array([model.predict_proba(row) for row in features])
    model.iso_x, model.iso_y = saved
    return scores


def layer_auroc(
    features_by_layer: dict[int, np.ndarray],
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> dict[int, float | None]:
    scores: dict[int, float | None] = {}
    for layer, features in features_by_layer.items():
        model = fit_head(
            features,
            labels,
            groups,
            name=f"layer_{layer}",
            adapter_id="sweep",
            template_hash="sweep",
            layers=[layer],
            kind="linear",
            seed=seed,
            calibrate="none",
        )
        masks = _holdout_masks(groups, seed)
        if masks is None or model.constant is not None:
            scores[layer] = None
            continue
        _, val_mask = masks
        val_scores = np.array([model.predict_proba(row) for row in features[val_mask]])
        scores[layer] = safe_auroc(labels[val_mask], val_scores)
    return scores


def save_probes(directory: Path, models: dict[str, ProbeModel]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    meta: list[dict[str, object]] = []
    adapter_id = ""
    template_hash = ""
    for name, model in models.items():
        adapter_id = model.adapter_id
        template_hash = model.template_hash
        payload: dict[str, np.ndarray] = {
            "mean": model.mean,
            "scale": model.scale,
            "coef": model.coef if model.coef is not None else np.zeros(0),
            "intercept": np.array([model.intercept]),
            "constant": np.array([np.nan if model.constant is None else model.constant]),
            "iso_x": model.iso_x if model.iso_x is not None else np.zeros(0),
            "iso_y": model.iso_y if model.iso_y is not None else np.zeros(0),
            "w0": model.w0 if model.w0 is not None else np.zeros((0, 0)),
            "b0": model.b0 if model.b0 is not None else np.zeros(0),
            "w1": model.w1 if model.w1 is not None else np.zeros(0),
            "b1": np.array([model.b1]),
        }
        np.savez(directory / f"{name}.npz", **payload)  # type: ignore[arg-type]
        meta.append(
            {
                "name": name,
                "kind": model.kind,
                "layers": model.layers,
                "val_auroc": model.val_auroc,
            }
        )
    (directory / "meta.json").write_text(
        json.dumps(
            {"adapter_id": adapter_id, "template_hash": template_hash, "heads": meta},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def load_probes(directory: Path, adapter_id: str, template_hash: str) -> dict[str, ProbeModel]:
    meta_path = directory / "meta.json"
    meta = json.loads(meta_path.read_text())
    if meta["adapter_id"] != adapter_id or meta["template_hash"] != template_hash:
        raise ProbeMismatchError(
            f"probe set is bound to adapter {meta['adapter_id']} template {meta['template_hash']}, "
            f"refusing to serve it as {adapter_id} / {template_hash}"
        )
    loaded: dict[str, ProbeModel] = {}
    for head in meta["heads"]:
        name = str(head["name"])
        with np.load(directory / f"{name}.npz") as blob:
            constant_value = float(blob["constant"][0])
            constant = None if np.isnan(constant_value) else constant_value
            coef = np.asarray(blob["coef"], dtype=np.float64)
            iso_x = np.asarray(blob["iso_x"], dtype=np.float64)
            iso_y = np.asarray(blob["iso_y"], dtype=np.float64)
            w0 = np.asarray(blob["w0"], dtype=np.float64)
            loaded[name] = ProbeModel(
                name=name,
                adapter_id=adapter_id,
                template_hash=template_hash,
                layers=list(head["layers"]),
                kind=str(head["kind"]),
                mean=np.asarray(blob["mean"], dtype=np.float64),
                scale=np.asarray(blob["scale"], dtype=np.float64),
                coef=None if coef.size == 0 else coef,
                intercept=float(blob["intercept"][0]),
                constant=constant,
                iso_x=None if iso_x.size == 0 else iso_x,
                iso_y=None if iso_y.size == 0 else iso_y,
                w0=None if w0.size == 0 else w0,
                b0=None if np.asarray(blob["b0"]).size == 0 else np.asarray(blob["b0"]),
                w1=None if np.asarray(blob["w1"]).size == 0 else np.asarray(blob["w1"]),
                b1=float(blob["b1"][0]),
                val_auroc=head["val_auroc"],
            )
    return loaded
