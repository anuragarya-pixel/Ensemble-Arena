"""Boosting factories and true cumulative predictions, including stage zero."""
from dataclasses import dataclass
from pathlib import Path
import sys
import warnings

import numpy as np
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from engine import DATASETS, Settings, dataset
from regression import FUNCTIONS, RegressionConfig, make_data

BROWSER = sys.platform == "emscripten"
BOOSTERS = ("Gradient Boosting", "AdaBoost", "XGBoost", "LightGBM", "CatBoost")
PRESETS = {"Balanced": (40, 0.1, 3, 1.), "Shallow trees": (40, 0.2, 1, .8)}
REPLAYS = Path(__file__).with_name("replays.npz")


@dataclass(frozen=True)
class Boost:
    classification: bool
    name: str
    dataset: str
    rounds: int = 40
    rate: float = .1
    depth: int = 3
    fraction: float = 1.
    seed: int = 42


def booster(c):
    cls = c.classification
    params = dict(n_estimators=c.rounds, learning_rate=c.rate, random_state=c.seed)
    if c.name == "AdaBoost":
        tree = DecisionTreeClassifier if cls else DecisionTreeRegressor
        model = AdaBoostClassifier if cls else AdaBoostRegressor
        return model(estimator=tree(max_depth=c.depth), **params)
    params.update(max_depth=c.depth, subsample=c.fraction)
    if c.name == "Gradient Boosting":
        return (GradientBoostingClassifier if cls else GradientBoostingRegressor)(**params)
    if c.name == "XGBoost":
        from xgboost import XGBClassifier, XGBRegressor
        return (XGBClassifier if cls else XGBRegressor)(**params, n_jobs=1, tree_method="hist")
    if c.name == "LightGBM":
        from lightgbm import LGBMClassifier, LGBMRegressor
        return (LGBMClassifier if cls else LGBMRegressor)(
            **params, num_leaves=min(31, 2**c.depth), subsample_freq=1,
            min_child_samples=5, n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
    if c.name == "CatBoost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        return (CatBoostClassifier if cls else CatBoostRegressor)(
            **params, bootstrap_type="Bernoulli", thread_count=1,
            allow_writing_files=False, verbose=False)
    raise ValueError("Unknown booster")


def sample(cls, name, seed=42):
    if cls:
        x, y, classes, axes = dataset(Settings(dataset=name, seed=seed))
        return dict(x=x, y=y, classes=classes, axes=axes)
    x, y = make_data(RegressionConfig(function=name, samples=180, noise=.14, outliers=3, seed=seed))
    return dict(x=x, y=y)


def predictions(model, query, name):
    if name in BOOSTERS[:2]:
        yield from model.staged_predict(query)
    elif name == "CatBoost":
        yield from model.staged_predict(query, eval_period=1, thread_count=1)
    elif name == "XGBoost":
        for i in range(1, model.get_booster().num_boosted_rounds()+1):
            yield model.predict(query, iteration_range=(0, i))
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
            for i in range(1, model.n_estimators_+1):
                yield model.predict(query, num_iteration=i)


def fit_stages(c):
    cls = c.classification
    data = sample(cls, c.dataset, c.seed)
    x, y = data["x"], data["y"]
    train, test = train_test_split(np.arange(len(y)), test_size=.25, random_state=c.seed,
                                   stratify=y if cls else None)
    if c.name == "AdaBoost" and c.fraction < 1:
        # A fixed subset, since sklearn AdaBoost does its own adaptive weighting.
        train, _ = train_test_split(train, train_size=c.fraction, random_state=c.seed,
                                    stratify=y[train] if cls else None)
    if cls:
        lo, hi = x.min(0)-np.ptp(x, axis=0)*.1, x.max(0)+np.ptp(x, axis=0)*.1
        w, h = 112, 64
        dx, dy = (hi-lo) / [w, h]
        xx, yy = np.meshgrid(lo[0]+(np.arange(w)+.5)*dx, hi[1]-(np.arange(h)+.5)*dy)
        query = np.vstack([x, np.c_[xx.ravel(), yy.ravel()]])
        data.update(bounds=np.array([lo, hi]))
        baseline = np.bincount(y[train]).argmax()
    else:
        grid = np.linspace(0, 5, 401)
        data.update(grid=grid, signal=FUNCTIONS[c.dataset](grid))
        query = np.r_[x, grid][:, None]
        baseline = y[train].mean()
    model = booster(c).fit(query[train], y[train])
    rows = [np.full(len(query), baseline)]
    rows.extend(np.asarray(p).ravel() for p in predictions(model, query, c.name))
    values = np.array(rows, dtype=np.int16 if cls else float)
    data.update(train=train, test=test, predictions=values[:, :len(x)])
    if cls:
        data["maps"] = values[:, len(x):].reshape(-1, h, w)
    else:
        data["curves"] = values[:, len(x):]
    return data


def replay_key(c):
    options = DATASETS if c.classification else tuple(FUNCTIONS)
    return f"{int(c.classification)}_{c.name}_{options.index(c.dataset)}_{c.depth}_"


def replay(c):
    prefix = replay_key(c)
    with np.load(REPLAYS, allow_pickle=False) as archive:
        return {k[len(prefix):]: archive[k] for k in archive.files if k.startswith(prefix)}


def trace(data, cls):
    y, p = data["y"], data["predictions"]
    def metric(ids):
        if cls:
            return (y[ids] == p[:, ids]).mean(axis=1)
        return np.sqrt(((y[ids]-p[:, ids])**2).mean(axis=1))
    return metric(data["train"]), metric(data["test"])


if __name__ == "__main__":
    # Static browser examples contain only generated public data and predictions.
    arrays = {}
    for cls in (False, True):
        for name in BOOSTERS[2:]:
            for dataset_name in (DATASETS if cls else FUNCTIONS):
                for settings in PRESETS.values():
                    config = Boost(cls, name, dataset_name, *settings)
                    run = fit_stages(config)
                    arrays.update({replay_key(config)+key: value for key, value in run.items()})
    np.savez_compressed(REPLAYS, **arrays)
