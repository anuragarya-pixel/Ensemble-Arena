"""Reproducible comparisons between one fitted estimator and a bagged ensemble."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import BaggingClassifier, BaggingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import (DecisionTreeClassifier, DecisionTreeRegressor,
                          ExtraTreeClassifier, ExtraTreeRegressor)

import engine
import regression

CLASS_DATA = ("Gaussian blobs",) + tuple(d for d in engine.DATASETS if d != "Gaussian blobs")
REG_DATA = ("Double peak", *regression.FUNCTIONS)
BASES = ("Decision tree", "Extra tree", "K-nearest neighbors")
REG_BASES = (*BASES, "Ridge regression")


@dataclass(frozen=True)
class BagConfig:
    classification: bool
    dataset: str
    base: str
    samples: int
    noise: float
    test_pct: int
    seed: int
    estimators: int
    max_samples: int
    bootstrap: bool
    max_features: int = 1
    bootstrap_features: bool = False
    depth: int | None = None
    neighbors: int = 5


def double_peak(x):
    return np.exp(-x**2) + 1.5 * np.exp(-(x-2)**2)


def make_data(cfg):
    if cfg.classification:
        return engine.dataset(engine.Settings(dataset=cfg.dataset, samples=cfg.samples,
                                              noise=cfg.noise, seed=cfg.seed))
    if cfg.dataset == "Double peak":
        rng = np.random.default_rng(cfg.seed)
        x = np.sort(rng.uniform(-5., 5., cfg.samples))
        y = double_peak(x) + rng.normal(0, cfg.noise, len(x))
    else:
        x, y = regression.make_data(regression.RegressionConfig(
            function=cfg.dataset, samples=cfg.samples, noise=cfg.noise, seed=cfg.seed, outliers=0))
    return x[:, None], y, (), ("Feature (x)",)


def estimator(cfg):
    if cfg.base in BASES[:2]:
        choices = ((DecisionTreeClassifier, ExtraTreeClassifier) if cfg.classification
                   else (DecisionTreeRegressor, ExtraTreeRegressor))
        return choices[BASES.index(cfg.base)](max_depth=cfg.depth, random_state=cfg.seed)
    if cfg.base == BASES[2]:
        cls = KNeighborsClassifier if cfg.classification else KNeighborsRegressor
        return cls(n_neighbors=cfg.neighbors, algorithm="kd_tree")
    if not cfg.classification and cfg.base == REG_BASES[-1]:
        return Ridge(alpha=1.)
    raise ValueError("Unknown base estimator for this task.")


def fit_bag(cfg):
    x, y, classes, axes = make_data(cfg)
    train, test = train_test_split(np.arange(len(x)), test_size=cfg.test_pct/100,
                                   random_state=cfg.seed, stratify=y if cfg.classification else None)
    if not 1 <= cfg.max_samples <= len(train):
        raise ValueError("Max samples must be between one and the training set size.")
    if cfg.base == BASES[2] and cfg.neighbors > cfg.max_samples:
        raise ValueError("Choose at least as many samples as neighbors.")
    model = estimator(cfg)
    bag_type = BaggingClassifier if cfg.classification else BaggingRegressor
    bag = bag_type(estimator=estimator(cfg), n_estimators=cfg.estimators,
                   max_samples=cfg.max_samples, max_features=cfg.max_features,
                   bootstrap=cfg.bootstrap, bootstrap_features=cfg.bootstrap_features,
                   random_state=cfg.seed, n_jobs=1)
    for fitted in (model, bag):
        fitted.fit(x[train], y[train])
    draws = np.asarray(bag.estimators_samples_)
    result = dict(train=train, test=test, x=x, y=y, axes=axes, classes=classes,
                  unique=np.array([len(np.unique(row)) for row in draws]),
                  draws=train[draws], features=np.asarray(bag.estimators_features_))
    if cfg.classification:
        pad = np.ptp(x, axis=0)*.10
        lo, hi = x.min(axis=0)-pad, x.max(axis=0)+pad
        # The display grid never determines the reported scores.
        w = 128 if cfg.estimators <= 100 or cfg.base != BASES[2] else 80
        h = round(w*.58)
        dx, dy = (hi-lo)/[w, h]
        xx, yy = np.meshgrid(lo[0]+(np.arange(w)+.5)*dx, hi[1]-(np.arange(h)+.5)*dy)
        query = np.column_stack((xx.ravel(), yy.ravel()))
        result.update(bounds=(lo, hi), shape=(h, w))
    else:
        begin = -5 if cfg.dataset == "Double peak" else 0
        grid = np.linspace(begin, 5, 700)
        signal = double_peak if begin < 0 else regression.FUNCTIONS[cfg.dataset]
        result.update(x=x[:, 0], grid=grid, signal=signal(grid))
        query = grid[:, None]
    all_x = np.vstack((x, query))
    rows = np.stack([fitted.predict(all_x) for fitted in (model, bag)])
    preds, curves = rows[:, :len(y)], rows[:, len(y):]
    score = engine.metrics if cfg.classification else regression.score
    result.update(predictions=preds,
                  metrics=np.array([score(y[test], pred[test]) for pred in preds]))
    if cfg.classification:
        result["grids"] = curves.reshape(2, h, w)
    else:
        result["curves"] = curves
    return result
