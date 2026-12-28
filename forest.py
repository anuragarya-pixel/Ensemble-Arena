"""Standalone random forest experiment on two-dimensional classification data."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from engine import DATASETS, Settings, dataset, metrics

FOREST_DATASETS = ("Twin clusters", *DATASETS)
FEATURE_CHOICES = ("Manual", "Square root", "Log2", "All features")


@dataclass(frozen=True)
class ForestConfig:
    data: str = FOREST_DATASETS[0]
    samples: int = 500
    noise: float = .18
    test_pct: int = 25
    seed: int = 42
    trees: int = 100
    max_features: int | str | None = 2
    bootstrap: bool = True
    max_samples: int | None = 170
    depth: int | None = None
    min_leaf: int = 1
    criterion: str = "gini"


def forest_data(cfg):
    if cfg.data != FOREST_DATASETS[0]:
        return dataset(Settings(dataset=cfg.data, samples=cfg.samples, noise=cfg.noise, seed=cfg.seed))
    # Opposite labels for the centers and outer points of two neighboring clouds.
    rng = np.random.default_rng(cfg.seed)
    group = np.arange(cfg.samples) % 2
    centers = np.array([[0., 0.], [3., 3.]])
    offsets = rng.normal(0., 1.35, size=(cfg.samples, 2))
    inside = np.linalg.norm(offsets, axis=1) < 1.5
    y = np.where(inside, group, 1-group)
    x = centers[group] + offsets + rng.normal(0., cfg.noise, size=offsets.shape)
    return x, y, ("Class 0", "Class 1"), ("Col1", "Col2")


def fit_forest(cfg):
    x, y, classes, axes = forest_data(cfg)
    train, test = train_test_split(np.arange(len(y)), test_size=cfg.test_pct / 100,
                                   random_state=cfg.seed, stratify=y)
    draws = cfg.max_samples if cfg.bootstrap else None
    if draws is not None and not 1 <= draws <= len(train):
        raise ValueError("Max samples must fit within the training set.")
    clf = RandomForestClassifier(n_estimators=cfg.trees, criterion=cfg.criterion,
                                 max_features=cfg.max_features, bootstrap=cfg.bootstrap,
                                 max_samples=draws, max_depth=cfg.depth,
                                 min_samples_leaf=cfg.min_leaf, random_state=cfg.seed, n_jobs=1)
    clf.fit(x[train], y[train])
    probabilities = clf.predict_proba(x)
    pred = clf.classes_[probabilities.argmax(axis=1)]
    # Only use the mesh for the picture. All scores use the actual test coordinates.
    pad = .09 * np.ptp(x, axis=0)
    lo, hi = x.min(axis=0)-pad, x.max(axis=0)+pad
    w, h = 180, 102
    dx, dy = (hi-lo) / [w, h]
    xx, yy = np.meshgrid(lo[0]+(np.arange(w)+.5)*dx, hi[1]-(np.arange(h)+.5)*dy)
    mesh = np.column_stack((xx.ravel(), yy.ravel()))
    return dict(x=x, y=y, classes=classes, axes=axes, train=train, test=test, bounds=(lo, hi),
                grid=clf.predict(mesh).reshape(h, w), mesh=mesh, model=clf,
                predictions=pred, probabilities=probabilities,
                scores=metrics(y[test], pred[test]), importance=clf.feature_importances_,
                matrix=confusion_matrix(y[test], pred[test], labels=clf.classes_))


def inspect_tree(run, index):
    tree = run["model"].estimators_[index]
    pred = tree.predict(run["x"]).astype(int)
    test = run["test"]
    return dict(grid=tree.predict(run["mesh"]).reshape(run["grid"].shape).astype(int),
                predictions=pred, depth=tree.get_depth(), leaves=tree.get_n_leaves(),
                accuracy=float(np.mean(pred[test] == run["y"][test])),
                unique_rows=int(tree.tree_.n_node_samples[0]))
