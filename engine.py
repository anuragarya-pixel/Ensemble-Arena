"""Two-feature experiments. Fit once, then compare both kinds of voting."""
from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_iris, make_blobs, make_circles, make_moons
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATASETS = ("Two moons (U-shaped)", "Concentric circles", "Gaussian blobs", "XOR", "Iris")
MODELS = ("Logistic regression", "SVM", "Random forest", "K-nearest neighbors",
          "Decision tree", "Gaussian Naive Bayes")
RULES = ("Hard voting", "Soft voting")
METRICS = ("Accuracy", "Precision", "Recall", "F1 score")


@dataclass(frozen=True)
class Settings:
    dataset: str = DATASETS[0]
    models: tuple = MODELS[:3]
    samples: int = 300
    noise: float = 0.22
    test_pct: int = 25
    seed: int = 42
    depth: int = 6
    neighbors: int = 7
    c: float = 2.0
    trees: int = 60


def dataset(cfg):
    if cfg.dataset == "Iris":
        iris = load_iris()
        return iris.data[:, 2:], iris.target, tuple(iris.target_names), tuple(iris.feature_names[2:])
    params = dict(n_samples=cfg.samples, random_state=cfg.seed)
    if cfg.dataset == DATASETS[0]:
        x, y = make_moons(noise=cfg.noise, **params)
    elif cfg.dataset == DATASETS[1]:
        x, y = make_circles(noise=cfg.noise, factor=0.45, **params)
    elif cfg.dataset == DATASETS[2]:
        x, y = make_blobs(centers=[(-1, 0.5), (1, -0.5)], cluster_std=0.35+2*cfg.noise, **params)
    elif cfg.dataset == "XOR":
        rng = np.random.default_rng(cfg.seed)
        x = rng.uniform(-1.5, 1.5, (cfg.samples, 2))
        y = (x[:, 0] * x[:, 1] < 0).astype(int)
        x += rng.normal(0, cfg.noise, x.shape)
    else:
        raise ValueError("Unknown dataset")
    return x, y, ("Class 0", "Class 1"), ("Feature 1", "Feature 2")


def estimators(cfg):
    # Keeping the scaler inside the calibrated estimator also isolates its CV folds.
    pool = (
        make_pipeline(StandardScaler(), LogisticRegression(C=cfg.c, max_iter=1000)),
        CalibratedClassifierCV(make_pipeline(StandardScaler(), SVC(C=cfg.c)),
                               cv=3, n_jobs=1, ensemble=False),
        RandomForestClassifier(n_estimators=cfg.trees, max_depth=cfg.depth,
                               random_state=cfg.seed, n_jobs=1),
        make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=cfg.neighbors,
                                                            algorithm="kd_tree")),
        DecisionTreeClassifier(max_depth=cfg.depth, random_state=cfg.seed),
        GaussianNB(),
    )
    return [(f"model{i}", pool[MODELS.index(name)]) for i, name in enumerate(cfg.models)]


def fit(cfg, resolution=184):
    if len(cfg.models) < 2 or len(set(cfg.models)) != len(cfg.models):
        raise ValueError("Choose at least two distinct models.")
    x, y, classes, axes = dataset(cfg)
    train, test = train_test_split(np.arange(len(y)), random_state=cfg.seed,
                                   test_size=cfg.test_pct / 100, stratify=y)
    voter = VotingClassifier(estimators(cfg), voting="soft", n_jobs=1)
    voter.fit(x[train], y[train])
    pad = np.ptp(x, axis=0) * 0.10
    lo, hi = x.min(axis=0) - pad, x.max(axis=0) + pad
    w, h = resolution, round(resolution * .58)
    dx, dy = (hi-lo) / [w, h]
    xx, yy = np.meshgrid(lo[0]+(np.arange(w)+.5)*dx, hi[1]-(np.arange(h)+.5)*dy)
    # Predict points and grid together. All six estimators use argmax for labels.
    query = np.vstack((x, np.column_stack((xx.ravel(), yy.ravel()))))
    prob = np.stack([model.predict_proba(query) for model in voter.estimators_])
    return dict(x=x, y=y, classes=classes, axes=axes, test=test, train=train,
                bounds=(lo, hi), shape=(h, w), prob=prob)


def vote(prob, weights):
    """Model x sample x class -> two sets of class scores and predictions."""
    if len(weights) != len(prob) or min(weights) <= 0:
        raise ValueError("Each selected model needs a positive weight.")
    labels = prob.argmax(axis=2)
    hard = np.average(np.eye(prob.shape[2])[labels], axis=0, weights=weights)
    soft = np.average(prob, axis=0, weights=weights)
    scores = np.stack((hard, soft))
    return scores, np.vstack((scores.argmax(axis=2), labels))


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return np.array([accuracy_score(y, pred), p, r, f])


def evaluate(run, weights):
    scores, preds = vote(run["prob"], weights)
    test, y = run["test"], run["y"]
    table = np.array([metrics(y[test], row[test]) for row in preds])
    return scores[:, :len(y)], preds[:, :len(y)], preds[:, len(y):].reshape(
        len(preds), *run["shape"]), table
