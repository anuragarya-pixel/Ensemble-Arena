"""Single-feature regression experiments for Ensemble Arena."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, median_absolute_error,
                             r2_score, root_mean_squared_error)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

FUNCTIONS = {
    "Sine wave": lambda x: np.sin(x),
    "Linear": lambda x: 0.5*x - 1,
    "Quadratic": lambda x: 0.4*(x - 2.5)**2 - 1,
    "Stepped": lambda x: np.where(x < 1.5, -0.6, np.where(x < 3.5, 1., 0.1)),
    "Damped wave": lambda x: 1.5*np.cos(2.6*x)*np.exp(-0.35*x),
}
REGRESSORS = ("Linear regression", "SVR", "Decision tree", "Random forest",
              "K-nearest neighbors", "Polynomial ridge")
MEASURES = ("R²", "MAE", "RMSE", "Median AE")
ENSEMBLE = "Voting regressor"


@dataclass(frozen=True)
class RegressionConfig:
    function: str = "Sine wave"
    models: tuple = REGRESSORS[:3]
    samples: int = 80
    noise: float = 0.09
    outliers: int = 10
    test_pct: int = 25
    seed: int = 42
    depth: int = 6
    c: float = 2.
    epsilon: float = .1
    trees: int = 60
    neighbors: int = 7
    degree: int = 3


def make_data(cfg):
    rng = np.random.default_rng(cfg.seed)
    x = np.sort(rng.uniform(0, 5, cfg.samples))
    y = FUNCTIONS[cfg.function](x) + rng.normal(0, cfg.noise, cfg.samples)
    count = round(cfg.samples * cfg.outliers / 100)
    ids = rng.choice(cfg.samples, count, replace=False)
    y[ids] += rng.choice([-1., 1.], count) * rng.uniform(.5, 1.3, count)
    return x, y


def build_estimators(cfg):
    pool = (
        LinearRegression(),
        make_pipeline(StandardScaler(), SVR(kernel="rbf", C=cfg.c, epsilon=cfg.epsilon)),
        DecisionTreeRegressor(max_depth=cfg.depth, random_state=cfg.seed),
        RandomForestRegressor(n_estimators=cfg.trees, max_depth=cfg.depth,
                              random_state=cfg.seed, n_jobs=1),
        KNeighborsRegressor(n_neighbors=cfg.neighbors, algorithm="kd_tree"),
        make_pipeline(StandardScaler(), PolynomialFeatures(cfg.degree, include_bias=False),
                      Ridge(alpha=0.05)),
    )
    return [(f"reg{i}", pool[REGRESSORS.index(name)]) for i, name in enumerate(cfg.models)]


def score(y, prediction):
    r2 = r2_score(y, prediction) if np.ptp(y) else np.nan
    return [r2, mean_absolute_error(y, prediction), root_mean_squared_error(y, prediction),
            median_absolute_error(y, prediction)]


def run_regression(cfg, weights):
    """Train strictly on the training split. Score only at the exact test inputs."""
    if len(set(cfg.models)) != len(cfg.models) or len(cfg.models) < 2:
        raise ValueError("Choose at least two different regressors.")
    if len(weights) != len(cfg.models) or not all(0 < w < np.inf for w in weights):
        raise ValueError("Provide one positive weight per regressor.")
    x, y = make_data(cfg)
    train, test = train_test_split(np.arange(len(x)), random_state=cfg.seed,
                                   test_size=cfg.test_pct/100)
    train, test = np.sort(train), np.sort(test)
    voter = VotingRegressor(build_estimators(cfg), weights=list(weights), n_jobs=1)
    voter.fit(x[train, None], y[train])
    grid = np.linspace(0., 5., 700)
    query = np.r_[x, grid][:, None]
    values = np.vstack([voter.predict(query), voter.transform(query).T])
    predictions = values[:, :len(x)]
    metrics = np.array([score(y[test], row[test]) for row in predictions])
    return dict(x=x, y=y, train=train, test=test, grid=grid, curves=values[:, len(x):],
                predictions=predictions, metrics=metrics, names=(ENSEMBLE, *cfg.models),
                signal=FUNCTIONS[cfg.function](grid))
