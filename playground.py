"""Out-of-fold stacking and repeated learning experiments on generated data."""
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from boosting import BROWSER, Boost, booster, sample
from engine import Settings, dataset, metrics
from regression import FUNCTIONS, RegressionConfig, make_data, score

BASES = ("Decision tree", "Random forest", "SVM", "KNN", "Gradient boosting") + (
    () if BROWSER else ("XGBoost",))


def learner(name, cls, seed):
    if name == "Random forest":
        return forest(cls, seed, 30, 6)
    if name == "Decision tree":
        return (DecisionTreeClassifier if cls else DecisionTreeRegressor)(max_depth=5, random_state=seed)
    if name == "SVM":
        if cls:
            return CalibratedClassifierCV(make_pipeline(StandardScaler(), SVC(C=2)), cv=3, n_jobs=1)
        return make_pipeline(StandardScaler(), SVR(C=2))
    if name == "KNN":
        model = KNeighborsClassifier if cls else KNeighborsRegressor
        return make_pipeline(StandardScaler(), model(7, algorithm="kd_tree"))
    if name == "Gradient boosting":
        return (GradientBoostingClassifier if cls else GradientBoostingRegressor)(
            n_estimators=30, max_depth=2, random_state=seed)
    if name == "XGBoost":
        return booster(Boost(cls, name, "", rounds=30, seed=seed))
    if name == "Logistic regression" and cls:
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    if name == "Ridge":
        return make_pipeline(StandardScaler(), RidgeClassifier() if cls else Ridge())
    raise ValueError("Unknown learner")


def forest(cls, seed, trees, depth):
    model = RandomForestClassifier if cls else RandomForestRegressor
    return model(n_estimators=trees, max_depth=depth, random_state=seed, n_jobs=1)


def output(model, x, probability):
    if probability:
        values = model.predict_proba(x)
        return values[:, 1:] if values.shape[1] == 2 else values
    return model.predict(x).reshape(-1, 1)


def stack(cls, name, bases, meta, folds=3, passthrough=False, method="Auto", seed=42):
    if len(set(bases)) < 2:
        raise ValueError("Choose two different base models.")
    d = sample(cls, name, seed)
    x, y = d["x"], d["y"]
    tr, te = train_test_split(np.arange(len(y)), test_size=.25, random_state=seed,
                              stratify=y if cls else None)
    if cls:
        lo, hi = x.min(0)-np.ptp(x,axis=0)*.1, x.max(0)+np.ptp(x,axis=0)*.1
        w,h = 120,70
        dx,dy = (hi-lo)/[w,h]
        xx,yy = np.meshgrid(lo[0]+(np.arange(w)+.5)*dx,hi[1]-(np.arange(h)+.5)*dy)
        grid = np.c_[xx.ravel(),yy.ravel()]
        d["bounds"] = lo,hi
    else:
        x = x[:,None]
        grid = np.linspace(0,5,320)[:,None]
        d.update(grid=grid[:,0],signal=FUNCTIONS[name](grid[:,0]))
    query = np.vstack([x[te],grid])
    cv = (StratifiedKFold if cls else KFold)(folds,shuffle=True,random_state=seed)
    splits = [(tr[a],tr[b]) for a,b in cv.split(x[tr],y[tr])]
    prob = cls and method != "Predict"
    oof, inputs, preds, widths = [], [], [], []
    for base in bases:
        prototype = learner(base,cls,seed)
        width = len(d["classes"]) if prob and len(d["classes"])>2 else 1
        block = np.full((len(y),width),np.nan)
        for fit_ids,held in splits:
            fitted = clone(prototype).fit(x[fit_ids],y[fit_ids])
            block[held] = output(fitted,x[held],prob)
        oof.append(block[tr])
        model = prototype.fit(x[tr],y[tr])
        inputs.append(output(model,query,prob))
        widths.append(width)
        preds.append(model.predict(query))
    if passthrough:
        oof.append(x[tr])
        inputs.append(query)
    features, future = np.hstack(oof), np.hstack(inputs)
    final = learner(meta,cls,seed).fit(features,y[tr])
    predictions = np.stack([final.predict(future), *preds])
    # Keep test predictions separate from the out-of-fold training matrix.
    rows = np.zeros((len(predictions),len(y)),dtype=predictions.dtype)
    rows[:,te] = predictions[:,:len(te)]
    measure = metrics if cls else score
    d.update(train=tr,test=te,predictions=rows,metrics=np.array([measure(y[te],r[te]) for r in rows]),
             oof=features,inputs=future[:len(te)],widths=widths,splits=splits,prob=prob,
             raw=x,meta=meta,bases=bases,pass_raw=passthrough)
    surface = predictions[:,len(te):]
    if cls:
        d["maps"] = surface.reshape(-1,h,w)
    else:
        d["curves"] = surface
    return d


STUDIES = ("Training samples", "Tree depth", "Number of trees", "Seed stability")


def study(cls, name, mode, trees=30, depth=6, n=240, repeats=5, seed=42, noise=.2):
    """Keep the validation set fixed. Only the selected parameter varies along a curve."""
    def generate(count, s):
        if cls:
            return dataset(Settings(dataset=name,samples=count,noise=noise,seed=s))[:2]
        x,y = make_data(RegressionConfig(function=name,samples=count,noise=noise,outliers=0,seed=s))
        return x[:,None],y

    def measure(actual,p):
        return float(np.mean(actual==p)) if cls else float(np.sqrt(np.mean((actual-p)**2)))

    xv,yv = generate(300,seed+10001)
    sizes = [max(20,round(k*n)) for k in (.1,.25,.4,.6,.8,1)]
    values = (sizes,sorted({1,2,3,5,8,12,depth}),sorted({1,5,10,20,40,80,trees}),[seed+i for i in range(repeats)])[mode]
    records, predictions = [], []
    for i in range(repeats):
        s = seed+i
        x,y = generate(n,s)
        order = np.random.default_rng(s+30000).permutation(n)
        entries = []
        for value in (values if mode != 3 else [s]):
            ids = order[:value] if mode==0 else order
            model = forest(cls,s,value if mode==2 else trees,value if mode==1 else depth)
            model.fit(x[ids],y[ids])
            p = model.predict(xv)
            entries.append([measure(y[ids],model.predict(x[ids])),measure(yv,p)])
            if mode==3:
                predictions.append(p)
        records.append(entries)
    scores = np.asarray(records)
    result = dict(values=values, scores=scores[:,0] if mode==3 else scores.mean(0),
                  spread=scores.std(0),x=xv,y=yv)
    if mode==3:
        p = np.asarray(predictions)
        result["predictions"] = p
        if cls:
            result["unstable"] = np.any(p!=p[0],axis=0)
        else:
            truth = FUNCTIONS[name](xv[:,0])
            bias2 = np.mean((p.mean(0)-truth)**2)
            variance = p.var(0).mean()
            result.update(truth=truth,bias2=bias2,variance=variance,noise2=noise**2,
                          expected=bias2+variance+noise**2)
    return result
