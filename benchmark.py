"""Shared, fold-safe evaluation for built-in data and user-provided CSVs."""
import csv
from io import BytesIO, StringIO
import json
import platform
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (BaggingClassifier, BaggingRegressor, RandomForestClassifier,
                              RandomForestRegressor, VotingClassifier, VotingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from boosting import BOOSTERS, BROWSER, Boost, booster, sample

MODELS = ("Decision tree", "Random forest", "Gradient Boosting", "Bagging", "Voting",
          "AdaBoost") + (() if BROWSER else BOOSTERS[2:])
LIMIT = 5000 if BROWSER else 50000
MAX_BYTES = (2 if BROWSER else 10)*1024**2
MAX_FEATURES = 25 if BROWSER else 60


def infer_columns(frame, text_columns=()):
    """Keep code-like columns lossless and convert ordinary numeric measurements."""
    df = frame.copy()
    for name in df:
        if name in text_columns:
            continue
        values = df[name].dropna().unique()
        if not len(values):
            continue
        # An explicit leading zero or two spellings of the same number signal codes.
        if any(v != v.strip() or v.lstrip("+-").startswith("0") and
               v.lstrip("+-")[1:2].isdigit() for v in values):
            continue
        converted = pd.to_numeric(pd.Series(values), errors="coerce")
        if not np.isfinite(converted).all() or converted.nunique() != len(values):
            continue
        df[name] = pd.to_numeric(df[name],errors="raise")
    return df


def read_csv(raw, *, missing=(), infer=True):
    """Read text first. Only blank fields and user-selected markers are missing."""
    if not raw or len(raw)>MAX_BYTES:
        raise ValueError(f"Choose a nonempty CSV of at most {MAX_BYTES//1024**2} MB.")
    try:
        text = raw.decode("utf-8-sig")
        if "\x00" in text:
            raise ValueError("Use a UTF-8 CSV without null bytes.")
        rows = csv.reader(StringIO(text), strict=True)
        headers = [h.strip() for h in next(rows, [])]
        if not 2 <= len(headers) <= 120 or not all(headers) or len(set(headers)) != len(headers):
            raise ValueError("Provide 2–120 unique, nonempty column names separated by commas.")
        count = 0
        for row in rows:
            if not row:
                continue
            count += 1
            if len(row) != len(headers):
                raise ValueError(f"Check the number of fields on CSV line {rows.line_num}.")
            if count > LIMIT:
                raise ValueError(f"Choose a CSV with at most {LIMIT:,} data rows.")
        df = pd.read_csv(StringIO(text), names=headers, header=0, low_memory=False,
                         dtype=object, na_filter=False, keep_default_na=False)
    except (UnicodeError, csv.Error, pd.errors.ParserError) as e:
        raise ValueError("Check the CSV encoding, quotes and commas. Use UTF-8 with a header.") from e
    if not len(df):
        raise ValueError("The file has no data rows.")
    for name in df:
        blank = df[name].str.strip().eq("")
        df.loc[blank | df[name].isin(missing), name] = np.nan
    return infer_columns(df) if infer else df


def demo(cls):
    rng = np.random.default_rng(7)
    n = 320
    tenure = rng.integers(1, 60, n)
    plan = rng.choice(["Basic", "Plus", "Pro"], n)
    tickets = rng.poisson(1.5, n)
    bill = np.round(22 + 18*(plan=="Plus") + 36*(plan=="Pro") + rng.normal(0, 4, n), 2)
    df = pd.DataFrame(dict(tenure_months=tenure, plan=plan, support_tickets=tickets, monthly_bill=bill))
    if cls:
        df["churn"] = np.where(1.2*tickets - .06*tenure + .5*(plan=="Basic") + rng.normal(size=n)>1.3, "Yes", "No")
    else:
        df["next_bill"] = np.round(bill + 2*tickets - .05*tenure + rng.normal(0, 3, n), 2)
    df.loc[::13, "plan"] = np.nan
    df.loc[::17, "monthly_bill"] = np.nan
    return df


def builtin(cls, name):
    run = sample(cls, name)
    df = pd.DataFrame(run["x"], columns=run.get("axes", ["x"]))
    df["target"] = np.array(run["classes"])[run["y"]] if cls else run["y"]
    return df


def prepare(df, target, features, cls, folds):
    if not features or target in features or len(features)>MAX_FEATURES:
        raise ValueError(f"Choose between 1 and {MAX_FEATURES} input columns, excluding the target.")
    valid = df[target].notna()
    x = df.loc[valid, list(features)].copy()
    raw = df.loc[valid,target]
    if len(x)<20:
        raise ValueError("At least 20 rows with a known target are needed.")
    if x.isna().all().any():
        raise ValueError("Remove empty features before training.")
    encoder = None
    if cls:
        if not 2 <= raw.nunique() <= 30:
            raise ValueError("Classification needs 2–30 distinct target values. For continuous targets select Regression.")
        if raw.value_counts().min() < 2:
            raise ValueError("Each class needs at least two examples and enough rows for validation.")
        encoder = LabelEncoder()
        y = encoder.fit_transform(raw)
    else:
        y = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(y).all() or np.ptp(y)==0:
            raise ValueError("Regression needs a varying numeric target. Check nonnumeric values or switch tasks.")
    nums = x.select_dtypes(include="number").columns.tolist()
    cats = [k for k in features if k not in nums]
    for col in cats:
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    width = len(nums) + sum(max(1, x[col].nunique()) for col in cats)
    if width > 400 or width*len(x) > (1_000_000 if BROWSER else 8_000_000):
        raise ValueError("Too many encoded features. Exclude IDs, free text or categories with many unique values.")
    if cls and int(np.ceil(len(y)*.25)) < len(encoder.classes_):
        raise ValueError("More rows are needed for a stratified test split.")
    train, test = train_test_split(np.arange(len(y)), random_state=42, test_size=.25,
                                   stratify=y if cls else None)
    if cls and (np.bincount(y[train]).min()<folds or len(np.unique(y[test]))!=len(encoder.classes_)):
        raise ValueError("Every class must appear in the test set and in every training fold. Reduce folds or add data.")
    splitter = (StratifiedKFold if cls else KFold)(n_splits=folds, shuffle=True, random_state=42)
    splits = list(splitter.split(x.iloc[train], y[train]))
    return x, y, encoder, train, test, splits, nums, cats


def preprocessing(nums, cats, strategy):
    numeric = Pipeline([("fill",SimpleImputer(strategy=strategy,keep_empty_features=True)),
                        ("scale", StandardScaler())])
    category = Pipeline([("fill",SimpleImputer(strategy="most_frequent",keep_empty_features=True)),
                         ("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))])
    return ColumnTransformer([("numeric",numeric,nums), ("categorical",category,cats)])


def algorithm(name, cls):
    def tree(depth):
        return (DecisionTreeClassifier if cls else DecisionTreeRegressor)(random_state=42,max_depth=depth)
    def forest():
        return (RandomForestClassifier if cls else RandomForestRegressor)(
            n_estimators=40,random_state=42,n_jobs=1)
    if name=="Decision tree":
        return tree(6), "max_depth", [3, 6, None]
    if name=="Random forest":
        return forest(), "max_depth", [4, None]
    if name=="Bagging":
        bag = BaggingClassifier if cls else BaggingRegressor
        return bag(n_estimators=25,random_state=42,n_jobs=1), "max_samples", [.65, 1.]
    if name=="Voting":
        linear = LogisticRegression(max_iter=500) if cls else Ridge()
        members = [("linear",linear), ("tree",tree(4)), ("forest",forest())]
        if cls:
            return VotingClassifier(members,voting="soft",n_jobs=1), "voting", ["soft","hard"]
        return VotingRegressor(members,n_jobs=1), "weights", [None, [1,1,2]]
    return booster(Boost(cls,name,"",depth=1 if name=="AdaBoost" else 3)), "learning_rate", [.05,.2]


def evaluate(df, target, features, cls, models, folds=3, tune=False, strategy="median", source="CSV"):
    if not models:
        raise ValueError("Select at least one algorithm.")
    x,y,encoder,train,test,splits,nums,cats = prepare(df,target,features,cls,folds)
    score = "accuracy" if cls else "neg_root_mean_squared_error"
    report, fitted, failed = [], {}, {}
    decode = lambda a: encoder.inverse_transform(a.astype(int)) if cls else a
    predictions = pd.DataFrame({"Data row": x.index[test].to_numpy()+1, "Actual":decode(y[test])})
    for name in models:
        try:
            model, param, values = algorithm(name, cls)
            pipe = Pipeline([("preprocess",preprocessing(nums,cats,strategy)), ("model",model)])
            grid = {"model__"+param:values} if tune else {}
            search = GridSearchCV(pipe,grid,cv=splits,n_jobs=1,scoring=score,return_train_score=True,
                                  refit=True,error_score="raise")
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore",message="X does not have valid feature names.*")
                search.fit(x.iloc[train],y[train])
                best = search.best_estimator_
                pred = np.asarray(best.predict(x.iloc[test])).ravel()
            train_score = search.cv_results_["mean_train_score"][search.best_index_]
            val_score = search.best_score_
            gap = train_score-val_score
            warning = gap > (.1 if cls else .25*abs(val_score))
            row = {"Algorithm":name,"CV train":abs(train_score),"CV validation":abs(val_score),
                   "CV std":search.cv_results_["std_test_score"][search.best_index_],
                   "Train time (s)":search.refit_time_, "Large gap":"Yes" if warning else "No",
                   "Folds":folds, "Train rows":len(train),"Test rows":len(test),"Seed":42,
                   "Selection metric":"Accuracy" if cls else "RMSE", "Tuned":tune,
                   "Setting":param+"="+str(best.named_steps["model"].get_params()[param]),
                   "Numeric imputation":strategy, "Dataset":source, "Target":target,
                   "Features":json.dumps(list(features),ensure_ascii=False)}
            if cls:
                row.update({"Accuracy":accuracy_score(y[test],pred),
                            "Macro F1":f1_score(y[test],pred,average="macro",zero_division=0)})
            else:
                row.update({"R²":r2_score(y[test],pred) if np.ptp(y[test]) else np.nan,
                            "MAE":mean_absolute_error(y[test],pred),"RMSE":root_mean_squared_error(y[test],pred)})
            predictions[name] = decode(pred)
            report.append(row)
            fitted[name] = best
        except Exception as exc:
            # One unavailable native backend should not suppress other valid models.
            failed[name] = f"{type(exc).__name__} — {exc}"
    return dict(report=pd.DataFrame(report), predictions=predictions, fitted=fitted, failed=failed,
                encoder=encoder, x_test=x.iloc[test], y_test=y[test], scoring=score,
                target=target, features=list(features), numeric=nums, categorical=cats, importance={})


def importance(run, name):
    if name not in run["importance"]:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
            result = permutation_importance(run["fitted"][name], run["x_test"], run["y_test"],
                scoring=run["scoring"], n_repeats=3, random_state=42, n_jobs=1)
        run["importance"][name] = pd.Series(result.importances_mean,index=run["features"]).sort_values(ascending=False)
    return run["importance"][name]


def export_model(run, name):
    buf = BytesIO()
    joblib.dump(dict(pipeline=run["fitted"][name],label_encoder=run["encoder"],
                     target=run["target"],features=run["features"],numeric=run["numeric"],
                     categorical=run["categorical"],algorithm=name,python=platform.python_version(),
                     sklearn=sklearn.__version__),buf,compress=3)
    return buf.getvalue()


def csv_text(frame):
    def safe(v):
        if isinstance(v,str) and v.lstrip().startswith(("=", "+", "-", "@")):
            return "'"+v
        return v
    return frame.map(safe).to_csv(index=False)
