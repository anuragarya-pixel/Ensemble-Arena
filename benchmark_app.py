"""One compact comparison screen shared by built-in datasets and CSVs."""
from hashlib import sha256
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

import benchmark as bench
from boosting import BROWSER
from engine import DATASETS
from regression import FUNCTIONS
import visuals as ui


def esc(value):
    return escape(str(value))


def bars(series, signed=False):
    scale = max(float(series.abs().max()), 1e-10)
    rows = []
    for label, value in series.items():
        color = "#5945d6" if value >= 0 else "#d44838"
        number = f"{value:+.4g}" if signed else f"{value:,}"
        rows.append(f'<div class="rowline"><span>{esc(label)}</span><b>{number}</b></div>'
                    f'<div class="track"><div style="background:{color};width:{abs(value)/scale:.2%}"></div></div>')
    return "".join(rows)


def heatmap(frame):
    corr = frame.corr()
    headers = [esc(v) for v in corr.columns]
    rows = []
    for name, values in corr.iterrows():
        cells = []
        for v in values:
            color = "81,64,206" if v >= 0 else "236,104,60"
            cells.append("—" if pd.isna(v) else
                f'<span class="corr" style="background:rgba({color},{abs(v)*.76:.3f});'
                f'color:{"white" if v > .7 else "#18243a"}">{v:.2f}</span>')
        rows.append([esc(name), *cells])
    return ui.table(["Pearson r", *headers], rows)


def explore(df, target, features, cls):
    left, right = st.columns([1, 1.5])
    with left:
        st.html('<div class="section">'+("Class distribution" if cls else "Target distribution")+'</div>')
        raw = df[target].dropna()
        if cls:
            dist = raw.value_counts().head(12)
            if raw.nunique()>12:
                st.caption("Showing the 12 most frequent classes.")
        else:
            values = pd.to_numeric(raw,errors="coerce").dropna()
            values = values[np.isfinite(values)]
            dist = None
            if len(values):
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        dist = pd.cut(values, bins=8, precision=2).value_counts(sort=False)
                except (ValueError, OverflowError, FloatingPointError):
                    st.caption("Some bin edges coincide. Showing the most frequent values instead.")
                    dist = raw.value_counts().head(8)
        if dist is not None and len(dist):
            st.html(bars(dist))
        else:
            st.caption("No usable target values.")
    with right:
        st.html('<div class="section">Column profile</div>')
        data = df[[target,*features]]
        rows = [[esc(k), "Numeric" if pd.api.types.is_numeric_dtype(data[k]) else "Categorical",
                 int(data[k].isna().sum()),data[k].nunique()] for k in data]
        st.html('<div style="max-height:330px;overflow:auto">'+ui.table(
            ("Column","Type","Missing","Unique"),rows)+'</div>')
    st.html('<div class="section">Correlation heatmap</div>')
    numeric = data.select_dtypes(include="number")
    if numeric.shape[1] >= 2:
        names = list(numeric)
        if len(names)>10:
            names = st.multiselect("Columns to display", names, default=names[:8], max_selections=10)
        if len(names)>=2:
            st.html(heatmap(numeric[names]))
        st.caption("Purple indicates positive correlation and orange indicates negative correlation. "
                   "Missing pairs are omitted. A dash means the correlation is undefined.")
    else:
        st.caption("Select at least two numeric columns to calculate correlations.")
    st.caption("First five rows of the selected columns")
    st.html(ui.table([esc(k) for k in data],
                     [[esc(v) if pd.notna(v) else "—" for v in row] for row in data.head().to_numpy()]))


def leaderboard(result, cls, download, custom):
    for model, error in result["failed"].items():
        st.warning(f"{model} could not finish.")
        st.text(error[:350])
    report = result["report"]
    if report.empty:
        return
    tests = ["Accuracy","Macro F1"] if cls else ["RMSE","MAE","R²"]
    metric = "accuracy" if cls else "RMSE"
    with st.container(border=True, key="panel_board"):
        left, right = st.columns([2,1],vertical_alignment="center")
        left.html('<div class="section">Leaderboard</div>'
                  f'<div class="hint">Cross-validation uses {metric}. Test scores use the same held-out rows.</div>')
        order = right.selectbox("Sort by", ["CV validation", *tests, "Train time (s)"])
        asc = order in ("Train time (s)", "RMSE","MAE") or (order=="CV validation" and not cls)
        ranked = report.sort_values(order, ascending=asc, kind="stable")
        fields = ["Algorithm","CV train","CV validation",*tests,"Train time (s)","Large gap"]
        def fmt(key, value):
            if isinstance(value,str):
                return esc(value)
            if pd.isna(value):
                return "N/A"
            if cls and key!="Train time (s)":
                return f"{value:.1%}"
            return f"{value:.4f}" if key=="Train time (s)" else f"{value:.3f}"
        rows = [[fmt(k,r[k]) for k in fields] for _,r in ranked.iterrows()]
        st.html(ui.table(fields,rows,0))
        st.caption("A large gap flags possible overfitting when " +
            ("training accuracy exceeds validation accuracy by over 10 percentage points." if cls else
             "training RMSE is more than 25% below validation RMSE.") +
            " Time measures the final fit, excluding cross-validation.")
        if ranked["Tuned"].iloc[0]:
            st.caption("Selected by cross-validation • " + " · ".join(
                f"{row['Algorithm']} ({row['Setting']})" for _,row in ranked.iterrows()))
        a, b = st.columns(2)
        with a:
            download("Download report CSV", bench.csv_text(ranked), "ensemble_arena_report.csv", "text/csv")
        with b:
            download("Download predictions CSV", bench.csv_text(result["predictions"]), "test_predictions.csv", "text/csv")
    with st.expander("Feature importance & trained model", expanded=custom):
        name = st.selectbox("Inspect model", ranked["Algorithm"].tolist())
        st.caption("Each importance is the mean " + ("drop in accuracy" if cls else "increase in RMSE") +
                   " after shuffling one test feature three times. Negative values can occur by chance.")
        if st.button("Calculate feature importance") or name in result["importance"]:
            with st.spinner("Shuffling test features…"):
                values = bench.importance(result,name)
            st.html(bars(values,True))
        st.divider()
        st.caption("The download includes preprocessing, fitted model, feature order and target labels. "
                   "Load only your own trusted files in a matching Python environment.")
        download("Download trained model", bench.export_model(result,name),
                 name.lower().replace(" ","_")+".joblib","application/octet-stream")


def render_compare(custom, download):
    title = "Custom dataset" if custom else "Model comparison"
    prefix = "csv" if custom else "compare"
    key = prefix+"_result"
    with st.sidebar:
        cls = st.radio("Task", ("Classification","Regression"), key=prefix+"_kind")=="Classification"
        if custom:
            upload = st.file_uploader(f"Upload CSV · up to {bench.MAX_BYTES//1024**2} MB", type=["csv"], key="uploaded_csv",
                                      max_upload_size=bench.MAX_BYTES//1024**2)
            markers, categorical = (), ()
            if upload is None:
                df = bench.demo(cls)
                source = "Sample churn" if cls else "Sample billing"
                token = source
                st.caption("Using synthetic customer data. Upload a UTF-8 CSV with a header to replace it.")
                download("Get sample CSV", bench.csv_text(df), "sample.csv","text/csv")
            else:
                raw = upload.getvalue()
                source = "Uploaded CSV"
                token = sha256(raw).hexdigest()
                try:
                    df = bench.read_csv(raw, infer=False)
                except ValueError as exc:
                    st.error(str(exc))
                    st.session_state.pop(key,None)
                    return
            target = st.selectbox("Target column",list(df),index=len(df.columns)-1,key="target_"+token)
            options = [c for c in df if c!=target]
            if upload is not None:
                with st.expander("CSV settings"):
                    st.caption("Blank cells count as missing. NA, NULL and other text are kept as written.")
                    extra = st.text_input("Additional missing values (comma-separated)",key="missing_"+token,
                                          help="Optional. Matches exact, case-sensitive values across the file.")
                    markers = tuple(dict.fromkeys(v.strip() for v in extra.split(",") if v.strip()))
                    categorical = tuple(st.multiselect("Always treat as categories",options,
                                        key="cats_"+token+"_"+str(list(df).index(target)),
                                        help="Select numeric codes such as region or product type."))
                if markers:
                    df = df.mask(df.isin(markers))
                df = bench.infer_columns(df, (*categorical,target) if cls else categorical)
                if cls:
                    st.caption(f"{df[target].nunique()} distinct target labels · {df[target].isna().sum()} missing")
            features = st.multiselect("Input features",options,default=options[:bench.MAX_FEATURES],
                key="features_"+token+str(list(df).index(target)), max_selections=bench.MAX_FEATURES)
            st.caption("Exclude IDs and any fields that reveal the outcome.")
        else:
            source = st.selectbox("Dataset", DATASETS if cls else tuple(FUNCTIONS))
            df = bench.builtin(cls,source)
            target, features, token = "target",list(df.columns[:-1]),source
        models = st.multiselect("Algorithms",bench.MODELS,default=bench.MODELS[:3],key=prefix+"_models")
        with st.expander("Optional settings"):
            folds = st.select_slider("Cross-validation folds", [2,3,4,5], 3)
            tune = st.checkbox("Quick tuning",help="Compare two or three settings per model using GridSearchCV.")
            strategy = st.selectbox("Fill missing numbers", ("median","mean")) if custom else "median"
            if custom:
                st.caption("Missing categories use the most frequent value. Categories are one-hot encoded. "
                           "All transformations are fitted separately inside each training fold.")
            st.caption("Random split · 25% held out · seed 42")
        run = st.button("Train & compare" if custom else "Run comparison",type="primary",
                        width="stretch",key=prefix+"_run")
        if BROWSER:
            st.caption("Run the Python project to include XGBoost, LightGBM and CatBoost in comparisons.")
    used = int(df[target].notna().sum())
    ntest = int(np.ceil(used*.25))
    st.html(f'<div class="headline"><div><strong>{title}</strong><div class="subline">{source} · '
            f'{used-ntest:,} training · {ntest:,} test · {len(features)} inputs</div></div>'
            f'<span class="badge">{folds}-fold CV{" · tuned" if tune else ""}</span></div>')
    if used < len(df):
        st.info(f"{len(df)-used:,} rows with missing targets are excluded from training and scoring.")
    config = token, target, tuple(features), cls, tuple(models), folds, tune, strategy
    if custom:
        config += (markers, categorical)
    previous = st.session_state.get(key)
    if previous and previous[0]!=config:
        st.session_state.pop(key,None)
        previous = None
    if custom:
        with st.expander("Explore data", expanded=not (run or previous)):
            explore(df,target,features,cls)
    if not models or not features:
        st.info("Select at least one input and one algorithm.")
        return
    if run or (not custom and previous is None and "compare_seen" not in st.session_state):
        with st.spinner(f"Comparing {len(models)} models on identical folds…"):
            try:
                result = bench.evaluate(df,target,features,cls,models,folds,tune,strategy,source)
            except ValueError as exc:
                st.error(str(exc))
                return
        previous = st.session_state[key] = (config,result)
        if not custom:
            st.session_state.compare_seen = True
    if previous:
        leaderboard(previous[1],cls,download,custom)
    else:
        st.info("Choose your target and features, then select Train & compare." if custom else
                "Select Run comparison to evaluate the current settings.")
