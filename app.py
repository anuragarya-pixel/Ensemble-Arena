"""Streamlit entry point for Ensemble Arena."""
import csv
import sys
from base64 import b64encode
from io import StringIO
from pathlib import Path

import numpy as np
import streamlit as st
from sklearn.metrics import confusion_matrix

import visuals as ui
from engine import DATASETS, METRICS, MODELS, RULES, Settings, evaluate, fit

st.set_page_config(page_title="Ensemble Arena", page_icon="📊", layout="wide")
st.html("<style>" + Path("style.css").read_text(encoding="utf-8") + "</style>")


def reset():
    task = st.session_state.task
    saved = {"reg_key","reg_run","last_config","run_data","rf_result","classifier_bag",
             "regressor_bag","boost_cfg","boost_data","csv_result","compare_result","compare_seen"}
    active = {"Random forest classifier":"rf_result","Bagging classifier":"classifier_bag",
              "Bagging regressor":"regressor_bag","Voting classifier":"last_config",
              "Voting regressor":"reg_key"}
    saved.add("saved_controls")
    st.session_state.get("saved_controls", {}).pop(task, None)
    for key in list(st.session_state):
        if key != "task" and (key not in saved or key == active.get(task)):
            del st.session_state[key]


def change_seed():
    st.session_state.seed = (st.session_state.seed + 1) % 10000


def csv_file(headers, rows):
    buffer = StringIO()
    out = csv.writer(buffer)
    out.writerow(headers)
    out.writerows(["N/A" if isinstance(v, (float, np.floating)) and np.isnan(v) else v
                   for v in row] for row in rows)
    return buffer.getvalue()


def download(label, data, filename, mime):
    if sys.platform == "emscripten":
        # Stlite serves static files. The browser host saves these bytes locally.
        payload = b64encode(data.encode("utf-8") if isinstance(data, str) else data).decode()
        st.html(f'<button type="button" class="csv" data-file="{filename}" '
                f'data-mime="{mime}" data-csv="{payload}">{label}</button>')
    else:
        st.download_button(label, data, filename, mime, on_click="ignore")


def settings():
    with st.sidebar:
        data = st.selectbox("Dataset", DATASETS, key="data")
        models = tuple(st.multiselect("Classifiers", MODELS, default=MODELS[:3], key="models"))
        rule = st.radio("Voting method", RULES, horizontal=True, key="rule")
        explanation = ("Each classifier votes for one class. The class with the most votes wins."
                       if rule == RULES[0] else
                       "The class with the highest average predicted probability wins.")
        st.html(f'<div class="hint">{explanation}</div>')
        if data == "Iris":
            n, noise = 150, 0.0
            st.caption("150 flowers · Petal length and width · 3 species")
        else:
            n = st.slider("Samples", 100, 1000, 300, 50, key="n")
            noise = st.slider("Noise", 0., .5, .22, .01, key="noise")
        pct = st.slider("Test set", 10, 40, 25, 5, format="%d%%", key="test")
        with st.expander("Model settings"):
            seed = st.number_input("Random seed", 0, 9999, 42, key="seed")
            c, depth, trees, k = 2., 6, 60, 7
            if set(models) & set(MODELS[:2]):
                c = st.select_slider("C for SVM and logistic regression", [.1, .5, 1., 2., 5., 10.], 2.)
            if set(models) & {MODELS[2], MODELS[4]}:
                depth = st.slider("Maximum tree depth", 1, 15, 6)
            if MODELS[2] in models:
                trees = st.slider("Trees in the forest", 10, 150, 60, 10)
            if MODELS[3] in models:
                k = st.slider("Neighbors", 1, 25, 7, 2)
        with st.expander("Voting weights"):
            st.caption("Larger weights give a model more influence in both voting methods.")
            weights = tuple(st.slider(name, 1, 5, 1, key=f"weight_{name}") for name in models)
        st.button("New random seed", on_click=change_seed, type="primary", width="stretch")
        st.button("Reset defaults", on_click=reset, width="stretch")
        st.caption("Results update automatically when you change a setting.")
    return Settings(data, models, n, noise, pct, seed, depth, k, c, trees), weights, RULES.index(rule)


with st.sidebar:
    st.html("""<div class="brand"><div class="mark">
    <i></i><i></i><i></i></div>Ensemble Arena</div>""")
    task = st.selectbox(
        "Experiment",
        ("Voting classifier", "Voting regressor", "Bagging classifier",
         "Bagging regressor", "Random forest classifier", "Boosting classifier",
         "Boosting regressor", "Stacking classifier", "Stacking regressor",
         "Bias–variance & learning curves", "Model comparison", "Custom dataset"), key="task")
    st.html('<div class="hint">12 experiments · Try stacking or explore learning curves</div>')

# Streamlit removes off-screen widgets. Keep user choices for manually fitted experiments.
prefix = {"Bagging classifier":"bc_", "Bagging regressor":"br_",
          "Random forest classifier":"rf_"}.get(task)
saved_controls = st.session_state.setdefault("saved_controls", {})
if prefix:
    for k,v in saved_controls.get(task, {}).items():
        if k not in st.session_state:
            st.session_state[k] = v


def remember_controls():
    saved_controls[task] = {
        k: v for k,v in st.session_state.items()
        if k.startswith(prefix) and k not in {prefix+s for s in ("run","reset","result","view","tree_index")}
        and not k.startswith("rf_full_")
    }


if task != "Custom dataset":
    st.session_state.pop("csv_result", None)

if task.startswith(("Stacking", "Bias–variance")):
    from playground_app import render
    render(task, download, csv_file)
    st.stop()

if task.startswith("Boosting"):
    from boosting_app import render_boost
    render_boost(task, download, csv_file)
    st.stop()

if task in ("Model comparison","Custom dataset"):
    from benchmark_app import render_compare
    render_compare(task=="Custom dataset", download)
    st.stop()

if task == "Random forest classifier":
    from forest_app import render_forest
    render_forest(reset, csv_file, download)
    remember_controls()
    st.stop()

if task.startswith("Bagging"):
    from bagging_app import render_bagging
    render_bagging(task, reset, csv_file, download)
    remember_controls()
    st.stop()

if task == "Voting regressor":
    from regressor_app import render
    render(reset, change_seed, csv_file, download)
    st.stop()

cfg, weights, mode = settings()
if len(cfg.models) < 2:
    st.info("Choose at least two classifiers in the sidebar to compare voting methods.")
    st.stop()

# Only retain the most recent fitted results per session. No cross-user data.
if st.session_state.get("last_config") != cfg:
    with st.spinner("Training classifiers and mapping the decision regions…"):
        st.session_state.run_data = fit(cfg)
        st.session_state.last_config = cfg

run = st.session_state.run_data
scores, preds, grids, metrics = evaluate(run, weights)
names = RULES + cfg.models
test, y, classes = run["test"], run["y"], run["classes"]
wrong = test[preds[mode, test] != y[test]]
disagree = test[preds[0, test] != preds[1, test]]
correct = len(test) - len(wrong)
st.html(f"""<div class="headline"><div><strong>Voting classifier</strong>
<div class="subline">{cfg.dataset} &nbsp;·&nbsp; {len(run['train'])} training &nbsp;·&nbsp;
{len(test)} test samples</div></div><span class="badge">{names[mode]}</span></div>""")
stats = "".join(f'<div class="stat">{key}<b>{val:.1%}</b></div>'
                for key, val in zip(METRICS, metrics[mode]))
st.html(f'<div class="summary">{stats}</div>')
overview, details, inspector = st.tabs(["Decision boundaries", "Metrics & export", "Inspect votes"])

with overview:
    main, side = st.columns([2.15, 1], gap="medium")
    with main, st.container(border=True, key="panel_main"):
        st.html('<div class="headline"><span class="section">Ensemble boundary</span>'
                + ui.legend(classes) + '</div>')
        view = st.radio("Samples on chart", ["Test set", "All samples", "Errors only"],
                        horizontal=True, label_visibility="collapsed")
        st.html(ui.chart(run, grids[mode], preds[mode], view))
        text = ("No test errors on this split." if view == "Errors only" and not len(wrong)
                else "Background shows the prediction. Dot color shows the true class.")
        if view == "All samples":
            text += " Faint dots are training samples."
        st.html(f'<div class="hint">{text}</div>')
    with side, st.container(border=True, key="panel_scores"):
        st.html('<div class="section">Test accuracy</div>')
        st.html(ui.leaderboard(names, metrics[:, 0], mode))
        delta = (metrics[mode, 0] - metrics[1-mode, 0]) * 100
        comparing = (f'{abs(delta):.1f} percentage points {"above" if delta > 0 else "below"} '
                     f'{RULES[1-mode].lower()}.' if delta else 'Both methods have the same accuracy.')
        diff = f'The methods disagree on {len(disagree)} of {len(test)} predictions.'
        st.html(f'<div class="divided"><div class="section">{correct} of {len(test)} correct</div>'
                f'<div class="hint" style="margin-top:6px">{comparing} {diff}</div></div>')
    st.html('<div class="section">Individual classifiers</div>')
    for start in range(0, len(cfg.models), 3):
        for j, col in enumerate(st.columns(min(3, len(cfg.models)-start))):
            idx = 2 + start + j
            with col, st.container(border=True, key=f"panel_{idx}"):
                st.html(f'<div class="minihead">{names[idx]}<b>{metrics[idx,0]:.1%}</b></div>')
                st.html(ui.chart(run, grids[idx], preds[idx], view, small=True))
    st.caption("Each chart uses the selected sample filter. Errors are specific to each classifier.")

with details:
    with st.container(border=True, key="panel_metrics"):
        st.html('<div class="section">Held-out performance</div>')
        st.html(ui.table(("Classifier", *METRICS),
                         [[name, *(f"{v:.1%}" for v in row)] for name, row in zip(names, metrics)], mode))
        st.caption("Accuracy is the fraction of correct test predictions. Precision, recall and F1 "
                   "are unweighted averages over classes. Undefined values count as zero.")
        download("Download metrics CSV", csv_file(("Classifier", *METRICS),
                           [[name, *row] for name, row in zip(names, metrics)]),
                           "voting_metrics.csv", "text/csv")
    with st.container(border=True, key="panel_matrix"):
        which = st.selectbox("Confusion matrix", ("Selected ensemble", *names))
        idx = mode if which == "Selected ensemble" else names.index(which)
        matrix = confusion_matrix(y[test], preds[idx, test], labels=np.arange(len(classes)))
        st.html(ui.table(["Actual / Predicted", *classes], [[n, *r] for n, r in zip(classes, matrix)]))
        st.caption("Rows are true classes. Columns are predicted classes. Diagonal entries are correct.")
        data = [[i+1, *run["x"][i], classes[y[i]], *(classes[p] for p in preds[:, i])] for i in test]
        download("Download test predictions CSV",
                           csv_file(["Sample", *run["axes"], "Actual", *names], data),
                           "test_predictions.csv", "text/csv")
    st.caption("All classifiers share a stratified split. Repeated tuning on this test set can make "
               "the displayed results optimistic. Try several seeds to check stability.")

with inspector:
    with st.container(border=True, key="panel_vote"):
        st.html('<div class="section">How did the models vote?</div>')
        order = list(dict.fromkeys([*disagree, *wrong, *test]))
        idx = st.selectbox("Test sample", order,
                           format_func=lambda i: f"Sample {i+1}" +
                           (" · methods disagree" if i in disagree else "") +
                           (" · test error" if i in wrong else ""))
        feature_text = " · ".join(f"{a.capitalize()} = {v:.2f}" for a, v in zip(run["axes"], run["x"][idx]))
        st.write(f"**True class**  {classes[y[idx]]}  ·  {feature_text}")
        rows = [[name, weights[j], classes[preds[j+2, idx]],
                 *(f"{v:.2%}" for v in run["prob"][j, idx])] for j, name in enumerate(cfg.models)]
        st.html(ui.table(["Classifier", "Weight", "Vote", *classes], rows))
        st.caption("The final columns show the class probabilities for each model.")
        results = [[rule, classes[preds[j, idx]], *(f"{v:.2%}" for v in scores[j, idx])]
                   for j, rule in enumerate(RULES)]
        st.html(ui.table(["Method", "Prediction", *classes], results, mode))
        st.markdown("**Hard voting** counts the weight behind each label and divides by total weight. "
                    "**Soft voting** averages each class probability using the same weights. "
                    "The largest share wins. An exact tie goes to the first tied class in column order.")
        st.caption("The SVM uses three-fold probability calibration on the training split.")
