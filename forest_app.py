"""Streamlit controls, decision map and tree explorer for the random forest."""
from math import ceil

import numpy as np
import streamlit as st

import visuals as ui
from engine import METRICS
from forest import FEATURE_CHOICES, FOREST_DATASETS, ForestConfig, fit_forest, inspect_tree


def controls(reset):
    with st.sidebar:
        data = st.selectbox("Dataset", FOREST_DATASETS, key="rf_data")
        count = st.number_input("Number of estimators", 1, 500, 100, key="rf_trees",
                                help="The number of decision trees in the forest.")
        mode = st.selectbox("Max features", FEATURE_CHOICES, key="rf_mode",
                            help="The number of candidate features considered at each split.")
        if mode == "Manual":
            features = st.number_input("Features per split", 1, 2, 2, key="rf_features")
        else:
            features = {"Square root": "sqrt", "Log2": "log2", "All features": None}[mode]
            st.caption("Both features are candidates at each split." if features is None
                       else "With two inputs, this rule starts with one candidate per split.")
        bootstrap = st.checkbox("Bootstrap", True, key="rf_bootstrap",
                                help="Sample training rows with replacement for each tree.")
        sampling = st.container()
        with st.expander("Data & tree settings"):
            if data == "Iris":
                n, noise = 150, 0.
                st.caption("Iris uses petal length and width from 150 flowers.")
            else:
                n = st.slider("Samples", 100, 1000, 500, 50, key="rf_n")
                noise = st.slider("Noise", 0., .5, .18, .01, key="rf_noise")
            pct = st.slider("Test set", 10, 40, 25, 5, format="%d%%", key="rf_pct")
            seed = st.number_input("Random seed", 0, 9999, 42, key="rf_seed")
            depth = st.slider("Maximum depth (0 = unlimited)", 0, 30, 0, key="rf_depth") or None
            leaf = st.slider("Minimum samples per leaf", 1, 20, 1, key="rf_leaf")
            criterion = st.selectbox("Split criterion", ["gini", "entropy", "log_loss"],
                                     key="rf_criterion")
        total = n - ceil(n*(pct/100))
        with sampling:
            if bootstrap:
                draws = st.slider("Max samples", 1, total, min(total, 170), key="rf_draws",
                                  help="Number of training draws for each tree, including repeats.")
            else:
                draws = None
                st.slider("Max samples", 1, total, total, disabled=True, key=f"rf_full_{total}")
                st.caption(f"Bootstrap is off. Each tree uses all {total} training rows.")
        submit = st.button("Run algorithm", type="primary", key="rf_run", width="stretch")
        st.button("Reset defaults", on_click=reset, key="rf_reset", width="stretch")
    return ForestConfig(data, n, noise, pct, seed, count, features, bootstrap,
                        draws, depth, leaf, criterion), submit


def map_view(run, cfg):
    main, side = st.columns([2.2, 1], gap="medium")
    with main, st.container(border=True, key="panel_rf_map"):
        st.html('<div class="headline"><span class="section">Decision boundary</span>'
                + ui.legend(run["classes"]) + '</div>')
        view = st.radio("Points on chart", ["All samples", "Test set", "Errors only"],
                        horizontal=True, label_visibility="collapsed", key="rf_view")
        st.html(ui.chart(run, run["grid"], run["predictions"], view))
        st.html('<div class="hint">The background shows the predicted class. Dots show true '
                'classes. Faint dots are training samples and rings mark test errors.</div>')
    with side, st.container(border=True, key="panel_rf_summary"):
        total = len(run["test"])
        correct = int(np.trace(run["matrix"]))
        st.html(f'<div class="section">Test predictions</div><div class="subline">'
                f'{correct} correct out of {total}</div>')
        st.html('<div class="section divided">Feature importance</div>')
        bars = []
        for name, value in zip(run["axes"], run["importance"]):
            bars.append(f'<div class="rowline"><span>{name.capitalize()}</span><b>{value:.1%}</b></div>'
                        f'<div class="track"><div style="width:{value:.4%};background:#5745d7"></div></div>')
        st.html("".join(bars))
        st.html('<div class="hint">Each bar shows the feature’s share of the total reduction '
                'in impurity across the forest.</div>')
        m = run["model"].estimators_[0].max_features_
        sampling = (f"{cfg.max_samples} draws with replacement" if cfg.bootstrap
                    else f"All {len(run['train'])} training rows")
        st.html(f'<div class="section divided">Tree settings</div><div class="subline">'
                f'{sampling} per tree</div><div class="hint">{m} of 2 candidate features per split'
                f' · {cfg.criterion}</div>')
        if not cfg.bootstrap and m == 2:
            st.caption("Full data and both features can produce very similar trees.")


def tree_view(run, cfg):
    with st.container(border=True, key="panel_rf_inspect"):
        st.html('<div class="section">One tree versus the forest</div>')
        number = st.number_input("Tree number", 1, cfg.trees, 1, key="rf_tree_index")
        tree = inspect_tree(run, number-1)
        st.caption(f"Tree {number} used {tree['unique_rows']} distinct training rows. "
                   f"It has {tree['leaves']} leaves and a depth of {tree['depth']}.")
        st.html(ui.legend(run["classes"]))
        left, right = st.columns(2)
        with left:
            st.html(f'<div class="minihead">Tree {number}<b>{tree["accuracy"]:.1%}</b></div>')
            st.html(ui.chart(run, tree["grid"], tree["predictions"]))
        with right:
            st.html(f'<div class="minihead">Forest<b>{run["scores"][0]:.1%}</b></div>')
            st.html(ui.chart(run, run["grid"], run["predictions"]))
        st.caption("Both charts show the same test samples. The forest averages class probabilities "
                   "across its trees and selects the class with the highest average.")


def export(run, csv_file, download):
    names = run["classes"]
    with st.container(border=True, key="panel_rf_matrix"):
        st.html('<div class="section">Confusion matrix</div>')
        st.html(ui.table(["Actual / Predicted", *names],
                         [[name, *row] for name, row in zip(names, run["matrix"])]))
        st.caption("Rows show true classes. Columns show predicted classes. Precision, recall and "
                   "F1 are macro averages. Undefined terms count as zero.")
        headers = ["Sample", *run["axes"], "Actual", "Prediction", *[f"P({name})" for name in names]]
        rows = [[i+1, *run["x"][i], names[run["y"][i]], names[run["predictions"][i]],
                 *run["probabilities"][i]] for i in run["test"]]
        download("Download test predictions CSV", csv_file(headers, rows),
                 "forest_predictions.csv", "text/csv")
        download("Download metrics CSV", csv_file(METRICS, [run["scores"]]),
                 "forest_metrics.csv", "text/csv")


def render_forest(reset, csv_file, download):
    settings, submitted = controls(reset)
    if submitted or "rf_result" not in st.session_state:
        with st.spinner(f"Training {settings.trees} trees and mapping the boundary…"):
            st.session_state.rf_result = settings, fit_forest(settings)
    cfg, run = st.session_state.rf_result
    if cfg != settings:
        st.info("Select Run algorithm to apply your changes. Results below show the previous run.")
    st.html(f"""<div class="headline"><div><strong>Random forest classifier</strong>
    <div class="subline">{cfg.data} · {len(run['train'])} training · {len(run['test'])} test samples
    </div></div><span class="badge">{cfg.trees} {"tree" if cfg.trees == 1 else "trees"}</span></div>""")
    cards = "".join(f'<div class="stat">{label}<b>{value:.1%}</b></div>'
                    for label, value in zip(METRICS, run["scores"]))
    st.html(f'<div class="summary">{cards}</div>')
    view, trees, scores = st.tabs(["Decision boundary", "Inspect trees", "Metrics & export"])
    with view:
        map_view(run, cfg)
    with trees:
        tree_view(run, cfg)
    with scores:
        export(run, csv_file, download)
