"""Streamlit controls and side-by-side comparisons for both bagging experiments."""
import math

import numpy as np
import streamlit as st

import visuals as ui
from bagging import BASES, CLASS_DATA, REG_BASES, REG_DATA, BagConfig, fit_bag
from engine import METRICS
from regression import MEASURES


def controls(classification, reset):
    prefix = "bc" if classification else "br"
    with st.sidebar:
        dataset = st.selectbox("Dataset", CLASS_DATA if classification else REG_DATA,
                               key=prefix+"_data")
        base = st.selectbox("Base estimator", BASES if classification else REG_BASES,
                            key=prefix+"_base")
        n_est = st.number_input("Number of estimators", 1, 500, 50, key=prefix+"_estimators")
        iris = dataset == "Iris"
        # Read the current data settings before drawing controls to keep max_samples valid.
        settings = st.container()
        with st.expander("Data & model settings"):
            if iris:
                n, noise = 150, 0.
                st.caption("Iris uses 150 flowers and two petal measurements.")
            else:
                n = st.slider("Samples", 100, 1000, 500 if classification else 200,
                              50, key=prefix+"_n")
                noise = st.slider("Noise", 0., .5, .29 if classification else .08,
                                  .01, key=prefix+"_noise")
            pct = st.slider("Test set", 10, 40, 25, 5, format="%d%%", key=prefix+"_pct")
            seed = st.number_input("Random seed", 0, 9999, 42, key=prefix+"_seed")
            depth, neighbors = None, 5
            if base in BASES[:2]:
                depth = st.slider("Maximum depth (0 = unlimited)", 0, 25, 0,
                                  key=prefix+"_depth") or None
            if base == BASES[2]:
                neighbors = st.slider("Neighbors", 1, 15, 5, 2, key=prefix+"_neighbors")
        total = n - math.ceil(n*(pct/100))
        with settings:
            minimum = neighbors if base == BASES[2] else 1
            size = st.slider("Max samples", minimum, total, min(50 if classification else 75, total),
                             key=prefix+"_size", help="Training rows drawn for each estimator.")
            boot = st.checkbox("Bootstrap samples", True, key=prefix+"_boot",
                                help="Draw training rows with replacement. A row can appear more than once.")
            features, bootf = 1, False
            if classification:
                features = st.slider("Max features", 1, 2, 2, key=prefix+"_features")
                bootf = st.checkbox("Bootstrap features", False, key=prefix+"_bootf",
                                    help="Draw feature columns with replacement.")
        submit = st.button("Run algorithm", type="primary", width="stretch", key=prefix+"_run")
        st.button("Reset defaults", on_click=reset, width="stretch", key=prefix+"_reset")
        if n_est > 150:
            st.caption("Large ensembles may take longer to fit, especially with nearest neighbors.")
    return BagConfig(classification, dataset, base, n, noise, pct, seed, n_est, size,
                     boot, features, bootf, depth, neighbors), submit


def compare(task, cfg, run):
    cls = cfg.classification
    if cls:
        st.html(ui.legend(run["classes"]))
        view = st.radio("Samples on both charts", ["All samples", "Test set", "Errors only"],
                        horizontal=True, label_visibility="collapsed", key="bc_view")
    else:
        st.html("""<div class="legend"><span><i class="train-dot"></i>Train</span>
           <span><i class="test-dot"></i>Test</span></div>""")
        truth = st.checkbox("Show the true function", key="br_signal")
    for j, col in enumerate(st.columns(2, gap="medium")):
        title = (cfg.base, task)[j]
        value = run["metrics"][j, 0]
        stat = f"Accuracy {value:.1%}" if cls else f"R² {ui.display_metric(value)}"
        with col, st.container(border=True, key=f"panel_bag_{j}"):
            st.html(f'<div class="minihead">{title}<b>{stat}</b></div>')
            if cls:
                st.html(ui.chart(run, run["grids"][j], run["predictions"][j], view))
            else:
                st.html(ui.regression_chart(run, [0], members=False, truth=truth, focus=j,
                                            line_color=("#d44838", "#254ada")[j], label_text=title))
    if cls:
        st.caption("Background shows the prediction. Dot color shows the true class. "
                   "Rings mark test errors. Faint dots are training samples.")
    else:
        st.caption("Red shows the single model. Blue shows the mean of all bagged predictions."
                   + (" The dashed line is the original function." if truth else ""))
    if not cfg.bootstrap and cfg.max_samples == len(run["train"]) and \
            cfg.max_features == len(run["axes"]) and not cfg.bootstrap_features:
        st.info("Every estimator gets all rows and features. Deterministic models may give "
                "identical predictions. Enable bootstrapping or reduce Max samples to compare.")


def export(task, cfg, run, csv_file, download):
    cls = cfg.classification
    columns = METRICS if cls else MEASURES
    names = [cfg.base, task]
    fmt = ".2%" if cls else ".4f"
    with st.container(border=True, key="panel_bag_metrics"):
        st.html('<div class="section">Held-out scores</div>')
        rows = [[name, *(ui.display_metric(v, fmt) for v in values)]
                for name, values in zip(names, run["metrics"])]
        st.html(ui.table(["Model", *columns], rows, 1))
        st.caption("Precision, recall and F1 are macro averages. Undefined terms count as zero."
                   if cls else "Higher R² and lower errors are better. R² can be negative.")
        name = task.lower().replace(" ", "_")
        download("Download metrics CSV", csv_file(["Model", *columns],
                 [[m, *scores] for m, scores in zip(names, run["metrics"])]),
                 name+"_metrics.csv", "text/csv")
        labels = run["classes"]
        records = []
        for i in run["test"]:
            values = [run["y"][i], *run["predictions"][:, i]]
            if cls:
                values = [labels[int(v)] for v in values]
            records.append([i+1, *np.atleast_1d(run["x"][i]), *values])
        download("Download test predictions CSV",
                 csv_file(["Sample", *run["axes"], "Actual", *names], records),
                 name+"_predictions.csv", "text/csv")


def inspect(cfg, run):
    with st.container(border=True, key="panel_bag_sampling"):
        st.html('<div class="section">Inside one estimator</div>')
        member = st.number_input("Estimator number", 1, cfg.estimators, 1, key="bag_member")
        j = int(member)-1
        ids, counts = np.unique(run["draws"][j], return_counts=True)
        features = ", ".join(run["axes"][k] for k in run["features"][j])
        st.write(f"**{len(ids)} distinct training rows** from {cfg.max_samples} draws. "
                 f"{len(run['train'])-len(ids)} training rows were left out.")
        st.write(f"**Selected features**　{features}")
        order = np.argsort(-counts, kind="stable")[:12]
        rows = []
        for pos in order:
            idx = ids[pos]
            target = run["classes"][int(run["y"][idx])] if cfg.classification else f'{run["y"][idx]:.3f}'
            rows.append([idx+1, counts[pos], target])
        st.html(ui.table(["Sample ID", "Times drawn", "Target"], rows))
        st.caption("Up to 12 sampled rows, starting with the most frequently drawn. "
                   "All test rows are excluded from sampling.")


def render_bagging(task, reset, csv_file, download):
    cls = task == "Bagging classifier"
    cfg, submit = controls(cls, reset)
    key = "classifier_bag" if cls else "regressor_bag"
    previous = st.session_state.get(key)
    if previous is None or submit:
        with st.spinner(f"Fitting {cfg.estimators} estimators…"):
            previous = (cfg, fit_bag(cfg))
            st.session_state[key] = previous
    applied, run = previous
    if cfg != applied:
        st.info("Settings changed. Select Run algorithm to update the comparison. "
                "The charts below show the last completed run.")
    cfg = applied
    st.html(f"""<div class="headline"><div><strong>{task}</strong>
    <div class="subline">{cfg.dataset} · {len(run['train'])} training · {len(run['test'])} test samples
    </div></div><span class="badge">{cfg.estimators} estimators</span></div>""")
    base, ensemble = run["metrics"][:, 0]
    stat = "accuracy" if cls else "R²"
    fmt = ".1%" if cls else ".3f"
    change = (f"{(ensemble-base)*100:+.1f} pp" if cls else ui.display_metric(ensemble-base,"+.3f"))
    stats = [(f"Bagging {stat}", ui.display_metric(ensemble, fmt)), (f"Base {stat}", ui.display_metric(base, fmt)),
             ("Change" if cls else "Change in R²", change),
             ("Draws per model", cfg.max_samples)]
    st.html('<div class="summary">' + ''.join(
        f'<div class="stat">{name}<b>{value}</b></div>' for name, value in stats) + '</div>')
    views = st.tabs(["Decision boundaries" if cls else "Prediction curves",
                     "Metrics & export", "Inspect sampling"])
    with views[0]:
        compare(task, cfg, run)
        if cls:
            st.caption("Change is the difference in test accuracy in percentage points (pp).")
    with views[1]:
        export(task, cfg, run, csv_file, download)
    with views[2]:
        inspect(cfg, run)
