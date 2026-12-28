"""Streamlit controls and views for the voting regressor."""
import numpy as np
import streamlit as st

import visuals as ui
from regression import FUNCTIONS, MEASURES, REGRESSORS, RegressionConfig, run_regression


def options(reset, change_seed):
    with st.sidebar:
        function = st.selectbox("Dataset", tuple(FUNCTIONS), key="reg_function")
        models = tuple(st.multiselect("Regressors", REGRESSORS, default=REGRESSORS[:3],
                                      key="reg_models"))
        method = st.radio("Averaging", ("Equal", "Weighted"), horizontal=True, key="reg_average")
        if method == "Weighted":
            weights = tuple(st.slider(name, 1, 5, 1, key=f"reg_weight_{name}") for name in models)
        else:
            weights = (1,) * len(models)
        n = st.slider("Samples", 40, 400, 80, 10, key="reg_n")
        noise = st.slider("Noise", 0., .5, .09, .01, key="reg_noise")
        outliers = st.slider("Outliers", 0, 25, 10, 5, format="%d%%", key="reg_outliers")
        pct = st.slider("Test set", 10, 40, 25, 5, format="%d%%", key="reg_test")
        with st.expander("Model settings"):
            seed = st.number_input("Random seed", 0, 9999, 42, key="seed")
            depth, c, epsilon, trees, k, degree = 6, 2., .1, 60, 7, 3
            if "SVR" in models:
                c = st.select_slider("SVR regularization (C)", [.1, .5, 1., 2., 5., 10.], 2.)
                epsilon = st.slider("SVR epsilon", .01, .5, .1, .01)
            if {"Decision tree", "Random forest"}.intersection(models):
                depth = st.slider("Maximum tree depth", 1, 15, 6, key="reg_depth")
            if "Random forest" in models:
                trees = st.slider("Trees in the forest", 10, 150, 60, 10, key="reg_trees")
            if "K-nearest neighbors" in models:
                k = st.slider("Neighbors", 1, 19, 7, 2, key="reg_k")
            if "Polynomial ridge" in models:
                degree = st.slider("Polynomial degree", 2, 8, 3)
        st.button("New random seed", on_click=change_seed, type="primary", width="stretch")
        st.button("Reset defaults", on_click=reset, width="stretch")
        st.caption("Results update automatically when you change a setting.")
    return RegressionConfig(function, models, n, noise, outliers, pct, seed, depth, c, epsilon,
                            trees, k, degree), weights, method


def render(reset, change_seed, csv_file, download):
    cfg, weights, method = options(reset, change_seed)
    if len(cfg.models) < 2:
        st.info("Select at least two regressors in the sidebar to average their predictions.")
        return
    if st.session_state.get("reg_key") != (cfg, weights):
        st.session_state.reg_run = run_regression(cfg, weights)
        st.session_state.reg_key = (cfg, weights)
    run = st.session_state.reg_run
    colors = [0] + [1 + REGRESSORS.index(m) for m in cfg.models]
    names, scores, preds = run["names"], run["metrics"], run["predictions"]
    x, y, test = run["x"], run["y"], run["test"]
    residual = y - preds[0]
    st.html(f"""<div class="headline"><div><strong>Voting regressor</strong>
    <div class="subline">{cfg.function} &nbsp;·&nbsp; {len(run['train'])} training &nbsp;·&nbsp;
    {len(test)} test samples</div></div><span class="badge">{method} averaging</span></div>""")
    stats = "".join(f'<div class="stat">{label}<b>{ui.display_metric(value)}</b></div>'
                    for label, value in zip(MEASURES, scores[0]))
    st.html(f'<div class="summary">{stats}</div>')
    if np.isnan(scores[0,0]):
        st.info("R² is undefined because all test targets are identical. Try another split or use MAE.")
    overview, details, inspector = st.tabs(["Prediction curves", "Metrics & export", "Inspect prediction"])
    with overview:
        main, side = st.columns([1.86, 1], gap="medium")
        with main, st.container(border=True, key="panel_curve"):
            st.html("""<div class="headline"><span class="section">Model predictions</span>
            <div class="legend"><span><i class="train-dot"></i>Train</span>
            <span><i class="test-dot"></i>Test</span></div></div>""")
            view = st.radio("Curve display", ("All models", "Ensemble only", "Test points only"),
                            horizontal=True, label_visibility="collapsed", key="reg_plot")
            truth = st.checkbox("Show the true function", key="reg_truth")
            st.html(ui.regression_chart(run, colors, view != "Ensemble only", truth,
                                        view == "Test points only"))
            note = "The blue line is the average prediction."
            if truth:
                note += " The dark dashed line shows the function before noise and outliers."
            st.html(f'<div class="hint">{note}</div>')
        with side, st.container(border=True, key="panel_compare"):
            st.html('<div class="section">Test performance</div>')
            st.html(ui.regression_scores(run, colors))
            st.html('<div class="hint">Higher R² and lower MAE indicate a better fit on this test set.</div>')
            best = np.argmin(scores[:, 1])
            st.html(f'<div class="divided"><div class="section">Lowest MAE</div>'
                    f'<div class="subline">{names[best]} · {scores[best,1]:.3f}</div></div>')
            st.html('<div class="hint">Each model predicts a number. Its weight determines '
                    'how much it contributes to the blue line.</div>')
    with details:
        with st.container(border=True, key="panel_reg_scores"):
            st.html('<div class="section">Held-out regression metrics</div>')
            st.html(ui.table(["Model", *MEASURES],
                             [[n, *(ui.display_metric(v, ".4f") for v in row)] for n, row in zip(names, scores)], 0))
            st.caption("R² compares the model with the test mean and can be negative. "
                       "MAE and median AE summarize absolute errors. RMSE gives more weight to large errors.")
            download("Download regression metrics CSV",
                     csv_file(["Model", *MEASURES], [[n, *r] for n, r in zip(names, scores)]),
                     "regression_metrics.csv", "text/csv")
        with st.container(border=True, key="panel_residuals"):
            st.html('<div class="section">Test residuals</div>')
            st.caption("Above zero, the ensemble predicted too low. Below zero, it predicted too high.")
            st.html(ui.regression_chart(run, colors, residuals=True))
            rows = [[i+1, x[i], y[i], *preds[:, i], residual[i]] for i in test]
            download("Download regression predictions CSV",
                     csv_file(["Sample", "x", "Actual", *names, "Residual"], rows),
                     "regression_predictions.csv", "text/csv")
    with inspector:
        with st.container(border=True, key="panel_inspect_reg"):
            st.html('<div class="section">How is a prediction combined?</div>')
            ids = test[np.argsort(-np.abs(residual[test]))].tolist()
            i = st.selectbox("Test sample, largest absolute error first", ids,
                             format_func=lambda j: f"Sample {j+1} · x = {x[j]:.3f}")
            st.write(f"**Actual** {y[i]:.4f}　 ·　 **Predicted** {preds[0,i]:.4f}　 ·　 "
                     f"**Residual** {residual[i]:+.4f}")
            contributions = preds[1:, i] * np.array(weights) / sum(weights)
            rows = [[m, f"{p:.4f}", w, f"{w/sum(weights):.1%}", f"{a:.4f}"]
                    for m, p, w, a in zip(cfg.models, preds[1:, i], weights, contributions)]
            st.html(ui.table(["Regressor", "Prediction", "Weight", "Share", "Contribution"], rows))
            st.markdown(f"Each contribution equals the prediction multiplied by its weight "
                        f"and divided by the total weight ({sum(weights)}). "
                        f"Adding the unrounded contributions gives **{preds[0,i]:.4f}**.")
