"""Interactive round inspector for classification and regression."""
from base64 import b64encode

import numpy as np
import streamlit as st

from boosting import BOOSTERS, BROWSER, PRESETS, Boost, fit_stages, replay, trace
from engine import DATASETS, metrics
from regression import FUNCTIONS, score
import visuals as ui


def history(series, step, cls):
    n = len(series[0])-1
    low = min(map(min, series))
    high = max(map(max, series))
    pad = max(.02, (high-low)*.1)
    low, high = max(0, low-pad), min(1, high+pad) if cls else high+pad
    x = lambda i: 62 + 316*i/n
    y = lambda v: 17 + 155*(high-v)/(high-low)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 210" '
             'font-family="Arial" font-size="14" fill="#52617b">']
    for v in np.linspace(low, high, 5):
        label = f"{v:.1%}" if cls else f"{v:.3g}"
        parts.append(f'<text x="56" text-anchor="end" y="{y(v)+5}">{label}</text>'
                     f'<path d="M62 {y(v)}h316" stroke="#e4e8f1"/>')
    for j in np.unique(np.linspace(0, n, 5).astype(int)):
        parts.append(f'<text x="{x(j)}" y="198" text-anchor="middle">{j}</text>')
    parts.append(f'<path stroke="#738099" stroke-dasharray="4 3" d="M{x(step)} 10v170"/>')
    for values, color in zip(series, ("#008977", "#5945d6")):
        pts = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(values))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{pts}"/>'
                     f'<circle cx="{x(step)}" cy="{y(values[step])}" r="5" fill="{color}"/>')
    encoded = b64encode(("".join(parts)+"</svg>").encode()).decode()
    return f'<img alt="Train and test scores by round" style="width:100%" src="data:image/svg+xml;base64,{encoded}">'


def controls(cls):
    with st.sidebar:
        name = st.selectbox("Algorithm", BOOSTERS, key="boost_algo")
        dataset = st.selectbox("Dataset", DATASETS if cls else tuple(FUNCTIONS))
        frozen = BROWSER and name in BOOSTERS[2:]
        if frozen:
            preset = st.radio("Recorded run", tuple(PRESETS))
            settings = PRESETS[preset]
            st.caption(f"{settings[0]} rounds · learning rate {settings[1]} · depth {settings[2]} · "
                       f"{settings[3]:.0%} subsampling · seed 42")
            st.info("Replay of a Python fit. Run the Streamlit project in Python for custom settings.")
            return Boost(cls, name, dataset, *settings), True
        rounds = st.slider("Number of estimators", 1, 100, 40)
        rate = st.slider("Learning rate", .01, 1., .1, .01)
        depth = st.slider("Maximum depth", 1, 8, 3)
        ada = name == "AdaBoost"
        frac = st.slider("Training subset" if ada else "Subsample per round", 30, 100, 100, 5, format="%d%%")
        if ada:
            st.caption("AdaBoost reweights examples. This control selects a fixed subset once, before training.")
        seed = st.number_input("Random seed", 0, 9999, 42)
        st.caption("Changing settings refits the model. Moving the round slider reuses the fitted stages.")
        return Boost(cls, name, dataset, rounds, rate, depth, frac/100, seed), False


def jump(delta):
    st.session_state.round_number += delta


def render_boost(task, download, csv_file):
    cls = task == "Boosting classifier"
    cfg, frozen = controls(cls)
    if st.session_state.get("boost_cfg") != cfg:
        with st.spinner("Loading rounds…" if frozen else "Fitting the ensemble and recording each round…"):
            try:
                data = replay(cfg) if frozen else fit_stages(cfg)
            except (ValueError, ImportError, OSError) as exc:
                st.error(f"Could not fit {cfg.name}. {exc}")
                return
            st.session_state.boost_data = data
            st.session_state.boost_cfg = cfg
            st.session_state.round_number = min(5, len(data["predictions"])-1)
    d = st.session_state.boost_data
    y, t, p = d["y"], d["test"], d["predictions"]
    last = len(p)-1
    st.html(f'<div class="headline"><div><strong>{task}</strong><div class="subline">'
            f'{cfg.dataset} · {len(d["train"])} training · {len(t)} test samples</div></div>'
            f'<span class="badge">{cfg.name}{" · replay" if frozen else ""}</span></div>')
    if last < cfg.rounds:
        st.info(f"Training stopped after {last} of {cfg.rounds} requested rounds.")
    if not last:
        st.info("No stages fitted. Try a different dataset or depth.")
        return
    with st.container(border=True, key="panel_step"):
        a, b, c = st.columns([1, 4, 1], vertical_alignment="center")
        step = b.slider("Boosting round", 1, last, key="round_number") if last > 1 else 1
        a.button("Previous", disabled=step == 1, on_click=jump, args=(-1,), width="stretch")
        c.button("Next", disabled=step == last, on_click=jump, args=(1,), width="stretch")
        if last == 1:
            b.write("Round 1 of 1")
    series = trace(d, cls)
    old, new = p[step-1, t], p[step, t]
    if cls:
        before, after = old != y[t], new != y[t]
        stats = [("Test accuracy", f"{series[1][step]:.1%}"), ("Macro F1", f"{metrics(y[t], new)[3]:.3f}"),
                 ("Errors fixed", sum(before & ~after)), ("New errors", sum(~before & after))]
    else:
        diff = abs(old-y[t])-abs(new-y[t])
        stats = [("Test RMSE", f"{series[1][step]:.3f}"), ("Test R²", ui.display_metric(score(y[t], new)[0])),
                 ("Closer to target", sum(diff>1e-10)), ("Farther away", sum(diff < -1e-10))]
    st.html('<div class="summary">'+''.join(f'<div class="stat">{k}<b>{v}</b></div>' for k,v in stats)+'</div>')
    main, side = st.columns([1.65, 1])
    with main, st.container(border=True, key="panel_stages"):
        st.html(f'<div class="section">Round {step} of {last}</div>')
        if cls:
            st.html(ui.legend(d["classes"]))
            st.html(ui.chart(d, d["maps"][step], p[step]))
            st.caption("Rings mark mistakes on the test set. The background shows the current prediction.")
        else:
            subset = dict(d, curves=d["curves"][[step, step-1]], predictions=p[[step]])
            st.html(ui.regression_chart(subset, [0, 1], test_only=True, label_text=cfg.name))
            st.caption("Blue shows this round. Dashed green shows the previous prediction. Orange dots are test observations.")
    with side, st.container(border=True, key="panel_progress"):
        measure = "Accuracy" if cls else "RMSE"
        st.html(f'<div class="section">{measure} by round</div>'
                '<div class="legend"><span><i style="background:#008977"></i>Train</span>'
                '<span><i style="background:#5945d6"></i>Test</span></div>')
        st.html(history(series, step, cls))
        fmt = ".1%" if cls else ".3f"
        st.html(ui.table(("Round", "Train", "Test"),
                         [[i, format(series[0][i],fmt), format(series[1][i],fmt)] for i in (step-1, step)], 1))
        st.caption("Round 0 predicts the training " + ("majority class." if cls else "mean.") +
                   " Each step compares cumulative predictions on the same rows.")
        st.write("AdaBoost gives harder training examples more weight in later rounds."
                 if cfg.name == "AdaBoost" else
                 "Each round adds trees that try to reduce the training loss. Test performance can get worse.")
    with st.expander("Inspect changes and export rounds"):
        st.caption("Test rows with the biggest changes in error appear first.")
        ids = np.argsort(-abs(after.astype(int)-before.astype(int)) if cls else -abs(diff))[:10]
        show = lambda v: d["classes"][int(v)] if cls else f"{v:.4f}"
        st.html(ui.table(("Row", "Target", "Previous", "Current"),
                         [[t[j]+1, show(y[t[j]]), show(old[j]), show(new[j])] for j in ids]))
        download("Download round history", csv_file(
            ["Algorithm","Dataset","Seed","Depth","Rate","Fraction","Round",f"Train {measure}",f"Test {measure}"],
            [[cfg.name,cfg.dataset,cfg.seed,cfg.depth,cfg.rate,cfg.fraction,i,a,b]
             for i,(a,b) in enumerate(zip(*series))]), "boosting_rounds.csv", "text/csv")
