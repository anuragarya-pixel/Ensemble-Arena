"""Guided experiments with a working default and optional deeper inspection."""
from base64 import b64encode
from html import escape
import numpy as np
import streamlit as st

import visuals as ui
from engine import DATASETS, METRICS
from regression import FUNCTIONS, MEASURES
from playground import BASES, BROWSER, STUDIES, stack, study


def header(title, note, badge):
    st.html(f'<div class="headline"><div><strong>{title}</strong><div class="subline">{note}</div>'
            f'</div><span class="badge">{badge}</span></div>')


def stats(items):
    st.html('<div class="summary">'+''.join(
        f'<div class="stat">{label}<b>{value}</b></div>' for label,value in items)+'</div>')


def svg(parts,w,h,alt):
    source = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
              'font-family="Arial,sans-serif" text-anchor="middle" fill="#18243a" font-size="16">'
              + ''.join(parts)+'</svg>')
    url = b64encode(source.encode()).decode()
    return f'<img alt="{escape(alt)}" style="display:block;width:100%" src="data:image/svg+xml;base64,{url}">'


def sketch(d, j, label):
    """Show the exact test-row values in the diagram, including multiclass inputs."""
    h = max(196,len(d["bases"])*78+16)
    mid = h/2
    links, nodes = [], []
    def node(x,y,w,title,value,main=False):
        bg,ink,sub = ("#5140ce","white","#eeeaff") if main else ("#f4f3ff","#222454","#5140ce")
        nodes.append(f'<rect x="{x}" y="{y-30}" width="{w}" height="60" rx="11" fill="{bg}" stroke="#dcd8fb"/>'
                     f'<text x="{x+w/2}" y="{y-5}" fill="{ink}" font-weight="bold">{title}</text>'
                     f'<text x="{x+w/2}" y="{y+16}" font-size="15" fill="{sub}">{value}</text>')
    def wire(x,y,a,b):
        links.append(f'<path d="M{x} {y}C{(x+a)/2} {y} {(x+a)/2} {b} {a} {b}" '
                     'stroke="#a29ad9" stroke-width="2" fill="none"/>')
    node(2,mid,146,"Test row "+str(d["test"][j]+1),
         " · ".join(f"{v:.2f}" for v in d["raw"][d["test"][j]]))
    start = 0
    for i,(model,width) in enumerate(zip(d["bases"],d["widths"])):
        y = mid+(i-(len(d["bases"])-1)/2)*78
        wire(148,mid,204,y)
        wire(414,y,474,mid)
        vals = d["inputs"][j,start:start+width]
        value = " · ".join(f"{v:.1%}" if d["prob"] else f"{v:.3g}" for v in vals)
        node(204,y,210,model,value)
        start += width
    node(474,mid,170,"Meta-model",d["meta"])
    wire(644,mid,700,mid)
    node(700,mid,155,"Prediction",label,True)
    if d["pass_raw"]:
        links.append(f'<path d="M75 {mid+30}V{h+6}H559V{mid+30}" stroke="#008977" stroke-width="2" '
                     'stroke-dasharray="6 4" fill="none"/>')
        nodes.append(f'<text x="317" y="{h+26}" font-size="14" fill="#00806a">Original features also included</text>')
        h += 34
    return svg(links+nodes,860,h,"Test sample through base models and meta-model")


def render_stack(task, download, csv_file):
    cls = task.endswith("classifier")
    with st.sidebar:
        name = st.selectbox("Dataset",DATASETS if cls else tuple(FUNCTIONS),key="stack_data_"+str(cls))
        bases = tuple(st.multiselect("Base models",BASES,default=BASES[:3],key="stack_models"))
        meta = st.selectbox("Meta-model",("Logistic regression","Ridge","Random forest") if cls
                            else ("Ridge","Random forest","Decision tree"),key="stack_meta_"+str(cls))
        st.caption("Base models make predictions. The meta-model learns how to combine them.")
        with st.expander("Advanced settings"):
            folds = st.radio("Cross-validation folds",[3,5,10],horizontal=True,key="stack_folds")
            passthrough = st.checkbox("Passthrough",help="Include the original features in the meta-model.",key="stack_pass")
            method = st.selectbox("Stacking method",["Auto","Predict","Predict probability"],key="stack_method") if cls else "Predict"
            if cls:
                st.caption("Auto uses probabilities here. Predict passes the numeric class label.")
            else:
                st.caption("Regressors pass their numeric predictions.")
            seed = st.number_input("Random seed",0,9999,42,key="stack_seed")
            if BROWSER:
                st.caption("The full Python edition also includes XGBoost.")
    if len(bases)<2:
        st.info("Pick at least two base models to build a stack.")
        return
    config = cls,name,bases,meta,folds,passthrough,method,seed
    if st.session_state.get("stack_config")!=config:
        with st.spinner("Training each base model on separate folds…"):
            st.session_state.stack_run = stack(*config)
            st.session_state.stack_config = config
    d = st.session_state.stack_run
    tr,te = d["train"],d["test"]
    names = ("Stacking",*bases)
    labels = METRICS if cls else MEASURES
    fmt = ".1%" if cls else ".3f"
    header(task,f"{name} · {len(tr)} training · {len(te)} test samples",f"{folds}-fold stacking")
    stats(zip(labels,[ui.display_metric(v,fmt) for v in d["metrics"][0]]))
    path, charts, inspect = st.tabs(["How it works","Compare models","Training folds"])
    with path, st.container(border=True,key="panel_arch"):
        st.html('<div class="section">Follow one prediction</div>')
        label = lambda v: str(d["classes"][int(v)]) if cls else f"{v:.3f}"
        j = st.slider("Test example",1,len(te),1,key="stack_example")-1
        idx = te[j]
        pred = d["predictions"][0,idx]
        st.html(sketch(d,j,label(pred)))
        if d["prob"]:
            st.caption("Each base model sends "+("the probability of Class 1." if len(d["classes"])==2
                       else "probabilities in this order — "+", ".join(d["classes"])+"."))
        elif cls:
            st.caption("Labels are encoded as "+", ".join(f"{i} = {c}" for i,c in enumerate(d["classes"]))+".")
        st.markdown(f"**1. Predict** · Each model reads the same unseen row.  \n"
                    f"**2. Combine** · {meta} uses {d['inputs'].shape[1]} inputs to make the final prediction.  \n"
                    f"**3. Check** · The actual target is **{label(d['y'][idx])}**. "+
                    (("Correct." if pred==d["y"][idx] else "Incorrect.") if cls else
                     f"Absolute error is **{abs(pred-d['y'][idx]):.3f}**."))
        st.caption("Try changing the base models. Can the stack correct a mistake made by one of them?")
    with charts:
        with st.container(border=True,key="panel_stack_scores"):
            st.html(ui.table(("Model",*labels),[[k,*[ui.display_metric(v,fmt) for v in row]]
                                                for k,row in zip(names,d["metrics"])],0))
            st.caption("All scores use the same test rows. A stack can score below an individual model.")
            download("Download scores",csv_file(["Model",*labels],[[k,*row] for k,row in zip(names,d["metrics"])]),
                     "stacking_scores.csv","text/csv")
        if cls:
            st.html(ui.legend(d["classes"]))
        else:
            st.caption("Orange dots are test targets. The dashed line shows the underlying function.")
        for start in range(0,len(names),2):
            cols = st.columns(2)
            for i in range(start,min(start+2,len(names))):
                with cols[i-start], st.container(border=True,key=f"panel_surface{i}"):
                    st.html(f'<div class="section">{names[i]}</div>')
                    if cls:
                        st.html(ui.chart(d,d["maps"][i],d["predictions"][i]))
                    else:
                        st.html(ui.regression_chart(d,[],members=False,truth=True,test_only=True,focus=i,label_text=names[i]))
    with inspect, st.container(border=True,key="panel_folds"):
        st.html('<div class="section">How the meta-model learns</div>')
        st.write("We divide training rows into folds. Each base model predicts one fold using only the other folds. "
                 "These out-of-fold predictions become the training inputs for the meta-model.")
        k = st.select_slider("Inspect fold",list(range(1,folds+1)))
        fit,held = d["splits"][k-1]
        st.html('<div class="folds">'+''.join(f'<span class="{"held" if i==k else ""}">{i}</span>'
                                              for i in range(1,folds+1))+'</div>')
        st.caption(f"Purple marks {len(held)} rows to predict. The remaining {len(fit)} rows train the base models for this fold.")
        columns = []
        for base,width in zip(bases,d["widths"]):
            if d["prob"]:
                columns.extend(f"{base} · P({c})" for c in d["classes"][-width:])
            else:
                columns.append(base)
        if passthrough:
            columns.extend(d.get("axes",["x"]))
        headers = ["Row",*columns,"Target"]
        pos = np.flatnonzero(np.isin(tr,held))
        def row(i):
            return [tr[i]+1,*d["oof"][i],d["y"][tr[i]]]
        st.html(ui.table(headers,[[tr[i]+1,*(f"{v:.3f}" for v in d["oof"][i]),label(d["y"][tr[i]])] for i in pos[:5]]))
        st.caption(f"Preview of fold {k}. The target is the answer used for training. After all folds, base models "
                   f"refit on {len(tr)} rows before predicting the {len(te)} untouched test examples.")
        download("Download out-of-fold inputs",csv_file(headers,[row(i) for i in range(len(tr))]),"stacking_inputs.csv","text/csv")


def curves(values, scores, focus, cls, axis):
    low,high = scores.min(),scores.max()
    pad = max(.04,(high-low)*.12)
    low,high = max(0,low-pad),min(1,high+pad) if cls else high+pad
    sx = lambda x: 84+620*(x-values[0])/(values[-1]-values[0])
    sy = lambda v: 25+250*(high-v)/(high-low)
    parts = []
    for v in np.linspace(low,high,5):
        tick = f"{v:.1%}" if cls else f"{v:.3f}"
        parts.append(f'<path d="M84 {sy(v)}h620" stroke="#e1e5ef"/><text x="43" y="{sy(v)+5}">{tick}</text>')
    parts.append(f'<path d="M{sx(values[focus])} 18V275" stroke="#8590ab" stroke-dasharray="4 4"/>')
    last = -100
    for v in values:
        if sx(v)-last>=50 and (v==values[-1] or sx(values[-1])-sx(v)>=50):
            parts.append(f'<text x="{sx(v)}" y="304">{v}</text>')
            last = sx(v)
    for series,color in zip(scores.T,("#008977","#5945d6")):
        points = " ".join(f"{sx(v)},{sy(a)}" for v,a in zip(values,series))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for j,(v,a) in enumerate(zip(values,series)):
            parts.append(f'<circle cx="{sx(v)}" cy="{sy(a)}" r="{8 if j==focus else 5}" fill="{color}" stroke="white" stroke-width="2"/>')
    parts.append(f'<text x="394" y="338">{axis}</text>')
    return svg(parts,740,350,"Training and validation performance by "+axis)


def decomposition(d, repeats):
    with st.container(border=True,key="panel_bias"):
        st.html('<div class="section">Where does the prediction error come from?</div>')
        parts = [("Squared bias",d["bias2"],"#5945d6"),("Variance",d["variance"],"#008977"),
                 ("Noise",d["noise2"],"#df703b")]
        st.html('<div style="display:flex;height:22px;border-radius:8px;overflow:hidden">'+''.join(
            f'<div style="background:{c};width:{v/max(d["expected"],1e-15):.5%}"></div>' for _,v,c in parts)+'</div>')
        st.html('<div class="legend">'+''.join(f'<span><i style="background:{c}"></i>{k} {v:.4f}</span>'
                                               for k,v,c in parts)+'</div>')
        st.write(f"Estimated expected mean squared error **{d['expected']:.4f}**")
        st.caption(f"Squared bias measures how far the average prediction is from the true function. Variance measures "
                   f"how much the {repeats} fitted forests disagree. Noise is the known variance of the generated errors. "
                   "These estimates use the same 300 validation inputs. Their sum can differ from observed validation MSE.")
        order = np.argsort(d["x"][:,0])
        p = d["predictions"][:,order]
        grid = d["x"][order,0]
        chart = dict(x=grid,y=d["y"][order],grid=grid,signal=d["truth"][order],
                     curves=np.vstack([p.mean(0),p]),predictions=p,train=[],test=np.array([],dtype=int))
        st.html(ui.regression_chart(chart,list(range(repeats+1)),truth=True,label_text="Average prediction"))
        st.caption("Solid blue shows the average prediction. Black dashes show the true function. Each colored dashed line is one seed.")


def render_study(download,csv_file):
    with st.sidebar:
        cls = st.radio("Task",["Classification","Regression"],key="study_task")=="Classification"
        name = st.selectbox("Dataset",DATASETS[:-1] if cls else tuple(FUNCTIONS), key="study_name_"+str(cls))
        options = list(STUDIES)
        if not cls:
            options[3] = "Seed stability & bias–variance"
        mode = options.index(st.radio("What changes?",options,key="study_mode_"+str(cls)))
        st.caption("The forest changes one setting at a time. Validation examples stay fixed.")
        if cls:
            st.caption("For squared bias and variance, choose Regression and then Seed stability.")
        with st.expander("Forest & data settings"):
            trees = st.slider("Trees",1,120,30,key="study_trees")
            depth = st.slider("Maximum depth",1,16,6,key="study_depth")
            n = st.slider("Training rows",100,600,240,20,key="study_n")
            repeats = st.select_slider("Seeds",[3,4,5,6],value=3,key="study_seeds")
            noise = st.slider("Noise",0.,.5,.2,.05,key="study_noise")
            seed = st.number_input("Starting seed",0,9999,42,key="study_seed")
    cfg = cls,name,mode,trees,depth,n,repeats,seed,noise
    if st.session_state.get("curve_cfg")!=cfg:
        with st.spinner("Fitting forests on repeated samples…"):
            st.session_state.curve_run = study(*cfg)
            st.session_state.curve_cfg = cfg
    d = st.session_state.curve_run
    values,scores = d["values"],d["scores"]
    measure = "Accuracy" if cls else "RMSE"
    fmt = ".1%" if cls else ".3f"
    axis = ("Training samples","Maximum depth","Number of trees","Random seed")[mode]
    header("Bias–variance & learning curves",f"{name} · {repeats} seeds · 300 validation rows","Random forest")
    questions = ("Does more data close the gap between training and validation?",
                 "When do deeper trees start fitting noise?",
                 "At what point do more trees stop helping?",
                 "How much do predictions change when the training sample changes?")
    st.write("**"+questions[mode]+"**")
    selected = st.select_slider("Inspect "+axis.lower(),options=values,value=values[-1],
                                key=f"focus_{mode}_{values}")
    j = values.index(selected)
    train,valid = scores[j]
    gap = (train-valid) if cls else (valid-train)
    best = int(np.argmax(scores[:,1]) if cls else np.argmin(scores[:,1]))
    stats([("Validation "+measure,format(valid,fmt)),("Training "+measure,format(train,fmt)),
           ("Gap",f"{100*gap:+.1f} pp" if cls else f"{gap:+.3f}"),
           ("Seed spread" if mode==3 else "Best setting",format(scores[:,1].std(),fmt) if mode==3 else values[best])])
    main,side = st.columns([1.9,1])
    with main,st.container(border=True,key="panel_learning"):
        st.html(f'<div class="section">{measure} · {"Higher" if cls else "Lower"} is better</div>'
                '<div class="legend"><span><i style="background:#008977"></i>Training</span>'
                '<span><i style="background:#5945d6"></i>Validation</span></div>')
        st.html(curves(values,scores,j,cls,axis))
        st.caption("Each seed redraws the training set and forest. The validation examples stay the same." if mode==3 else
                   f"Each point averages {repeats} seeds. The best setting is the strongest validation result among these points.")
    with side,st.container(border=True,key="panel_diagnosis"):
        scale = max(float(np.std(d["y"])),1e-9)
        over = gap > (.10 if cls else .25*valid)
        under = train < .75 and valid < .75 if cls else min(train,valid)>.7*scale
        diagnosis = ("Possible overfitting" if over else "Possible underfitting" if under else "No strong warning")
        st.html(f'<div class="section">{diagnosis}</div>')
        st.write("The forest does much better on training data. Try shallower trees or more training rows." if over else
                 "Both scores are weak. Try deeper trees or check the noise level." if under else
                 "Compare nearby points. A small gap alone cannot prove the fit is good.")
        if j:
            delta = valid-scores[j-1,1]
            diff = f"{delta*100:+.2f} percentage points" if cls else f"{delta:+.4f}"
            st.caption(f"From {values[j-1]} to {selected}, validation {measure} changed by {diff}.")
        if mode==3:
            st.caption("Seed spread is the standard deviation of the validation scores.")
        st.caption(f"Current forest · {selected if mode==2 else trees} trees · depth {selected if mode==1 else depth} · "
                   f"{selected if mode==0 else n} training rows")
    if mode==3:
        if cls:
            unstable = d["unstable"]
            st.info(f"The forests disagree on {unstable.sum()} of 300 validation examples ({unstable.mean():.1%}).")
            ids = np.argsort(~unstable,kind="stable")[:6]
            st.html(ui.table(["Example","Actual",*[f"Seed {s}" for s in values]],
                             [[i+1,d["y"][i],*d["predictions"][:,i]] for i in ids]))
        else:
            decomposition(d,repeats)
    with st.expander("Scores & interpretation"):
        headers = [axis,"Training "+measure,"Validation "+measure]
        st.html(ui.table(headers,[[v,format(a,fmt),format(b,fmt)] for v,(a,b) in zip(values,scores)],j))
        st.caption("These are learning cues. Noise and sample size also affect the gap. "+
                   ("A gap over 10 percentage points flags possible overfitting. Both accuracies below 75% suggest underfitting."
                    if cls else "A gap above 25% of validation RMSE flags possible overfitting. Both errors above 70% of target standard deviation suggest underfitting."))
        download("Download curve CSV",csv_file(headers,[[v,*row] for v,row in zip(values,scores)]),
                 "learning_curve.csv","text/csv")


def render(task,download,csv_file):
    if task.startswith("Stacking"):
        render_stack(task,download,csv_file)
    else:
        render_study(download,csv_file)
