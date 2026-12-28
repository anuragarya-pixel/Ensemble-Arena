"""Responsive, dependency-free SVG decision regions and HTML score summaries."""
from base64 import b64encode

import numpy as np

COLORS = ("#5945d6", "#ed673d", "#008977")
TINTS = ("#d9d5ff", "#ffdfca", "#b8ecde")


def regions(grid):
    """Run-length encode horizontal grid slices as one SVG path per class."""
    h, w = grid.shape
    parts = [f'<rect width="{w}" height="{h}" fill="{TINTS[0]}"/>']
    for k in range(1, int(grid.max())+1):
        mask = np.pad(grid == k, ((0, 0), (1, 1)))
        rows, edges = np.where(mask[:, 1:] != mask[:, :-1])
        path = "".join(f"M{x} {y}H{end}v1H{x}Z"
                       for y, x, end in zip(rows[::2], edges[::2], edges[1::2]))
        parts.append(f'<path fill="{TINTS[k]}" d="{path}"/>')
    return "".join(parts)


def chart(run, grid, prediction, show="Test set", small=False):
    left, top, width, height = (0, 0, 320, 155) if small else (65, 8, 660, 332)
    h, w = grid.shape
    lo, hi = run["bounds"]
    full_w, full_h = (320, 155) if small else (740, 401)
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {full_w} {full_h}" '
             'role="img" aria-label="Predicted classes by feature coordinates" '
             'style="width:100%;display:block;font-family:Arial,sans-serif">',
             f'<g transform="translate({left} {top}) scale({width/w} {height/h})" '
             f'shape-rendering="crispEdges">{regions(grid)}</g>']
    if not small:
        items.append('<g font-size="15" fill="#5b657c" text-anchor="middle">')
        for axis, count in ((0, 6), (1, 5)):
            step = (hi[axis]-lo[axis])/count
            power = 10**np.floor(np.log10(step))
            step = min(a*power for a in (1, 2, 2.5, 5, 10) if a*power >= step)
            values = np.arange(np.ceil(lo[axis]/step)*step, hi[axis], step)
            for val in values:
                t = (val-lo[axis])/(hi[axis]-lo[axis])
                x, y = left+width*t, top+height*(1-t)
                path = f"M{x} {top}v{height}" if not axis else f"M{left} {y}h{width}"
                tx, ty = (x, top+height+23) if not axis else (left-23, y+5)
                items.append(f'<path d="{path}" stroke="white" stroke-opacity=".55"/>'
                             f'<text x="{tx}" y="{ty}">{round(val, 6):g}</text>')
        items += [f'<text x="395" y="391">{run["axes"][0].capitalize()}</text>',
                  f'<text transform="translate(14 174) rotate(-90)">{run["axes"][1].capitalize()}</text></g>']
    test = run["test"]
    errors = set(test[run["y"][test] != prediction[test]])
    use = list(test) if show != "Errors only" else sorted(errors)
    if show == "All samples":
        use = list(run["train"]) + use
    train = set(run["train"])
    pts = (run["x"]-lo)/(hi-lo)
    for i in use:
        x, y = pts[i]
        cx, cy = left + width*x, top + height*(1-y)
        pos = f'cx="{cx:.2f}" cy="{cy:.2f}"'
        r = 2.85 if small else (3.8 if i in train else 6.1)
        if i in errors:
            items.append(f'<circle {pos} r="{4 if small else 8.6}" fill="none" stroke="#162338" stroke-width="{1 if small else 2}"/>')
        cls = run["y"][i]
        label = run["classes"][cls]
        pred = run["classes"][prediction[i]]
        items.append(f'<circle {pos} r="{r}" fill="{COLORS[cls]}" stroke="white" '
                     f'stroke-width="{0.7 if small else 1.4}" opacity="{0.48 if i in train else 1}">'
                     f'<title>Sample {i+1} · {label} · Predicted {pred}</title></circle>')
    encoded = b64encode(("".join(items) + "</svg>").encode()).decode()
    return (f'<img alt="Classifier decision regions on {show.lower()}" '
            f'style="width:100%;display:block" src="data:image/svg+xml;base64,{encoded}">')


def legend(classes):
    labels = "".join(f'<span><i style="background:{COLORS[j]}"></i>{name}</span>'
                     for j, name in enumerate(classes))
    return f'<div class="legend">{labels}<span><i class="ring"></i>Test error</span></div>'


def leaderboard(names, accuracy, mode):
    order = sorted(range(len(names)), key=lambda i: -accuracy[i])
    rows = []
    for i in order:
        color = "#5644d9" if i == mode else "#a29aeb" if i < 2 else "#95a5c0"
        rows.append(f'<div class="rowline" style="color:{"#5341c7" if i == mode else "#33415a"}">'
                    f'<span>{names[i]}</span><b>{accuracy[i]:.1%}</b></div>'
                    f'<div class="track"><div style="background:{color};width:{accuracy[i]:.3%}"></div></div>')
    return "".join(rows)


def table(headers, rows, selected=-1):
    th = "".join(f"<th>{h}</th>" for h in headers)
    tr = "".join(f'<tr class="{"selected" if j == selected else ""}">' +
                 "".join(f"<td>{c}</td>" for c in row) + "</tr>" for j, row in enumerate(rows))
    return f'<div style="overflow:auto"><table class="scores"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'

# Keep estimator colors consistent when the selection or order changes.
LINE_COLORS = ("#254ada", "#00836c", "#d44838", "#8a47bd", "#97651e", "#117aab", "#cf347f")
DASHES = ("", "11 5", "6 4", "3 4", "12 4 2 4", "8 3 2 3", "3 3 9 3")


def regression_chart(run, colors, members=True, truth=False, test_only=False, residuals=False,
                     focus=0, line_color=None, label_text="Voting regressor"):
    """Overlay every fitted function, or plot test residuals around a zero line."""
    def line(x1, y1, x2, y2, color, width=1.3):
        return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                f'stroke="{color}" stroke-width="{width}"/>')

    test = run["test"]
    errors = run["y"] - run["predictions"][0]
    if residuals:
        limit = max(0.05, abs(errors[test]).max()) * 1.13
        low, high = -limit, limit
    else:
        values = np.concatenate((run["y"], run["curves"].ravel(), run["signal"]))
        pad = max(np.ptp(values) * .08, .1)
        low, high = values.min()-pad, values.max()+pad
    start, end = run["grid"][[0, -1]]
    sx = lambda x: 76 + 680 * (x - start) / (end - start)
    sy = lambda y: 20 + 368 * (high-y) / (high-low)
    label = "Actual − predicted" if residuals else "Target (y)"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 460" '
             'font-family="Arial,sans-serif" font-size="17" text-anchor="middle" fill="#495675">',
             '<text x="416" y="447">Feature (x)</text>',
             f'<text transform="translate(18 204) rotate(-90)">{label}</text>']
    for tick in range(int(start), int(end)+1, 2 if start < 0 else 1):
        px = sx(tick)
        parts += [line(px, 20, px, 388, "#e6ebf3"), f'<text x="{px}" y="416">{tick}</text>']
    span = (high-low) / 8
    factor = 10 ** np.floor(np.log10(span))
    step = next(s*factor for s in (1, 2, 2.5, 5, 10) if s*factor >= span)
    for tick in np.arange(np.ceil(low/step), np.floor(high/step)+1)*step:
        py = sy(tick)
        parts += [line(76, py, 756, py, "#8290ad" if tick == 0 else "#e6ebf3"),
                  f'<text x="64" text-anchor="end" y="{py+6}">{tick:g}</text>']

    def curve(values, color, thickness, dash):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(sx(run["grid"]), sy(values)))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="{thickness}" '
                     f'stroke-linejoin="round" stroke-dasharray="{dash or "none"}" points="{coords}"/>')

    if residuals:
        for i in test:
            px, py = sx(run["x"][i]), sy(errors[i])
            parts.append(line(px, sy(0), px, py, "#b8c5df", 2))
            parts.append(f'<circle cx="{px}" cy="{py}" r="5.5" fill="#374bcc" stroke="white"/>')
    else:
        if truth:
            curve(run["signal"], "#23314c", 2.5, "5 6")
        if members:
            for j, row in enumerate(run["curves"][1:], 1):
                curve(row, LINE_COLORS[colors[j]], 2.5, DASHES[colors[j]])
        curve(run["curves"][focus], line_color or LINE_COLORS[0], 4, "")
        for training, ids in [(True, run["train"]), (False, test)]:
            if training and test_only:
                continue
            fill = "#ffdd52" if training else "#ff954e"
            size = (5.5 if training else 6.8) if len(run["x"]) <= 160 else (3.6 if training else 5.)
            for i in ids:
                cx, cy = sx(run["x"][i]), sy(run["y"][i])
                parts.append(f'<circle cx="{cx}" cy="{cy}" r="{size}" fill="{fill}" '
                             'stroke="#293348" stroke-width="1.5"/>')
    encoded = b64encode(("".join(parts) + "</svg>").encode()).decode()
    alt = "Test residuals by x" if residuals else f"{label_text} curve and observations"
    return (f'<img alt="{alt}" style="display:block;width:100%;max-height:520px" '
            f'src="data:image/svg+xml;base64,{encoded}">')


def display_metric(value, fmt=".3f"):
    return format(value, fmt) if np.isfinite(value) else "N/A"


def regression_scores(run, colors):
    rows = []
    for j, (name, row) in enumerate(zip(run["names"], run["metrics"])):
        stroke = "dashed" if j else "solid"
        marker = (f'<i style="display:inline-block;width:18px;margin-right:7px;'
                  f'vertical-align:middle;border-top:3px {stroke} {LINE_COLORS[colors[j]]}"></i>')
        rows.append([marker + name, display_metric(row[0]), f"{row[1]:.3f}"])
    return table(["Model", "R²", "MAE"], rows, 0)
