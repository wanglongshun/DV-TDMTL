"""Regenerate the main statistical figures from the adjacent CSV files."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "Data"
OUTPUT = BASE.parent / "Figures"
SETS = ["GDSC2", "CTRPv2"]
COLORS = ["#00776F", "#36517A"]
MARKS = ["o", "s"]
WIDTH = 510
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 8.7, "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.axisbelow": True, "axes.linewidth": .7, "ytick.major.size": 0,
    "xtick.major.size": 3, "xtick.labelsize": 8.2, "grid.color": "#d8dcdf",
    "grid.linewidth": .5, "legend.frameon": False, "axes.labelsize": 8.8,
})


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def one(frame, **conditions):
    for col, value in conditions.items():
        frame = frame[frame[col] == value]
    assert len(frame) == 1, conditions
    return frame.iloc[0]


def limits(row, metric):
    return [row["delta_" + metric], row[metric + "_CI95_low"], row[metric + "_CI95_high"]]


def point(j):
    return dict(color=COLORS[j], marker=MARKS[j], markersize=5, markeredgewidth=1.05,
                markerfacecolor="white" if j else COLORS[j], linestyle="none")


class Chart:
    def __init__(self, height):
        self.h = height
        self.fig = plt.figure(figsize=(WIDTH/72, height/72))
        handles = [Line2D([], [], label=ds, **point(j)) for j, ds in enumerate(SETS)]
        self.fig.legend(handles=handles, ncol=2, loc="center right", bbox_to_anchor=(1, 1-12/height),
                        handletextpad=.3, handlelength=1, columnspacing=1.3)

    def text(self, x, y, s, size=8.7, bold=False, align="left", color="black"):
        return self.fig.text(x/WIDTH, 1-y/self.h, s, va="center", ha=align, fontsize=size,
                             weight="bold" if bold else "normal", color=color)

    def title(self, y, letter, title):
        self.text(3, y, letter, 12, True)
        self.text(20, y, title, 10.4, True)

    def plot(self, x, y, width, height):
        return self.fig.add_axes([x/WIDTH, 1-(y+height)/self.h, width/WIDTH, height/self.h])

    def intervals(self, top, rows, xlim, ticks, axis_label, digits, pitch=29, x=161, right=384):
        ax = self.plot(x, top, right-x, pitch*len(rows))
        ax.set_xlim(xlim)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−")))
        ax.set_ylim(len(rows)-.5, -.5)
        ax.set_yticks(range(len(rows)), [label for label, values in rows])
        ax.tick_params(axis="y", pad=8)
        ax.grid(axis="x")
        ax.axvline(0, ls=(0, (4, 3)), lw=.85, color="#646a6f")
        ax.set_xlabel(axis_label, labelpad=4)
        for i, (_, values) in enumerate(rows):
            for j, (value, lo, hi) in enumerate(values):
                assert xlim[0] < lo <= value <= hi < xlim[1]
                y = i + (j-.5)*.43
                ax.errorbar(value, y, xerr=[[value-lo], [hi-value]], elinewidth=1.25, capsize=2.5, **point(j))
                result = f"{value:.{digits}f}  [{lo:.{digits}f}, {hi:.{digits}f}]".replace("-", "−")
                self.text((right+WIDTH)/2+2, top+(y+.5)*pitch, result, 8.15, align="center")
            if i:
                ax.axhline(i-.5, color="#e0e3e6", lw=.5)

    def save(self, number):
        OUTPUT.mkdir(exist_ok=True)
        for ext in ["pdf", "svg", "png"]:
            self.fig.savefig(OUTPUT / f"Fig{number}.{ext}", dpi=600, facecolor="white")
        plt.close(self.fig)


def interaction():
    scores, deltas = read("table_C"), read("table_D")
    c = Chart(348)
    c.title(12, "A", "Interaction residual R²")
    models = [("M1", "Tuned RF"), ("M2", "TraceNormMTL"), ("M4", "Expression fusion"), ("M6", "DV-TDMTL")]
    ax = c.plot(100, 28, 157, 88)
    ax.set_xlim(.075, .205)
    ax.set_xticks([.08, .12, .16, .20])
    ax.set_yticks(range(4), [m[1] for m in models])
    ax.set_ylim(3.5, -.5)
    ax.grid(axis="x")
    for j, ds in enumerate(SETS):
        for i, (model, _) in enumerate(models):
            ax.plot(one(scores, dataset=ds, model_id=model).interaction_R2, i+(j-.5)*.35, **point(j))
    c.text(276, 37, "B", 12, True)
    c.text(293, 37, "Share of total SSE reduction", 10.4, True)
    for j, ds in enumerate(SETS):
        share = one(deltas, dataset=ds, comparator_id="M1", candidate_id="M6").interaction_share
        bar = c.plot(325, 57+30*j, 179, 19)
        bar.set_xlim(0, 1)
        bar.axis("off")
        bar.barh(0, 1, height=1, color="#e1e5e9")
        bar.barh(0, share, height=1, color=COLORS[j])
        c.text(317, 66+30*j, ds, 8.4, align="right")
        c.text(325+89.5*share, 66+30*j, f"{share:.2%}", 8.7, True, "center", "white")
        c.text(325+89.5*(1+share), 66+30*j, f"{1-share:.2%}", 7.0, align="center")
    c.text(390, 119, "Interaction", 8.3, align="center")
    c.text(482, 119, "Additive", 8.3, align="center")
    c.title(152, "C", "Change in interaction residual R² between models")
    c.text(449, 152, "ΔR² [95% interval]", 8.5, True, "center")
    pairs = [("M1", "M2", "Tuned RF → TraceNormMTL"), ("M2", "M3", "TraceNormMTL → primary"),
             ("M3", "M4", "Primary → expression fusion"), ("M4", "M5", "Fusion → direct correction"),
             ("M5", "M6", "Direct correction → full model")]
    rows = [(label, [limits(one(deltas, dataset=ds, comparator_id=a, candidate_id=b), "Interaction_R2")
                     for ds in SETS]) for a,b,label in pairs]
    c.intervals(165, rows, (-.002, .081), [0,.02,.04,.06,.08], "Increase in interaction residual R²", 4)
    c.save(2)


def ablations():
    archive, controls = read("original_fig4"), read("paired_bootstrap")
    c = Chart(328)
    c.title(12, "A", "Component ablations of the full model")
    rows = []
    labels = ["Squared Frobenius penalties", "No auxiliary branch or fusion",
              "No final residual correction", "No target-related corrections"]
    for variant, label in zip(archive.variant.unique(), labels):
        selected = [one(archive, dataset=ds, variant=variant) for ds in SETS]
        rows.append((label, [(r.delta, r.low, r.high) for r in selected]))
    c.intervals(26, rows, (-.0006,.0205), [0,.005,.01,.015,.02], "RMSE of variant − RMSE of full model", 5, pitch=27, right=367)
    c.title(182, "B", "Controlled comparisons of expression branches")
    c.text(449, 182, "ΔRMSE [95% interval]", 8.4, True, "center")
    pairs = [("V0 − V1","Add a second HVG predictor"), ("V1 − V2","Use pathway genes (direct)"),
             ("V2 − V4","Add trend (pathway genes)"), ("V1 − V4","Pathway genes + shared trend")]
    rows = [(label, [limits(one(controls, dataset=ds, comparison=pair), "RMSE") for ds in SETS])
            for pair,label in pairs]
    c.intervals(194, rows, (-.0023,.0061), [-.002,0,.002,.004,.006], "RMSE reduction after the indicated change", 5, pitch=25, right=367)
    c.save(3)


def dependency():
    archive = read("original_fig5")
    c = Chart(193)
    c.title(12, "A", "Pairs with measured target dependency")
    for j, ds in enumerate(SETS):
        item = one(archive, dataset=ds, panel="Coverage")
        c.text(119, 36+j*19, ds, align="right")
        ax = c.plot(130, 30+j*19, 212, 12)
        ax.barh(0, 100, color="#e4e8eb")
        ax.barh(0, item.value, color=COLORS[j])
        ax.set_xlim(0,100)
        ax.axis("off")
        c.text(354, 36+j*19, f"{item.value:.2f}%   ({item.covered:,}/{item.total:,})")
    c.title(78, "B", "Value of measured dependency on covered pairs")
    c.text(449, 78, "ΔRMSE [95% interval]", 8.4, True, "center")
    rows = []
    for condition in ["Permuted dependency", "Coverage-only", "No dependency"]:
        matches = [one(archive, dataset=ds, panel="covered", condition=condition) for ds in SETS]
        rows.append((condition, [(r.value, r.low, r.high) for r in matches]))
    c.intervals(89, rows, (-.0005,.0204), [0,.005,.01,.015,.02], "Control RMSE − measured RMSE", 5, pitch=23, x=130, right=367)
    c.save(4)


def ranking():
    scores, paired = read("table_I_topk_metrics"), read("topk_paired_bootstrap")
    c = Chart(271)
    c.title(12, "A", "Drug-centered precision at five")
    models = [("M1","Tuned RF"), ("M2","TraceNormMTL"), ("M4","Expression fusion"), ("M6","DV-TDMTL")]
    ax = c.plot(114, 27, 329, 98)
    ax.set_xlim(0,34)
    ax.set_xticks([0,5,10,15,20,25,30], [f"{k}%" for k in range(0,31,5)])
    ax.set_ylim(3.55,-.55)
    ax.set_yticks(range(4), [s for m,s in models])
    ax.grid(axis="x")
    for i,(model,_) in enumerate(models):
        for j,ds in enumerate(SETS):
            value = one(scores, dataset=ds, model_id=model, ranking_target="drug_centered", budget="top_5").precision*100
            y = i+(j-.5)*.43
            ax.barh(y,value,.23,color=COLORS[j], alpha=.27)
            ax.plot(value,y,**point(j))
            ax.text(value+.8,y,f"{value:.2f}%",va="center", fontsize=8.3)
    c.title(158, "B", "Gain in precision at five with DV-TDMTL")
    c.text(447, 158, "Gain [95% interval]", 8.4, True, "center")
    rows = []
    for model, label in models[:3]:
        values = []
        for ds in SETS:
            r = one(paired, dataset=ds, comparator_id=model, ranking_target="drug_centered", budget="top_5")
            values.append([100*r[k] for k in ("delta_precision","precision_CI95_low","precision_CI95_high")])
        rows.append((label,values))
    c.intervals(171, rows, (-1.5,15.8), [0,5,10,15], "Precision gain (percentage points)", 2, pitch=22, x=114)
    c.save(5)


if __name__ == "__main__":
    interaction()
    ablations()
    dependency()
    ranking()



