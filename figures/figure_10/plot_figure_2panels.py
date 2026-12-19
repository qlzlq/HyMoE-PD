# -*- coding: utf-8 -*-
"""
Figure 11 v4:
  (a) bubble matrix, y-axis labels = event period dates; size-legend title vertical like colorbar
  (b) flood annular: R/RMSE/MAE/KGE  (HyMoE-PD vs HBV2 vs XAJ2)
  (c) non-flood annular: R/RMSE/MAE/KGE  (HyMoE-PD vs HBV1 vs XAJ1)
  (d) overall annular: R/RMSE/MAE/KGE/FHV/FLV  (HyMoE-PD vs Mean vs Seasonal)
FHV/FLV per Kling-style functional indices (high 2% / low 30% segments).
"""
from __future__ import annotations

import csv, statistics, sys
from collections import defaultdict
from datetime import date
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Circle

ATTACH = Path("figure_11"); PROJECT = Path("figure_11")
sys.path.insert(0, str(ATTACH))
import metrics_viz

metrics_viz.METRIC_THEORETICAL_BOUNDS.update({
    "FHV": (None, None, False), "FLV": (None, None, False),
})

FONT_FAMILY = ["Times New Roman", "DejaVu Serif", "serif"]
TITLE_SIZE = 18; AXIS_LABEL_SIZE = 14; TICK_LABEL_SIZE = 13
LEGEND_SIZE = 12; CBAR_SIZE = 11; SPINE_COLOR = "#666666"
DPI = 300; FIG_SIZE = (15.5, 13)
DOT_SIZE_SCALE = 0.68; DOT_LEGEND_SIZES = [200, 400, 600, 800]

# Panel layout: a is left column, b/c/d right column
PANEL_A = [0.10, 0.53, 0.30, 0.41]
PANEL_B = [0.50, 0.53, 0.42, 0.41]
PANEL_C = [0.05, 0.06, 0.40, 0.42]
PANEL_D = [0.50, 0.06, 0.42, 0.42]
# legend block right next to panel A
CBAR_A = [0.42, 0.75, 0.02, 0.16]
CBAR_CX = 0.43
SIZE_TITLE_Y = 0.63
SIZE_TITLE_X = 0.49
SIZE_BUBBLE_Y0 = 0.68
SIZE_ROW_DY = 0.035
SIZE_NUM_X = 0.445
LEG_AXES = [0.415, 0.55, 0.03, 0.16]

mpl.rcParams.update({
    "font.family": FONT_FAMILY, "font.serif": FONT_FAMILY,
    "axes.unicode_minus": False, "font.size": LEGEND_SIZE,
    "axes.titlesize": TITLE_SIZE, "axes.labelsize": AXIS_LABEL_SIZE,
    "xtick.labelsize": TICK_LABEL_SIZE, "ytick.labelsize": TICK_LABEL_SIZE,
    "legend.fontsize": LEGEND_SIZE,
})

ANNULAR_METRICS_BCD = ["R", "RMSE", "KGE", "MAE", "MAPE"]
ANNULAR_METRICS_D = ["R", "RMSE", "KGE", "MAE", "MAPE"]
METRIC_DISPLAY = {"R": "r", "RMSE": "RMSE", "NSE": "NSE", "KGE": "KGE",
                  "MAE": "MAE", "MAPE": "MAPE", "FHV": "FHV", "FLV": "FLV"}
MODEL_DISPLAY = {"HyMoE-PD": "HyMoE-PD", "HBV1": "HBV1", "HBV2": "HBV2",
                 "XAJ1": "XAJ1", "XAJ2": "XAJ2", "Mean": "Mean", "Seasonal": "Seasonal"}


def read_csv(p):
    with open(p, encoding="utf-8-sig") as f: return list(csv.DictReader(f))


def is_flood_season(d):
    return (d.month == 4 and d.day >= 15) or (5 <= d.month <= 9) or (d.month == 10 and d.day <= 15)


def calc_functional(obs, pred, HIGH_FLOW=0.02, LOW_FLOW=0.70):
    """Kling-style FHV (high 2%) and FLV (low 30%, log-space)."""
    obs = np.asarray(obs, float); pred = np.asarray(pred, float)
    n = obs.size
    if n <= 0: return np.nan, np.nan
    desc = np.argsort(-obs)
    # FHV
    H = int(np.floor(HIGH_FLOW * (n + 1)))
    fhv = np.nan
    if H >= 1:
        top = desc[:H]
        denom = np.sum(obs[top])
        if denom != 0:
            fhv = float((np.sum(pred[top] - obs[top]) / denom) * 100.0)
    # FLV
    r_start = int(np.ceil(LOW_FLOW * (n + 1)))
    if r_start < 1: r_start = 1
    low = desc[r_start - 1:]
    flv = np.nan
    if low.size > 0:
        y_l = obs[low]; yh_l = pred[low]
        eps = 1e-9
        y_l_c = np.maximum(y_l, eps); yh_l_c = np.maximum(yh_l, eps)
        sum_pred = np.sum(np.log(yh_l_c) - np.log(max(yh_l[-1], eps)))
        sum_obs = np.sum(np.log(y_l_c) - np.log(max(y_l[-1], eps)))
        denom_flv = sum_obs
        if denom_flv != 0:
            flv = float(-(sum_pred - sum_obs) / denom_flv * 100.0)
    return fhv, flv


def calc_metrics(obs, pred):
    obs = np.asarray(obs, float); pred = np.asarray(pred, float)
    m = ~np.isnan(obs) & ~np.isnan(pred); obs, pred = obs[m], pred[m]
    r = float(np.corrcoef(obs, pred)[0,1])
    rmse = float(np.sqrt(np.mean((obs-pred)**2)))
    mae = float(np.mean(np.abs(obs-pred)))
    nse = float(1 - np.sum((obs-pred)**2)/np.sum((obs-obs.mean())**2))
    kge = float(1 - np.sqrt((r-1)**2 + (pred.std()/obs.std()-1)**2 + (pred.mean()/obs.mean()-1)**2))
    mape = float(np.mean(np.abs((obs-pred)/np.where(obs==0, np.nan, obs)))*100)
    fhv, flv = calc_functional(obs, pred)
    return {"R":r,"RMSE":rmse,"NSE":nse,"KGE":kge,"MAE":mae,"MAPE":mape,
            "FHV":fhv,"FLV":flv}


def compute_metric_frames():
    """Average predictions across all 4 folds (same test period 2021), then compute metrics."""
    fp = read_csv(ATTACH/"four_fold_predictions.csv")
    test_all = [r for r in fp if r["split"]=="test"]
    by_time = defaultdict(list)
    for r in test_all:
        by_time[r["forecast_time"]].append(r)
    dates_sorted = sorted(by_time.keys())
    def avg_col(times, col):
        return np.array([np.mean([float(r[col]) for r in by_time[t]]) for t in times])
    obs = avg_col(dates_sorted, "observed_flow")
    pred_hymoe = avg_col(dates_sorted, "predicted_flow")
    exp = {
        "HBV1": avg_col(dates_sorted, "Hbv410x-0_prediction"),
        "HBV2": avg_col(dates_sorted, "Hbv410fx-1_prediction"),
        "XAJ1": avg_col(dates_sorted, "Xaj410x-2_prediction"),
        "XAJ2": avg_col(dates_sorted, "Xaj410fx-3_prediction"),
    }
    dates = [date.fromisoformat(t) for t in dates_sorted]
    fm = np.array([is_flood_season(d) for d in dates])
    mean4 = (exp["HBV1"]+exp["HBV2"]+exp["XAJ1"]+exp["XAJ2"])/4.0
    seasonal = np.where(fm, (exp["HBV2"]+exp["XAJ2"])/2.0, (exp["HBV1"]+exp["XAJ1"])/2.0)
    def row(n,o,p,m=None):
        mm = np.ones(len(o),bool) if m is None else m
        return {"Model":n, **calc_metrics(o[mm],p[mm])}
    f_overall = pd.DataFrame([row("HyMoE-PD",obs,pred_hymoe),
                              row("Mean",obs,mean4),
                              row("Seasonal",obs,seasonal)])
    f_flood = pd.DataFrame([row("HyMoE-PD",obs,pred_hymoe,fm),
                            row("HBV2",obs,exp["HBV2"],fm),
                            row("XAJ2",obs,exp["XAJ2"],fm)])
    f_nonflood = pd.DataFrame([row("HyMoE-PD",obs,pred_hymoe,~fm),
                               row("HBV1",obs,exp["HBV1"],~fm),
                               row("XAJ1",obs,exp["XAJ1"],~fm)])
    f_all = pd.DataFrame([row(k,obs,v) for k,v in exp.items()] +
                        [row("Mean",obs,mean4), row("Seasonal",obs,seasonal),
                         row("HyMoE-PD",obs,pred_hymoe)])
    pd.concat([f_all.assign(Scope="All"),
               f_flood.assign(Scope="FloodSeason"),
               f_nonflood.assign(Scope="NonFloodSeason")],
              ignore_index=True).to_csv(PROJECT/"metrics_recomputed.csv", index=False, encoding="utf-8-sig")
    return f_overall, f_flood, f_nonflood


def find_events(mean_obs, thr=555.0):
    above = [d for d in sorted(mean_obs) if mean_obs[d] > thr]
    ev, cur, prev = [], [], None
    for d in above:
        dd = date.fromisoformat(d)
        if prev is None or (dd-prev).days == 1: cur.append(d)
        else:
            if cur: ev.append(cur)
            cur = [d]
        prev = dd
    if cur: ev.append(cur)
    return ev


def load_dotplot_data():
    fp = read_csv(ATTACH/"four_fold_predictions.csv")
    obs_d, pred_d = defaultdict(list), defaultdict(list)
    exp_d = defaultdict(lambda: defaultdict(list))
    for r in fp:
        if r["split"]=="test":
            d = r["forecast_time"]
            obs_d[d].append(float(r["observed_flow"]))
            pred_d[d].append(float(r["predicted_flow"]))
            for c in ["Hbv410x-0_prediction","Hbv410fx-1_prediction","Xaj410x-2_prediction","Xaj410fx-3_prediction"]:
                exp_d[c][d].append(float(r[c]))
    mean_obs = {d: statistics.mean(v) for d,v in obs_d.items()}
    mean_pred = {d: statistics.mean(v) for d,v in pred_d.items()}
    mean_exp = {c:{d:statistics.mean(v) for d,v in dd.items()} for c,dd in exp_d.items()}
    e2m = {"Hbv410x-0_prediction":"HBV1","Hbv410fx-1_prediction":"HBV2",
           "Xaj410x-2_prediction":"XAJ1","Xaj410fx-3_prediction":"XAJ2"}
    models = ["HyMoE-PD","XAJ2","XAJ1","HBV2","HBV1","Mean","Seasonal"]
    evs = find_events(mean_obs); evs.sort(key=lambda e: -max(mean_obs[d] for d in e))
    ps = {m: mean_exp[c] for c,m in e2m.items()}
    ps["HyMoE-PD"] = mean_pred
    ps["Mean"] = {d: statistics.mean([mean_exp[c][d] for c in mean_exp]) for d in mean_pred}
    ps["Seasonal"] = {}
    for d in mean_pred:
        dd = date.fromisoformat(d)
        if is_flood_season(dd):
            ps["Seasonal"][d] = (mean_exp["Hbv410fx-1_prediction"][d]+mean_exp["Xaj410fx-3_prediction"][d])/2
        else:
            ps["Seasonal"][d] = (mean_exp["Hbv410x-0_prediction"][d]+mean_exp["Xaj410x-2_prediction"][d])/2
    rows = []
    peak_date_map = {}
    for ei,e in enumerate(evs,1):
        opd = max(e, key=lambda d: mean_obs[d])
        peak_date_map[f"E{ei}"] = opd
        period = f"{e[0]}~{e[-1]}"
        pm = {m: max(ps[m][d] for d in e) for m in models}
        for m in models:
            ppd = max(e, key=lambda d: ps[m][d])
            tg = (date.fromisoformat(ppd)-date.fromisoformat(opd)).days
            rows.append({"event":f"E{ei}","period":period,"peak":opd,"model":m,
                         "gap":round(pm[m]-mean_obs[opd],1),"time_gap":tg})
    df = pd.DataFrame(rows)
    df["term"] = pd.Categorical(df["event"], categories=df["event"].drop_duplicates()[::-1], ordered=True)
    df["group"] = pd.Categorical(df["model"], categories=models, ordered=True)
    return df, models


def draw_dotplot(ax, df, models, ax_leg, letter):
    x = df["group"].cat.codes.to_numpy(); y = df["term"].cat.codes.to_numpy()
    gap = df["gap"].to_numpy(); tg = df["time_gap"].to_numpy()
    sizes = np.abs(gap)*DOT_SIZE_SCALE
    mt = float(np.abs(tg).max()) or 1.0
    sc = ax.scatter(x,y,s=sizes,c=tg,cmap="coolwarm",norm=Normalize(-mt,mt),
                    edgecolors="#333",linewidth=0.6,alpha=0.95)
    ev_order = df["event"].drop_duplicates().tolist()
    period_map = df.drop_duplicates("event").set_index("event")["peak"].to_dict()
    # y labels: "E1 (0505)" using peak date MMDD
    ylabels = []
    for e in ev_order[::-1]:
        pk = period_map[e]  # YYYY-MM-DD
        mmdd = pk[5:7] + pk[8:10]
        ylabels.append(f"{e} ({mmdd})")
    ax.set_xticks(np.arange(len(models))); ax.set_xticklabels(models, rotation=20, ha="right", fontsize=11)
    ax.set_yticks(np.arange(len(ev_order))); ax.set_yticklabels(ylabels, fontsize=11)
    ax.grid(True, axis="both", linestyle="-", linewidth=0.8, color="#d9d9d9")
    ax.set_axisbelow(True)
    ax.set_xlim(-0.5,len(models)-0.5); ax.set_ylim(-0.5,len(ev_order)-0.5)
    for sp in ax.spines.values(): sp.set_linewidth(1.1); sp.set_color(SPINE_COLOR)
    ax.set_ylabel("Flood event (period)")
    ax.text(0.03,0.97,letter,transform=ax.transAxes,fontsize=16,fontweight="bold",
            va="top",ha="left",bbox=dict(facecolor="white",edgecolor="none",pad=1.5))
    # colorbar
    cax = fig.add_axes(CBAR_A); cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("Peak time gap (days)", rotation=90, labelpad=10, fontsize=CBAR_SIZE)
    st = mt/2
    cbar.set_ticks([-mt,-st,0,st,mt])
    cbar.set_ticklabels([f"{-mt:.0f}",f"{-st:.0f}","0",f"{st:.0f}",f"{mt:.0f}"])
    cbar.ax.tick_params(labelsize=TICK_LABEL_SIZE-4)
    # size legend: bubbles stacked directly under colorbar, aligned to colorbar center
    for i,val in enumerate(DOT_LEGEND_SIZES):
        yf = SIZE_BUBBLE_Y0 - i*SIZE_ROW_DY
        ax_leg.scatter([CBAR_CX],[yf], s=val*DOT_SIZE_SCALE, color="0.35", edgecolors="none", transform=fig.transFigure)
        fig.text(SIZE_NUM_X, yf, str(val), ha="left", va="center", fontsize=CBAR_SIZE)
    # vertical title, right of numbers, aligned with colorbar label
    fig.text(SIZE_TITLE_X, SIZE_TITLE_Y, "Peak magnitude gap (m³/s)",
             rotation=90, ha="center", va="center", fontsize=CBAR_SIZE)


def draw_annular(ax, frame, metrics, letter):
    sub = frame[["Model"]+[m for m in metrics if m in frame.columns]].copy()
    norm = metrics_viz.normalize_metrics(sub)
    mcols = [c for c in norm.columns if c != "Model"]
    names = norm["Model"].tolist()
    mc, nc = len(mcols), len(names)
    sw = 2*np.pi/mc; mg = sw*0.05
    bw = (sw-mg)/nc*0.82
    inner = 0.1; bar_h = 0.85
    outer = inner + bar_h + 0.90
    metric_r = inner + bar_h + 0.62
    mcolors = list(metrics_viz.build_color_list(mc))
    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1); ax.set_ylim(0, outer)
    ax.text(0.03,0.97,letter,transform=ax.transAxes,fontsize=16,fontweight="bold",
            va="top",ha="left",bbox=dict(facecolor="white",edgecolor="none",pad=1.5))
    ax.set_xticks([])
    ax.set_yticks(inner + np.linspace(0,1,6)*bar_h)
    ax.set_yticklabels(["","","","","","1"], fontsize=TICK_LABEL_SIZE)
    ax.set_rlabel_position(0); ax.grid(color="0.88", linewidth=0.8)
    ax.add_artist(Circle((0,0), inner, transform=ax.transData._b, color="white", zorder=10))
    ax.text(0,0,"0",ha="center",va="center",fontsize=TICK_LABEL_SIZE,zorder=11)
    for mi,met in enumerate(mcols):
        sa = mi*sw; ea = sa+sw; ca = (sa+ea)/2
        ax.bar(ca, outer-inner, width=sw, bottom=inner, color="none",
               edgecolor="0.80", linewidth=0.9, align="center", zorder=1)
        bang = np.linspace(sa+mg/2+bw/2, ea-mg/2-bw/2, nc)
        # model names stacked radially: each at its own r level to avoid same-circle crowding
        radial_offsets = [0.30, 0.30, 0.30]
        for idx,(ang,nm,rv) in enumerate(zip(bang,names,norm[met])):
            h = float(rv)*bar_h
            if not np.isfinite(h): h = 0
            ax.bar(ang, h, width=bw, bottom=inner, color=mcolors[mi],
                   edgecolor="0.35", linewidth=1.0, alpha=0.95, zorder=3)
            lr = inner + bar_h + radial_offsets[idx]
            ax.text(ang, lr, MODEL_DISPLAY.get(nm, nm), rotation=0, ha="center", va="center",
                    fontsize=10, fontweight="bold", color="0.25", zorder=12)
        ax.text(ca, metric_r, METRIC_DISPLAY.get(met, met), rotation=0, rotation_mode="anchor",
                ha="center", va="center", fontsize=AXIS_LABEL_SIZE, fontweight="heavy",
                color=mcolors[mi], zorder=13)

def main():
    global fig
    df, models = load_dotplot_data()
    df.to_csv(PROJECT/"flood_events_2021_test.csv", index=False, encoding="utf-8-sig")
    f_ov, f_fl, f_nf = compute_metric_frames()
    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
    axA = fig.add_axes(PANEL_A)
    axB = fig.add_axes(PANEL_B, projection="polar")
    axC = fig.add_axes(PANEL_C, projection="polar")
    axD = fig.add_axes(PANEL_D, projection="polar")
    axL = fig.add_axes(LEG_AXES); axL.axis("off")
    axL.set_xlim(0,1); axL.set_ylim(0,1); axL.set_autoscale_on(False)
    draw_dotplot(axA, df, models, axL, "(a)")
    draw_annular(axB, f_fl, ANNULAR_METRICS_BCD, "(b)")
    draw_annular(axC, f_nf, ANNULAR_METRICS_BCD, "(c)")
    draw_annular(axD, f_ov, ANNULAR_METRICS_D, "(d)")
    out = PROJECT/"figure_2panels_bubble_metrics.png"
    fig.savefig(out, dpi=DPI); plt.close(fig)
    print("saved:", out)
    print("\n=== Overall (All) metrics ===")
    print(pd.read_csv(PROJECT/"metrics_recomputed.csv").query("Scope=='All'").to_string(index=False))


if __name__ == "__main__":
    main()
