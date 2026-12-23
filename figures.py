"""Render the three report exhibits from saved CSV files, with no model fitting."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import MaxNLocator
import pandas as pd
import numpy as np

DATA = Path(__file__).resolve().parent / "results"
OUT = DATA / "figures"
OUT.mkdir(exist_ok=True, parents=True)
fonts = {f.name for f in font_manager.fontManager.ttflist}
preferred = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei", "PingFang SC")
font = next((s for s in preferred if s in fonts), "DejaVu Sans")
def label(zh, en):
    return zh if font != "DejaVu Sans" else en

INK, BLUE, GREEN, AMBER, RED, PURPLE = "#142F44", "#2662A4", "#008172", "#CD7923", "#B54A47", "#74569B"
plt.rcParams.update({"font.family": font, "font.size": 10.5, "text.color": INK,
    "axes.labelcolor": INK, "axes.unicode_minus": False, "xtick.color": "#485E71",
    "ytick.color": "#485E71", "axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.edgecolor":"#C8D2D9","lines.solid_capstyle":"round"})

def axis(ax, frame, column, ticks, ylabel):
    xlim = ticks[0], ticks[-1]
    ax.set_xlim(xlim)
    ax.set_xticks(ticks, pd.to_datetime(frame[column]).dt.strftime("%H:%M").iloc[ticks])
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(length=0, pad=6)
    ax.set_ylabel(ylabel, labelpad=9)
    ax.grid(axis="y",color="#DFE6EA",lw=.75)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0.,1.015), frameon=False,
              ncol=5, borderaxespad=0, handlelength=2.25, columnspacing=1.5)

def write(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=240, facecolor="white")
    plt.close(fig)

def power(ax, frame, many=False):
    ax.plot(frame.SeasonalNaive, color=AMBER, lw=1.9, ls="--", label="SeasonalNaive")
    ax.plot(frame.AutoRidge, color=BLUE, lw=1.9, label="AutoRidge")
    if many:
        ax.plot(frame.DirectRidge, color=PURPLE, lw=1.7, ls="-.", label="DirectRidge")
        ax.plot(frame.ExtraTrees, color=GREEN, lw=2.0, label="ExtraTrees")
    ax.plot(frame.y, color=INK, lw=2.4, label=label("实测功率","Actual"))

def q1():
    df = pd.read_csv(DATA / "q1/window.csv")
    assert len(df)==96
    fig,ax=plt.subplots(figsize=(9.4,3.32))
    fig.subplots_adjust(left=.085, right=.966, bottom=.13, top=.84)
    power(ax, df)
    i = 48
    ax.plot([i,i],[df.y[i], df.SeasonalNaive[i]],c="#889BA4",lw=1.3,ls=":")
    for col,c in [("y",INK),("SeasonalNaive",AMBER),("AutoRidge",BLUE)]:
        ax.scatter(i, df[col][i], s=33, c=c, edgecolor="white", lw=.8,zorder=5)
    axis(ax,df,"ds",[0,16,32,48,64,80,95],label("功率（原始尺度）","Power (raw scale)"))
    write(fig,"q1_window")

def q2():
    df=pd.read_csv(DATA/"q2/case.csv")
    fig,axes=plt.subplots(2,figsize=(9.4,5.1))
    fig.subplots_adjust(left=.1, right=.963, bottom=.081, top=.91, hspace=.58)
    ax=axes[0]
    ax.plot(df.prev_ghi, color=AMBER, lw=1.65, ls="--",label=label("前日实测","Previous day"))
    ax.plot(df.forecast_ghi, color=GREEN, lw=2, label=label("当日预报","Forecast"))
    ax.plot(df.actual_ghi, color=INK, lw=2.25, label=label("当日实测","Actual"))
    power(axes[1],df,True)
    for a,kind in zip(axes,[label("辐照度（原始尺度）","Irradiance"),label("功率（原始尺度）","Power")]):
        for i in (43,55):
            a.axvline(i, color=RED, ls=":",lw=1.25,alpha=.95,zorder=0)
        axis(a,df,"ds",[13,23,33,43,55,65,75],kind)
    write(fig,"q2_failure")

def q3():
    df=pd.read_csv(DATA/"q3/predictions.csv")
    c=df[(df.site=="C") & (df.time.str.startswith("2025-12-15"))].reset_index(drop=True)
    assert len(c)==96
    fig,ax=plt.subplots(figsize=(9.4,3.))
    fig.subplots_adjust(left=.09, right=.965, bottom=.14,top=.82)
    ax.plot(c.OriginalRidge,c=AMBER,ls="--",lw=1.95,label=label("原版岭回归","Original Ridge"))
    ax.plot(c.Proposed,c=GREEN,lw=2.15,label=label("相似日校正","Calibrated"))
    ax.plot(c.actual_mw,c=INK,lw=2.25,label=label("实测功率","Actual"))
    axis(ax,c,"time",[24,32,40,48,56,64,72,80],label("功率（MW）","Power (MW)"))
    write(fig,"q3_site_C")

if __name__ == "__main__":
    q1()
    q2()
    q3()
    print(f"Figures written to {OUT} ({font})")
