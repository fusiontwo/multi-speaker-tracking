"""Show unique/shared turn recovery and the cost of replacing the baseline output."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import pandas as pd


def main():
    root = Path("results/recovery_oracle/notsofar_sc_array/reaudit")
    out = Path("results/figures/local_closeout/notsofar_oracle_audit")
    actions = pd.read_csv(root/"actions.csv")
    patterns = pd.read_csv(root/"exclusive_patterns.csv", dtype={"pattern":str})
    patterns = patterns[patterns.pattern!="000"].sort_values("turns", ascending=False)
    pretty = {"plaza_nsd":"Plaza NSD", "rock_sc":"Rockfall SC", "rock_nsd":"Rockfall NSD"}
    short = ["P", "R", "N"]
    labels = [" + ".join(s for s,b in zip(short,key) if b=="1") for key in patterns.pattern]
    plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","pdf.fonttype":42,"svg.fonttype":"none",
                         "svg.hashsalt":"notsofar-oracle-audit","axes.spines.top":False,"axes.spines.right":False})
    fig,(left,right) = plt.subplots(1,2,figsize=(7.1,3.0),layout="constrained",gridspec_kw={"width_ratios":[.94,1.3]})
    for ax in (left,right):
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.grid(axis="x",color="#dce0e1",linewidth=.6)
        ax.set_axisbelow(True)
    left.set_title("(a)  Recovery intersections",loc="left",fontsize=9.5,fontweight="semibold")
    bars=left.barh(labels,patterns.turns,color=["#37687c" if "+" in l else "#8db3bd" for l in labels],height=.61)
    left.bar_label(bars,padding=3,fontsize=7.5)
    left.invert_yaxis()
    left.set_xlim(0,660)
    left.set_xlabel("Initially missed turns recovered")
    left.xaxis.set_major_locator(MultipleLocator(200))
    right.set_title("(b)  Gross recovery and damage",loc="left",fontsize=9.5,fontweight="semibold")
    y = range(len(actions))
    damage = right.barh(y,-actions.damage,height=.48,color="#ad5a41",label="Damaged")
    gains = right.barh(y,actions.recovered,height=.48,color="#26707a",label="Recovered")
    right.bar_label(damage,fmt="%d",padding=3,fontsize=7)
    right.bar_label(gains,fmt="%d",padding=3,fontsize=7)
    right.set_yticks(list(y),[f"{s}  {pretty[a]}" for s,a in zip(short,actions.action)])
    right.tick_params(axis="y",labelsize=7.5)
    right.axvline(0,lw=.7,color="#38454a")
    right.set_xlim(-2080,1030)
    right.set_xlabel("Change in reference-turn coverage (turns)")
    right.xaxis.set_major_locator(MultipleLocator(800))
    right.invert_yaxis()
    right.legend(loc="lower center",bbox_to_anchor=(.51,-.49),ncol=2,frameon=False)
    for ext,meta in {"pdf":{"CreationDate":None,"ModDate":None},"svg":{"Date":None},"png":{}}.items():
        fig.savefig(out.with_suffix("."+ext),dpi=450,metadata=meta,bbox_inches="tight",pad_inches=.055)
    plt.close(fig)
    pd.concat([patterns.assign(panel="intersection"),actions.assign(panel="balance")],ignore_index=True).to_csv(out.with_suffix(".csv"),index=False)
    out.with_suffix(".caption.txt").write_text("Matched NOTSOFAR test turns across 80 meetings and two arrays per meeting. Left, each initially missed turn enters exactly one nonempty success pattern. P, R and N denote Plaza NSD, Rockfall SC and Rockfall NSD. Of 10,268 initial misses, 780 reached 50% coverage of the reference speaker with at least one action. Right, positive counts are recoveries from below 5% to at least 50%; negative counts are previously covered turns falling below 50%, among 8,040 initially covered turns. The baseline and speaker association are anchored to Plaza SC throughout. Counts use the frozen historical floating-point scoring rule.\n")


if __name__=="__main__":main()
