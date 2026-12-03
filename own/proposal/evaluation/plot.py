from pathlib import Path
import argparse
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from score import ROOT, OUT, GROUPS, MODELS

MODEL_LABELS = {
    "L": "Qwen3-4B-Instruct-2507\n(Language-only)",
    "S": "SRP-PHAT\n(Spatial-only)",
    "V": "ECAPA-TDNN\n(Acoustic-only)",
}
LABELS_30B = {**MODEL_LABELS, "L": "Qwen3-30B-A3B-Instruct-2507\n(Language-only)"}
CURRENT_RESULTS = OUT / "lsv-30b"
FRONTIER_RESULTS = OUT / "lsv-frontier"
FRONTIER_LABELS = {**LABELS_30B, "Astra": "GPT-6.2 Astra\n(Language-only)"}
FRONTIER_VERIFICATION = ROOT / "llm-only/frontier/results/verification.json"
ARCHIVED_30B = ROOT / "llm-only/comparison-30b/results/original-30b/figures"
FIGURE_STEMS = ("motivation", "error_increase", "error_overlap", "der", "miss", "cpwer")
COLORS = {"L": "#DE8429", "S": "#3981B5", "V": "#37935D", "Astra": "#8653A1"}
GROUP_COUNT_LABEL = "n = Number of evaluation utterances in each group"
FONT_FAMILY = "Times New Roman"
local_font = Path(sys.prefix) / "share/fonts/Times.TTF"
if local_font.is_file():
    font_manager.fontManager.addfont(local_font)
font_manager.findfont(FONT_FAMILY, fallback_to_default=False)
plt.rcParams.update({"font.size":8,"font.family":FONT_FAMILY,"pdf.fonttype":42,"svg.fonttype":"path","svg.hashsalt":"lsv-attribution",
                     "axes.linewidth":.8,"axes.edgecolor":"black","axes.facecolor":"white",
                     "figure.facecolor":"white","xtick.labelsize":8,
                     "ytick.labelsize":8,"axes.labelsize":8,"legend.fontsize":8})

def add_panel_key(ax, note_text=GROUP_COUNT_LABEL, model_labels=MODEL_LABELS, *, interpretation=None):
    handles = [Patch(facecolor=COLORS[m], edgecolor="black", linewidth=.65,
                     label=model_labels[m]) for m in model_labels]
    legend = ax.legend(handles=handles, loc="upper right", ncols=len(handles), frameon=True,
                       fancybox=False, shadow=False, facecolor="white", edgecolor="black",
                       framealpha=1, borderpad=.45, borderaxespad=.55,
                       handlelength=1.1, handletextpad=.45, columnspacing=1.3)
    legend.get_frame().set_linewidth(.65)
    for label in legend.get_texts():
        label.set_multialignment("center")
    first_tick = ax.get_xticklabels()[0]
    if interpretation:
        # Keep the descriptive note clear of the group names and counts.
        tallest_tick = max(ax.get_xticklabels(), key=lambda tick: tick.get_text().count("\n"))
        ax.annotate(interpretation, xy=(0, 0), xycoords=(ax.transAxes, tallest_tick), xytext=(0, -4),
                    textcoords="offset points", ha="left", va="top", fontsize=7,
                    color="#404040", annotation_clip=False)
    else:
        ax.annotate("↓ Lower is better", xy=(0, 0), xycoords=(ax.yaxis.label, first_tick), xytext=(1, 1),
                    textcoords="offset points", ha="left", va="bottom", fontsize=7,
                    color="#245b92", annotation_clip=False)
    note = ax.annotate(note_text, xy=(1, 0), xycoords=legend,
                       xytext=(0, -3), textcoords="offset points", ha="right", va="top")
    renderer = ax.figure.canvas.get_renderer()
    # Keep confidence interval caps below the panel annotations.
    note_bottom = note.get_window_extent(renderer).y0 - renderer.points_to_pixels(4)
    available = ax.transAxes.inverted().transform((0, note_bottom))[1]
    low, high = ax.get_ylim()
    needed = low + (ax.dataLim.ymax - low) / available
    if needed > high:
        ax.set_ylim(low, needed)

def save(fig,stem,destination):
    for ext in ["pdf","svg","png"]:
        metadata={"pdf":{"CreationDate":None},"svg":{"Date":None},"png":{}}[ext]
        fig.savefig(destination/f"{stem}.{ext}",dpi=400,bbox_inches="tight",pad_inches=.035,metadata=metadata)
    plt.close(fig)

def bars(table,delta=False,metric=None,*,model_labels,destination):
    groups=list(GROUPS)[int(delta):]
    group_step = .78
    x = np.arange(len(groups)) * group_step
    width = 6.55 if len(model_labels)==4 else (4.9 if delta else 5.45)
    fig,ax=plt.subplots(figsize=(width,1.85 if metric=="Miss" else 2.7))
    spacing = .66 / len(model_labels)
    labels=[]
    for i,g in enumerate(groups):
        n=table.loc[table.group==g,"n"].iloc[0]
        title=g.removesuffix(" (proxy)").replace(" Ambiguity","\nAmbiguity").replace(" Utterances","\nUtterances")
        count = f"{int(n):,}" if pd.notna(n) else "N/A"
        labels.append(f"{title}\n(n={count})")
        if pd.isna(n) or n==0:
            ax.text(x[i],.44,"Unrated" if pd.isna(n) else "No members",ha="center",va="center",transform=ax.get_xaxis_transform(),fontsize=8)
    for i,m in enumerate(model_labels):
        color=COLORS[m]
        rows=table[table.model==m].set_index("group").loc[groups]
        good=rows.n.to_numpy()>0
        field="rate" if metric else ("delta_pp" if delta else "sae")
        val=rows[field].to_numpy()[good]; mid=x[good]+(i-(len(model_labels)-1)/2)*spacing
        lo=rows["delta_low" if delta else "low"].to_numpy()[good]
        hi=rows["delta_high" if delta else "high"].to_numpy()[good]
        ax.bar(mid,val,.615/len(model_labels),color=color,edgecolor="black",linewidth=.65,zorder=2)
        # Draw absolute percentile endpoints even if the point falls outside the interval.
        ax.vlines(mid,lo,hi,color="black",linewidth=.85,zorder=3)
        for lim in [lo,hi]:ax.hlines(lim,mid-.035,mid+.035,color="black",linewidth=.85,zorder=3)
        if metric:
            zero=val==0
            ax.scatter(mid[zero],val[zero],s=15,facecolor=color,edgecolor="black",linewidth=.5,
                       zorder=4,clip_on=False)
    ax.set_xticks(x,labels);ax.set_xlim(x[0]-group_step/2,x[-1]+group_step/2)
    if delta: ax.axhline(0,color="black",linewidth=.7)
    elif metric=="cpWER":
        ax.set_ylim(0,max(100,np.ceil(table.high.max()/10)*10))
    else: ax.set_ylim(0,100)
    if metric:
        ax.set_ylabel(f"{metric} (%)")
    else:
        ax.set_ylabel("SAE change from All (pp)" if delta else "Speaker Attribution Error (%)")
    interpretation = None
    if delta:
        interpretation = "+ higher error rate than All    /    − lower error rate than All"
    if metric=="Miss" and table.rate.eq(0).all():
        ax.text(.5,.5,"0% in every group",transform=ax.transAxes,ha="center",va="center")
        ax.set_yticks([0,50,100])
        interpretation = "Annotated boundaries · every segment received a speaker ID"
    add_panel_key(ax,model_labels=model_labels,interpretation=interpretation)
    if len(model_labels)==4 and not delta and metric in (None,"DER","Miss") and ax.get_ylim()[1]>100:
        ax.set_yticks(np.arange(0,101,20))
    ax.tick_params(direction="out",length=3)
    save(fig,metric.lower() if metric else ("error_increase" if delta else "motivation"),destination)

def error_overlap(pairs,*,model_labels,destination):
    expanded = "first_model" in pairs
    fig,ax=plt.subplots(figsize=(7.05 if expanded else 4.9,2.35 if expanded else 1.95))
    members = list(zip(pairs.first_model,pairs.second_model)) if expanded else [tuple(pair) for pair in pairs.pair]
    x = np.arange(len(pairs))
    width = .55
    # One Jaccard value per pair. Use its two legend colors side by side.
    for side, offset in enumerate([-.25, .25]):
        ax.bar(x + offset * width, pairs.jaccard_pct, width=width/2,
               color=[COLORS[pair[side]] for pair in members], linewidth=0)
    bars_=ax.bar(x,pairs.jaccard_pct,color="none",edgecolor="black",linewidth=.7,width=width)
    pair_rates = [f"{row.jaccard_pct:.2f}% ({row.intersection}/{row.union})"
                  for row in pairs.itertuples(index=False)]
    ax.bar_label(bars_,labels=pair_rates,padding=2,fontsize=8)
    names = {"L": "Qwen 30B" if expanded else "Language", "S": "Spatial", "V": "Acoustic", "Astra": "Astra"}
    joiner = " +\n" if expanded else " + "
    pair_labels = [f"{joiner.join(names[m] for m in pair)}\n(n={n:,})" for pair,n in zip(members,pairs.union)]
    ax.set_xticks(range(len(pair_labels)), pair_labels)
    ax.set_ylim(0,100);ax.set_ylabel("Error-set Jaccard (%)")
    add_panel_key(ax, "n = Utterances with at least one model error\n"
                  "Jaccard (%) = 100 × (Both wrong / At least one wrong)",
                  model_labels,interpretation="↑ More shared errors")
    save(fig,"error_overlap",destination)

def render(results, destination, labels):
    data=pd.read_csv(results/"metrics.csv")
    pairs=pd.read_csv(results/"error_overlap.csv")
    extra=pd.read_csv(results/"oracle_metrics.csv")
    destination.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        stage=Path(tmp)
        options=dict(model_labels=labels,destination=stage)
        bars(data,**options)
        bars(data,True,**options)
        error_overlap(pairs,**options)
        for metric,table in extra.groupby("metric",sort=False):
            bars(table,metric=metric,**options)
        expected={f"{stem}.{ext}" for stem in FIGURE_STEMS for ext in ("pdf","svg","png")}
        assert {p.name for p in stage.iterdir()}==expected
        for path in stage.iterdir():
            path.replace(destination/path.name)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--study", choices=["frontier","30b","4b"])
    parser.add_argument("--destination", type=Path, help="Directory for the six exported figures")
    args=parser.parse_args()
    study = args.study or ("frontier" if FRONTIER_VERIFICATION.exists() else "30b")
    if study=="4b":
        render(OUT,args.destination or OUT/"regenerated-4b-figures",MODEL_LABELS)
    elif study=="frontier":
        render(FRONTIER_RESULTS,args.destination or ROOT/"figures",FRONTIER_LABELS)
    else:
        target=OUT/"regenerated-30b-figures" if FRONTIER_VERIFICATION.exists() else ROOT/"figures"
        render(CURRENT_RESULTS,args.destination or target,LABELS_30B)
