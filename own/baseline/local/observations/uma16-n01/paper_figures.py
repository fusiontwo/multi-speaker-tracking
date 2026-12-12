"""Draw the paper figures for the N01 replay observations."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager, rcParams
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import soundfile as sf

from analyze import BACK, END_GAP, FS, SUBSETS, reference

HERE = Path(__file__).resolve().parent
DEFAULT_FONT = HERE.parents[3] / "proposal/evaluation/.venv/share/fonts/Times.TTF"
DEFAULT_NIGHT = HERE.parents[4] / "uma16-data-gen/data/N01_2026-11-25"
LABELS = ["Inner 4", "Corner 4", "Spread 8", "Full 16"]
PALETTES = {"paper": ["#FCDA58", "#2781C5", "#F9716E", "#32A5F6"],
            "proposal": ["#8653a1", "#de8429", "#37935d", "#3981b5"],
            "alternative": ["#77675d", "#bd5133", "#4497a1", "#24486d"]}
SHAPES = ["s", "D", "^", "o"]


def setup(font):
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    if family != "Times New Roman":
        raise ValueError(f"Expected Times New Roman, found {family}")
    rcParams.update({"font.family": family, "font.size": 8, "axes.labelsize": 8,
                     "axes.titlesize": 9, "axes.linewidth": .8, "lines.linewidth": .8,
                     "axes.edgecolor": "black", "axes.labelpad": 2,
                     "axes.spines.top": True, "axes.spines.right": True,
                     "axes.spines.bottom": True, "axes.spines.left": True,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.width": .8, "ytick.major.width": .8,
                     "xtick.major.pad": 2, "ytick.major.pad": 2, "legend.fontsize": 7.5,
                     "legend.frameon": False, "pdf.fonttype": 42, "savefig.facecolor": "white"})


def panel_legend(ax, *, loc, **kwargs):
    style = dict(frameon=True, fancybox=False, framealpha=1, facecolor="white",
                 edgecolor="black", borderpad=.32, labelspacing=.25,
                 handlelength=1.25, handletextpad=.45, columnspacing=.9)
    legend = ax.legend(loc=loc, **(style | kwargs))
    legend.get_frame().set_linewidth(.8)
    return legend


def title(ax, s):
    txt = ax.set_title(s, loc="left", pad=5)
    txt.set_path_effects([pe.withStroke(linewidth=.20, foreground="black")])


def read_csv(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def percent(rows, key):
    return 100 * sum(int(r[key]) for r in rows) / sum(int(r["ticks"]) for r in rows)


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png", dpi=320)
    plt.close(fig)


def overview(out, colors):
    raw = read_csv("raw-delay.csv")
    runs = [r for r in read_csv("seat-retrieval.csv") if r["speakers"] == "2"]
    pairs = read_csv("overlap-spacing.csv")
    fig, (a,b,c) = plt.subplots(1, 3, figsize=(7.10, 2.40), gridspec_kw={"width_ratios":[1.05,.91,1.12]})
    fig.subplots_adjust(left=.075, right=.988, top=.87, bottom=.305, wspace=.49)
    for i, seat in enumerate(sorted({r["slot"] for r in raw}), start=1):
        group = [r for r in raw if r["slot"] == seat]
        obs = np.array([float(r["observed_us"]) for r in group])
        lo, m, hi = np.percentile(obs, [10, 50, 90])
        a.errorbar(i-.13, m, yerr=[[m-lo],[hi-m]], fmt="o", color="black", markersize=3,
                   capsize=1.6, elinewidth=.8, label="Measured" if i==1 else None)
        a.plot(i+.13, float(group[0]["nominal_us"]), marker="x", ms=4, color="#2781C5",
               linestyle="none", label="Geometry" if i==1 else None)
    a.axhline(0,color="#9A9A9A",lw=.55,zorder=0)
    a.set(xticks=range(1,10), xlim=(.5,9.5), ylim=(-590,590), yticks=[-500,-250,0,250,500],
          xlabel="Playback seat", ylabel="Delay, mic 2 − mic 9 (µs)")
    title(a,"(a)  Single-talker delay")
    handles, labels = a.get_legend_handles_labels()
    a.legend(handles[::-1], labels[::-1], loc="upper center", bbox_to_anchor=(.5,-.29),
             ncol=2, columnspacing=.7, handlelength=1.1, handletextpad=.3)
    for i,(subset,col) in enumerate(zip(SUBSETS, colors)):
        group = [r for r in runs if r["subset"]==subset]
        v = [percent(group,key) for key in ["exact","first_active"]]
        b.plot([i,i],v,color=col,linewidth=1.05)
        b.scatter(i,v[0],s=21,facecolor=col,edgecolor="black",linewidth=.65,zorder=3)
        b.scatter(i,v[1],s=21,facecolor="white",edgecolor="black",linewidth=.8,zorder=3)
    b.set(xlim=(-.5,3.5), xticks=range(4), xticklabels=[s.replace(" ","\n") for s in LABELS],
          ylim=(0,106), yticks=[0,25,50,75,100], ylabel="Correct windows (%)")
    title(b,"(b)  Two-talker retrieval")
    marks = [Line2D([],[],ls="",marker="o",ms=4,mfc=f,mec="black",mew=.8) for f in ["white","black"]]
    b.legend(marks,["Either at rank 1","Both in top 2"],ncol=1,loc="upper center",
             bbox_to_anchor=(.5,-.26),handletextpad=.3,labelspacing=.15,borderaxespad=0)
    for k,(subset,col) in enumerate(zip(SUBSETS, colors)):
        degrees = [36,72,108,144,180]
        accuracy = [percent([r for r in pairs if r["subset"]==subset and int(r["nominal_separation_deg"])==deg],
                            "exact") for deg in degrees]
        c.plot(degrees, accuracy, color=col, ls=["-", "--", "-.", ":"][k], marker=SHAPES[k], ms=3.4, mec="black", mew=.45, label=LABELS[k])
    c.set(xticks=degrees, xlim=(29,187), ylim=(-3,104), yticks=[0,25,50,75,100],
          ylabel="Both seats in top 2 (%)", xlabel="Seat separation (°)")
    title(c,"(c)  Effect of seat separation")
    c.legend(loc="upper center",bbox_to_anchor=(.50,-.30),ncol=2,columnspacing=.8,
             handlelength=1.5,handletextpad=.3,borderaxespad=0,labelspacing=.2)
    save(fig,out,"uma16-seat-localization")


def load_example(night):
    ep = night / "episodes/A1"
    plan = json.loads((night / "plan.json").read_text())
    program_dir = night.parent / "programs" / plan["source"]
    prog = json.loads((program_dir / "program.json").read_text())
    qc = json.loads((ep / "qc.json").read_text())
    scores, frames = [], []
    for path in sorted((ep/"features").glob("uma16-*.h5")):
        with h5py.File(path) as h:
            x = h["X"]
            k = list(json.loads(x.attrs["subsets_1based"])).index("FULL16")
            f = json.loads(x.attrs["features"]).index("srp_phat_score")
            scores.append(x[:,:,k,f].astype(float))
            frames.append(h["capture_frame"][:])
    score, ends = np.concatenate(scores), np.concatenate(frames)
    ref, stable = reference(ends, prog, qc)
    # Select by the annotation only, irrespective of signal levels or localization outcome.
    mask = stable & (ref.sum(1)==2)
    seat_codes = np.where(mask,ref @ (1 << np.arange(10)),0)
    cuts = np.r_[0, np.flatnonzero((np.diff(seat_codes)!=0) | (np.diff(ends)!=1600))+1, len(ends)]
    candidates = []
    for start, stop in zip(cuts[:-1], cuts[1:]):
        if seat_codes[start]:
            seats = np.flatnonzero(ref[start])
            gap = seats[1]-seats[0]
            if min(gap,10-gap) >= 2:
                candidates.append((start,stop))
    start, stop = max(candidates,key=lambda pair:pair[1]-pair[0])
    seats = np.flatnonzero(ref[start])
    score, ends = score[start:stop], ends[start:stop]
    levels = []
    for seat in seats:
        slot = next(s for s in qc["slots"] if s["slot"]==f"S{seat+1:02d}")
        person = next(p for p in prog["participants"] if p["id"]==slot["participant"])
        rate = (slot["end"]["frame"]-slot["start"]["frame"])/np.diff(person["markers_s"])[0]
        def program_seconds(offset):
            return (ends-offset-slot["start"]["frame"])/rate + person["markers_s"][0]
        with sf.SoundFile(program_dir / (person["id"]+".flac")) as wav:
            idx = np.rint(np.column_stack([program_seconds(BACK), program_seconds(END_GAP)])*wav.samplerate).astype(int)
            wav.seek(idx[0,0])
            audio = wav.read(idx[-1,1]-idx[0,0])
            levels.append([10*np.log10(max(np.mean(audio[a-idx[0,0]:b-idx[0,0]]**2),1e-15)) for a,b in idx])
    return seats+1, ends, score, levels


def example(night, out):
    seats, ends, score, levels = load_example(night)
    t = (ends-ends[0])/FS
    fig,(a,b) = plt.subplots(2,1,sharex=True,figsize=(3.45,3.48),gridspec_kw={"height_ratios":[1,2.15]})
    fig.subplots_adjust(left=.15,right=.815,bottom=.175,top=.89,hspace=.42)
    for i,s in enumerate(seats):
        a.plot(t,levels[i],color=["#FCDA58","#2781C5"][i],ls=["-","--"][i],lw=1.5,label=f"S{s:02d}")
    a.set_ylabel("RMS (dBFS)")
    a.legend(loc="center left",bbox_to_anchor=(1.015,.5),borderaxespad=0,handlelength=1.05,handletextpad=.3)
    title(a,"(a)  Source playback levels")
    cmap=LinearSegmentedColormap.from_list("score", ["white","#D4E6F3","#2781C5"])
    cmap.set_bad("#FDE3E2")
    assert np.nanmin(score) >= 0 and np.nanmax(score) <= 1
    m=b.imshow(score.T, origin="lower", aspect="auto", extent=[t[0]-.05,t[-1]+.05,.5,10.5],
               cmap=cmap,vmin=0,vmax=1,interpolation="nearest")
    for s in seats:
        for edge in [-.46,.46]:
            b.axhline(s+edge,color="#404040",ls="--",lw=.8)
    valid=np.all(np.isfinite(score),axis=1)
    order=np.argsort(-score[valid],axis=1,kind="stable")+1
    for i,marker in enumerate(["o","x"]):
        b.plot(t[valid],order[:,i],ls="",marker=marker,ms=2.9,color="black",
               markerfacecolor="white",mew=.65,
               path_effects=[pe.Stroke(linewidth=1.35,foreground="white"),pe.Normal()])
    b.set(yticks=range(1,11),yticklabels=[str(i) for i in range(1,11)],ylabel="Playback seat",
          xlabel="Time from first window end (s)",xlim=(t[0]-.05,t[-1]+.05))
    title(b,"(b)  Full-array SRP-PHAT score")
    marks=[Line2D([],[],ls="",marker="o",ms=3.5,color="black",mfc="white"),
           Line2D([],[],ls="",marker="x",ms=4,color="black"),
           Line2D([],[],ls="--",lw=.8,color="#404040")]
    b.legend(marks,["Rank 1","Rank 2","Active seat edges"],ncol=3,loc="upper center",
             bbox_to_anchor=(.5,-.28),handlelength=1.2,handletextpad=.3,columnspacing=1,borderaxespad=0)
    cb=b.inset_axes([1.035,.04,.045,.92])
    bar=fig.colorbar(m,cax=cb,ticks=[0,.5,1],format="%g")
    bar.set_label("SRP-PHAT",labelpad=1)
    bar.ax.tick_params(labelsize=7,width=.6,length=1.5,pad=1)
    save(fig,out,"uma16-overlap-example")
    order=np.argsort(-score[valid],axis=1,kind="stable")[:,:2]+1
    both=np.all(np.isin(order,seats),axis=1)
    print(f"A1 capture frames {ends[0]}–{ends[-1]}, seats {seats.tolist()}, "
          f"{len(ends)} ticks, {valid.sum()} valid, {both.sum()} both correct")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font",type=Path,default=DEFAULT_FONT)
    parser.add_argument("--night",type=Path,default=DEFAULT_NIGHT)
    parser.add_argument("--out",type=Path,default=HERE/"paper")
    parser.add_argument("--palette",choices=PALETTES,default="paper")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    setup(args.font)
    overview(args.out,PALETTES[args.palette])
    example(args.night,args.out)
