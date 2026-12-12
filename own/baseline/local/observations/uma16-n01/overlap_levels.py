"""Relate source-track RMS imbalance and seat separation to SRP-PHAT pair retrieval."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from analyze import BACK, END_GAP, reference
from paper_figures import DEFAULT_FONT, DEFAULT_NIGHT, HERE, read_csv, save, setup, title

BINS = [0, 3, 6, 12, 24, np.inf]
BIN_LABELS = ["0–3", "3–6", "6–12", "12–24", "≥24"]
YELLOW, BLUE = "#FCDA58", "#2781C5"


def track_power(path, ends, markers, slot):
    """Mean square of the digital playback over each marker-aligned acoustic window."""
    rate = (slot["end"]["frame"] - slot["start"]["frame"]) / (markers[1] - markers[0])
    relative = ends[:, None] - np.array([BACK, END_GAP]) - slot["start"]["frame"]
    with sf.SoundFile(path) as wav:
        bounds = np.rint((relative / rate + markers[0]) * wav.samplerate).astype(int)
        assert wav.channels == 1 and bounds.min() >= 0 and bounds.max() <= len(wav)
        power = np.empty(len(ends))
        first = 0
        while first < len(ends):
            offset = bounds[first, 0]
            stop = np.searchsorted(bounds[:, 0], offset + 8 * wav.samplerate)
            wav.seek(offset)
            x = wav.read(bounds[stop-1, 1] - offset)
            # PCM16 integer squares have an exact int64 prefix sum over these short blocks.
            pcm = np.rint(x * 32768).astype(np.int64)
            prefix = np.r_[0, np.cumsum(pcm * pcm)]
            a, b = (bounds[first:stop] - offset).T
            power[first:stop] = (prefix[b] - prefix[a]) / (b - a)
            first = stop
    return power


def episode(ep, prog, program_dir):
    qc = json.loads((ep/"qc.json").read_text())
    assert not json.loads((ep/"episode.json").read_text())["gains"]
    frames, scores = [], []
    for path in sorted((ep/"features").glob("uma16-*.h5")):
        with h5py.File(path) as h:
            assert h.attrs["version"] == "recover16-spatial10-v2"
            x = h["X"]
            k = list(json.loads(x.attrs["subsets_1based"])).index("FULL16")
            f = json.loads(x.attrs["features"]).index("srp_phat_score")
            scores.append(x[:,:,k,f])
            frames.append(h["capture_frame"][:])
    ends = np.concatenate(frames)
    ref, stable = reference(ends, prog, qc)
    all_scores = np.concatenate(scores)
    solo = stable & (ref.sum(axis=1)==1)
    solo_order = np.argsort(-all_scores[solo],axis=1,kind="stable")[:,:2]
    first_correct = np.isfinite(all_scores[solo]).all(axis=1) & ref[solo][np.arange(solo.sum()),solo_order[:,0]]
    distance = np.abs(solo_order[:,0]-solo_order[:,1])
    control = dict(episode=ep.name, single_windows=int(solo.sum()), first_correct=int(first_correct.sum()),
                   runner_up_adjacent=int(np.sum(first_correct & np.isin(distance,[1,9]))))
    take = stable & (ref.sum(axis=1)==2)
    ends, ref, score = ends[take], ref[take], all_scores[take]
    i, j = np.where(ref)[1].reshape(-1,2).T
    power = np.full(ref.shape, np.nan)
    for slot in qc["slots"]:
        k = int(slot["slot"][1:])-1
        active = ref[:,k]
        if active.any():
            pid = slot["participant"]
            markers = next(p["markers_s"] for p in prog["participants"] if p["id"]==pid)
            power[active,k] = track_power(program_dir/f"{pid}.flac", ends[active], markers, slot)
    high, low = np.nanmax(power,axis=1), np.nanmin(power,axis=1)
    with np.errstate(divide="ignore",invalid="ignore"):
        gap = 10*np.log10(high/low)
    ok = np.isfinite(score).all(axis=1)
    safe = np.where(np.isfinite(score), score, -np.inf)
    ranks = np.argsort(-safe,axis=1,kind="stable")
    first, second = ranks[:,:2].T
    dist = np.abs(np.arange(10) - first[:,None])
    excluded = (dist<=1) | (dist==9)
    alternative = np.argmax(np.where(excluded,-np.inf,safe),axis=1)
    row = np.arange(len(ref))
    return [dict(episode=ep.name, end_frame=int(ends[t]), seat_1=int(i[t]+1), seat_2=int(j[t]+1),
                 separation_deg=int(36*min(j[t]-i[t],10-(j[t]-i[t]))), level_gap_db=float(gap[t]),
                 energy_valid=int(ok[t]), top2=int(ok[t] and ref[t,first[t]] and ref[t,second[t]]),
                 exclude_neighbors=int(ok[t] and ref[t,first[t]] and ref[t,alternative[t]]))
            for t in row], control


def rate(rows, key):
    return 100*sum(r[key] for r in rows)/len(rows)


def draw(rows, out):
    fig, (a,b) = plt.subplots(1,2,figsize=(7.1,2.50), gridspec_kw={"width_ratios":[1.16,1]})
    fig.subplots_adjust(left=.076,right=.986,top=.86,bottom=.31,wspace=.35)
    for adj, color, marker, ls, label in [(True,YELLOW,"o","-","Adjacent (36°)"),
                                          (False,BLUE,"s","--","Nonadjacent (72–180°)")]:
        rr = [r for r in rows if (r["separation_deg"]==36)==adj]
        vals=[]
        for lo,hi in zip(BINS[:-1],BINS[1:]):
            group=[r for r in rr if lo<=r["level_gap_db"] and (r["level_gap_db"]<hi or np.isinf(hi))]
            vals.append(rate(group,"top2"))
            print(label,lo,len(group),f"{vals[-1]:.2f}")
        a.plot(range(5),vals,marker=marker,ls=ls,color=color,lw=1.6,ms=4.8,mec="black",mew=.7,label=label)
    a.set(xticks=range(5),xticklabels=BIN_LABELS,xlabel="Playback level difference (dB)",
          ylabel="Both seats in top 2 (%)",ylim=(-3,104),yticks=[0,25,50,75,100])
    title(a,"(a)  When does the second seat disappear?")
    fig.legend(*a.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.53,.007),ncol=2,columnspacing=1,handlelength=1.7,handletextpad=.35)
    for k,(adjacent,col,label) in enumerate([(True,YELLOW,"Adjacent"),(False,BLUE,"Nonadjacent")]):
        group=[r for r in rows if (r["separation_deg"]==36)==adjacent]
        heights=[rate(group,key) for key in ["top2","exclude_neighbors"]]
        x=np.arange(2)+(k-.5)*.28
        b.bar(x,heights,width=.23,color=col,edgecolor="black",lw=.8)
        for xx,yy in zip(x,heights):
            b.text(xx,max(yy,1)+2.1,f"{yy:.1f}",ha="center",fontsize=8)
        print(label,heights)
    b.set(xticks=[0,1],xticklabels=["Two highest\nscores","Exclude adjacent\ncandidates"], xlim=(-.46,1.46),
          ylim=(0,106),yticks=[0,25,50,75,100],ylabel="Both seats recovered (%)")
    title(b,"(b)  Excluding the first seat’s neighbors")
    save(fig,out,"uma16-overlap-levels")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--night",type=Path,default=DEFAULT_NIGHT)
    p.add_argument("--out",type=Path,default=HERE/"paper")
    p.add_argument("--font",type=Path,default=DEFAULT_FONT)
    args=p.parse_args()
    plan=json.loads((args.night/"plan.json").read_text())
    assert plan["rule"]=="none" and plan["A"]==plan["B"]
    program_dir=args.night.parent/"programs"/plan["source"]
    prog=json.loads((program_dir/"program.json").read_text())
    rows, controls=[], []
    old=read_csv("overlap-spacing.csv")
    for ep in sorted((args.night/"episodes").iterdir()):
        rr, control=episode(ep,prog,program_dir)
        controls.append(control)
        for prior in [r for r in old if r["episode"]==ep.name and r["subset"]=="FULL16"]:
            group=[r for r in rr if r["separation_deg"]==int(prior["nominal_separation_deg"])]
            assert len(group)==int(prior["ticks"]) and sum(r["top2"] for r in group)==int(prior["exact"])
        rows.extend(rr)
    assert len(rows)==14285
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/"overlap-level-windows.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (args.out/"single-talker-control.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(controls[0]));writer.writeheader();writer.writerows(controls)
    setup(args.font)
    draw(rows,args.out)
