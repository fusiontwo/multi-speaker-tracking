"""Paired word recovery for synchronized, speaker-attributed 16 kHz evaluation clips."""
import argparse
from collections import Counter, defaultdict
from ctypes import CDLL, c_uint
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
from rapidfuzz.distance import Levenshtein
import soundfile as sf

from common.file_hash import sha256_file
from evaluation.spatial import gcc_phat


def beamform(samples, channels, limit):
    """Integer-delay GCC-PHAT relative to the first selected mic, zero extension at endpoints."""
    x = samples[:, channels]
    delays = np.rint(gcc_phat(x, 16000, max_lag_samples=limit)*16000).astype(int)
    out = x[:,0].astype(np.float64)
    for ch, lag in enumerate(delays, 1):
        if lag > 0:
            out[:-lag] += x[lag:,ch]
        elif lag < 0:
            out[-lag:] += x[:lag,ch]
        else:
            out += x[:,ch]
    return (out / len(channels)).astype(np.float32), [0, *delays.tolist()]


def tokens(text):
    return [w for w in text.upper().split() if w not in {"<NOISE>", "<SPOKEN_NOISE>"}]


def align(reference, hypothesis):
    ops = Levenshtein.editops(reference, hypothesis)
    counts = Counter(o.tag for o in ops)
    hits = set(range(len(reference))) - {o.src_pos for o in ops if o.tag != "insert"}
    if len(ops) != len(reference)-len(hits)+counts["insert"]:
        raise ValueError("Edit alignment does not balance")
    return hits, counts


def validate(plan):
    rows = plan["rows"]
    if not 2 <= plan["subset_size"] < plan["channels"] or plan["sample_rate"]!=16000 or plan["max_lag_samples"]<1:
        raise ValueError("Require a fixed proper multichannel subset, lag bound and 16 kHz")
    if {r["split"] for r in rows}!={"dev","test"} or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Expected disjoint unique dev and test trials")
    for field in ("session", "group", "audio_sha256", "source_id"):
        by_split = [{r[field] for r in rows if r["split"]==s} for s in ("dev","test")]
        if not all(all(values) for values in by_split) or by_split[0] & by_split[1]:
            raise ValueError(f"Missing identity or cross-split overlap in {field}")
    if any(not r["speaker"] or not tokens(r["reference"]) for r in rows):
        raise ValueError("Empty speaker or reference")


def metrics(counts):
    c = dict(counts)
    for name in ("words","errors","insertions","substitutions","deletions","recovered","damaged","full_hits","utterances"):
        c.setdefault(name,0)
    c["WER_percent"] = 100*c["errors"]/c["words"]
    opportunities = c["words"]-c["full_hits"]
    c["recovery_percent_of_full_misses"] = 100*c["recovered"]/opportunities if opportunities else None
    c["damage_percent_of_full_hits"] = 100*c["damaged"]/c["full_hits"] if c["full_hits"] else None
    return c


def score(plan, trials, fixed, pairs):
    totals = defaultdict(Counter)
    speakers = defaultdict(lambda:defaultdict(Counter))
    costs = defaultdict(Counter)
    choices = {}
    for r in plan["rows"]:
        if r["split"]!="test":
            continue
        trial = trials[r["id"]]
        views = trial["views"]
        ref = tokens(r["reference"])
        start = time.perf_counter()
        errors = {p:Levenshtein.distance(ref,tokens(views[p]["text"])) for p in pairs}
        best = min(pairs, key=errors.__getitem__)
        select_s = time.perf_counter()-start
        choices[r["id"]] = best
        full_hits,_ = align(ref,tokens(views["full"]["text"]))
        for arm, key, candidates in (("Full-channel","full",["full"]),("Best Fixed Subset",fixed,[fixed]),
                                     ("Dynamic Oracle",best,pairs)):
            hits, ops = align(ref,tokens(views[key]["text"]))
            counts = dict(words=len(ref), errors=sum(ops.values()), insertions=ops["insert"],
                          deletions=ops["delete"], substitutions=ops["replace"], recovered=len(hits-full_hits),
                          damaged=len(full_hits-hits), full_hits=len(full_hits), utterances=1)
            totals[arm].update(counts)
            speakers[arm][r["speaker"]].update(counts)
            costs[arm].update(candidates=len(candidates), audio_seconds=r["frames"]/16000,
                              read_wall_s=trial["read_wall_s"], branch_wall_s=sum(views[p]["wall_s"] for p in candidates),
                              branch_cpu_s=sum(views[p]["cpu_s"] for p in candidates),
                              frontend_wall_s=sum(views[p]["frontend_wall_s"] for p in candidates),
                              asr_wall_s=sum(views[p]["asr_wall_s"] for p in candidates),
                              oracle_selection_wall_s=select_s if arm=="Dynamic Oracle" else 0.)
    for c in costs.values():
        c["warm_wall_s"]=c["branch_wall_s"]+c["read_wall_s"]+c["oracle_selection_wall_s"]
        c["warm_RTF"]=c["warm_wall_s"]/c["audio_seconds"]
    return dict(selected_per_utterance=choices, metrics={a:metrics(c) for a,c in totals.items()},
                per_speaker={a:{s:metrics(c) for s,c in rows.items()} for a,rows in speakers.items()}, test_cost=costs)


def decode_view(samples,channels,limit,model,vosk,libc):
    clock=time.perf_counter
    cpu=time.process_time()
    ts=clock()
    mono,lags=beamform(samples,channels,limit)
    pcm=np.rint(np.clip(mono,-1,32767/32768)*32768).astype("<i2").tobytes()
    mid=clock()
    libc.srand(2026)
    rec=vosk.KaldiRecognizer(model,16000)
    # One endpoint-free utterance. Read all endpoint results if feeding in chunks.
    parts=[]
    for off in range(0,len(pcm),8000):
        if rec.AcceptWaveform(pcm[off:off+8000]):
            parts.append(json.loads(rec.Result())["text"])
    parts.append(json.loads(rec.FinalResult())["text"])
    del rec
    end=clock()
    return dict(text=" ".join(" ".join(parts).split()),lags=lags,pcm_sha256=sha256(pcm).hexdigest(),
                    wall_s=end-ts,cpu_s=time.process_time()-cpu,frontend_wall_s=mid-ts,asr_wall_s=end-mid)


def main():
    import importlib.metadata as metadata
    import vosk
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","model","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--policy-only",choices=("full","fixed","oracle"))
    parser.add_argument("--calibration",type=Path,help="Completed calibration directory for a deployable fixed subset")
    args = parser.parse_args()
    if (args.policy_only=="fixed") != bool(args.calibration):
        parser.error("Fixed-policy timing requires its own calibration directory")
    plan = json.loads(args.manifest.read_text())
    validate(plan)
    args.output.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    clock = time.perf_counter
    def save(name, value):
        with (args.output/name).open("x") as f:
            json.dump(value,f,indent=2,allow_nan=False)
    full = tuple(range(plan["channels"]))
    subsets = list(combinations(full,plan["subset_size"]))
    channels = {",".join(map(str,subset)):subset for subset in subsets}
    pairs = list(channels)
    channels["full"]=full
    model_files={str(p.relative_to(args.model)):sha256_file(p) for p in sorted(args.model.rglob("*")) if p.is_file()}
    pin_path=Path(__file__).resolve().parents[1]/"configs/public_array_backend.json"
    pin=json.loads(pin_path.read_text())
    if (model_files!=pin["model_files"] or metadata.version("vosk")!=pin["vosk_version"] or
            sha256_file(Path(__file__).with_name("spatial.py"))!=pin["gcc_sha256"]):
        raise ValueError("Spatial frontend, Vosk engine or pinned English model differs")
    libc=CDLL(None)
    libc.srand.argtypes=[c_uint]
    libc.srand(2026)
    vosk.SetLogLevel(-1)
    ts=clock()
    model=vosk.Model(str(args.model))
    load_s=clock()-ts
    backend=dict(model_files=model_files, native_library_sha256=sha256_file(Path(vosk.__file__).with_name("libvosk.so")),
                 versions={p:metadata.version(p) for p in ("vosk","rapidfuzz","numpy","scipy","soundfile")},
                 python=platform.python_version(), host=platform.node(), processor=platform.machine(),
                 cpu=next((x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                           if x.startswith("model name")),None),
                 manifest_sha256=sha256_file(args.manifest), implementation_sha256=sha256_file(__file__),
                 gcc_sha256=sha256_file(Path(__file__).with_name("spatial.py")), device="CPU", seed=2026,
                 model_load_wall_s=load_s, reverse=args.reverse)
    save("backend.json",backend)
    if args.policy_only:
        fixed=None
        if args.calibration:
            provenance=json.loads((args.calibration/"backend.json").read_text())
            if any(provenance[k]!=backend[k] for k in ("manifest_sha256","model_files","gcc_sha256","native_library_sha256","versions")):
                raise ValueError("Calibration used a different dataset, runtime or backend")
            calibration=json.loads((args.calibration/"development_selection.json").read_text())
            dev=[r for r in plan["rows"] if r["split"]=="dev"]
            if (set(calibration["ids"])!={r["id"] for r in dev} or len(calibration["ids"])!=len(dev)
                    or set(calibration["errors"])!=set(pairs) or calibration["words"]!=sum(len(tokens(r["reference"])) for r in dev)):
                raise ValueError("Incomplete calibration")
            fixed=min(pairs,key=calibration["errors"].__getitem__)
            if fixed!=calibration["fixed"]:
                raise ValueError("Selection does not minimize development errors")
        trials={}
        cpu=time.process_time()
        warm=clock()
        for r in plan["rows"]:
            if r["split"]!="test":
                continue
            first=clock()
            p=Path(r["path"])
            if sha256_file(p)!=r["audio_sha256"]:
                raise ValueError("Changed test input")
            samples,rate=sf.read(p,dtype="float32",always_2d=True)
            if rate!=16000 or samples.shape!=(r["frames"],len(full)) or not np.isfinite(samples).all():
                raise ValueError("Unexpected sample clock or channels")
            keys=pairs if args.policy_only=="oracle" else [fixed if args.policy_only=="fixed" else "full"]
            views={k:decode_view(samples,channels[k],plan["max_lag_samples"],model,vosk,libc) for k in keys}
            if args.policy_only=="oracle":
                ref=tokens(r["reference"])
                choice=min(keys,key=lambda k:Levenshtein.distance(ref,tokens(views[k]["text"])))
            else:
                choice=keys[0]
            trials[r["id"]]=dict(choice=choice,views=views,wall_s=clock()-first)
        save("timing.json",dict(policy=args.policy_only,calibration_sha256=sha256_file(args.calibration/"development_selection.json")
                                if args.calibration else None, trials=trials, warm_wall_s=clock()-warm,
                                warm_cpu_s=time.process_time()-cpu,load_wall_s=load_s,until_report_s=clock()-start,
                                peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        return
    trials={}
    fixed=None
    with (args.output/"outputs.jsonl").open("x",buffering=1) as stream:
        for split in ("dev","test"):
            rows=[r for r in plan["rows"] if r["split"]==split]
            for r in (reversed(rows) if args.reverse else rows):
                p=Path(r["path"])
                if sha256_file(p)!=r["audio_sha256"]:
                    raise ValueError(f"Changed recording {p}")
                ts=clock()
                samples,rate=sf.read(p,always_2d=True,dtype="float32")
                read_s=clock()-ts
                if samples.shape!=(r["frames"],len(full)) or rate!=16000 or not np.isfinite(samples).all():
                    raise ValueError(f"Unexpected waveform {p}")
                views={}
                keys=pairs if split=="dev" else [*pairs,"full"]
                # Rotate order by stable trial identity to avoid always timing the full array last.
                n=int(sha256(r["id"].encode()).hexdigest()[:8],16)%len(keys)
                keys=keys[n:]+keys[:n]
                for key in (reversed(keys) if args.reverse else keys):
                    views[key]=decode_view(samples,channels[key],plan["max_lag_samples"],model,vosk,libc)
                trial=dict(id=r["id"],split=split,read_wall_s=read_s,views=views)
                trials[r["id"]]=trial
                print(json.dumps(trial),file=stream)
            if split=="dev":
                ts=clock()
                errors={p:sum(Levenshtein.distance(tokens(r["reference"]),tokens(trials[r["id"]]["views"][p]["text"]))
                              for r in rows) for p in pairs}
                fixed=min(pairs,key=errors.__getitem__)
                select_s=clock()-ts
                save("development_selection.json",dict(fixed=fixed,errors=errors,words=sum(len(tokens(r["reference"])) for r in rows),
                     tie_rule="first lexicographic channel tuple",ids=[r["id"] for r in rows],
                     candidates=len(pairs)*len(rows), selection_wall_s=select_s, search_wall_s=select_s+sum(
                         trials[r["id"]]["read_wall_s"]+sum(v["wall_s"] for v in trials[r["id"]]["views"].values()) for r in rows)))
    summary=score(plan,trials,fixed,pairs)
    summary.update(fixed=fixed, scope=plan["scope"],outputs_sha256=sha256_file(args.output/"outputs.jsonl"),
                   whole_run_wall_s=clock()-start,peak_process_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save("score.json",summary)
    print(fixed, {a:r["WER_percent"] for a,r in summary["metrics"].items()},flush=True)


if __name__ == "__main__":
    main()
