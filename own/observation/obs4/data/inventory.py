"""Read-only local speech inventory. Run with env own, from obs4."""

from pathlib import Path as P
from collections import Counter
import soundfile as sf
import json, gzip, re, zipfile, xml.etree.ElementTree as et, subprocess
import numpy as np

base = P(__file__).resolve().parents[4]
own = base / "own"
s = P.home() / "speech-official-XyMSS1/data"
b = P.home() / "baseline-backup-20261125-zHoBz4/snapshot/data_external"
a = next(own.glob("acoustic-spatial*/data"))
D = {}


def read(p):
    return json.loads(p.read_bytes())


def init(key, root):
    files = Counter(p.suffix for p in root.rglob("*") if p.is_file())
    D[key] = dict(
        path=str(root),
        files=sum(files.values()),
        extensions=files,
        records={},
        errors={},
    )
    return D[key]


def audio(d, path):
    try:
        with sf.SoundFile(path) as f:
            t = len(f)
            f.seek(t // 2)
            data = f.read(min(320, t - t // 2), dtype="float32")
            assert data.size and np.isfinite(data).all()
            return (t, f.samplerate, f.channels)
    except Exception as e:
        d["errors"][str(path)] = repr(e)


def add(d, key, paths, labels=None, expected=None):
    sizes = [audio(d, p) for p in paths]
    if (
        not sizes
        or not all(sizes)
        or (expected and expected != len(sizes))
        or len(set(sizes)) != 1
    ):
        d["errors"][key] = str(sizes)
        return
    n, fs, ch = sizes[0]
    r = d["records"][key] = dict(seconds=n / fs, fs=fs, channels=ch * len(paths))
    if labels is not None:
        events = []
        for st, en, sp in labels:
            st = max(0, float(st))
            en = min(float(en), n / fs)
            if sp and en > st:
                events.extend([(st, 1, sp), (en, -1, sp)])
        end = ov = active = 0
        c = Counter()
        for t, sgn, sp in sorted(events):
            ov += (t - end) * (len(c) > 1)
            active += (t - end) * bool(c)
            end = t
            c[sp] += sgn
            if c[sp] == 0:
                del c[sp]
        r.update(
            segments=len(events) // 2,
            speaker_ids=sorted({z[2] for z in events}),
            speech_union_s=active,
            overlap_s=ov,
        )
    return r


def rttm(p):
    return [
        (float(q[3]), float(q[3]) + float(q[4]), q[7])
        for q in map(str.split, p.read_text().splitlines())
        if q and q[0] == "SPEAKER"
    ]


def save():
    for k, d in D.items():
        rec = list(d["records"].values())
        sec = sum(r["seconds"] for r in rec)
        d.update(
            n=len(rec),
            hours=sec / 3600,
            fs=sorted({r["fs"] for r in rec}),
            channels=sorted({r["channels"] for r in rec}),
            speakers=len({x for r in rec for x in r.get("speaker_ids", [])}) or None,
            overlap_percent=100 * sum(r["overlap_s"] for r in rec) / sec
            if sec and all("overlap_s" in r for r in rec)
            else None,
        )
    P("data/inventory.json").write_text(json.dumps(D, ensure_ascii=False, indent=1))


for split in ["train-clean-100", "dev-clean", "test-clean"]:
    path = (
        s
        / ("libri-verified" if split == "test-clean" else "librispeech-spatex-train")
        / "LibriSpeech"
        / split
    )
    d = init("LS " + split, path)
    speakers = set()
    sec = 0
    trans = {
        l.split()[0]
        for p in path.glob("*/*/*.trans.txt")
        for l in p.read_text().splitlines()
        if l.strip()
    }
    d["transcripts"] = len(trans)
    for p in sorted(path.glob("*/*/*.flac")):
        r = add(d, p.stem, [p])
        if r:
            r["speaker_ids"] = [p.stem.partition("-")[0]]
            r["transcript"] = p.stem in trans
save()
path = base / "ICSI"
d = init("ICSI", path)
with zipfile.ZipFile(path / "annotations/ICSI_original_transcripts.zip") as z:
    for p in sorted((path / "Signals").glob("*/*.wav")):
        m = p.parent.name
        root = et.fromstring(z.read(f"transcripts/{m}.mrt"))
        r = add(
            d,
            m,
            [p],
            [
                (q.get("StartTime"), q.get("EndTime"), q.get("Participant"))
                for q in root.iter("Segment")
            ],
        )
        channels = []
        for f in sorted(p.parent.glob("chan*.sph")):
            with f.open("rb") as fp:
                hdr = fp.read(1024)
            channels.append(
                [
                    int(re.search(field + b" -i (\\d+)", hdr)[1])
                    for field in (b"sample_count", b"sample_rate")
                ]
            )
        r["sph"] = len(channels)
        r["sph_sizes"] = sorted(set(map(tuple, channels)))
        if not channels or len(channels) != len(list(root.iter("Channel"))):
            d["errors"][m] = "channel count vs metadata"
    d["sample_sph_bytes"] = len(
        subprocess.check_output(
            [
                path / "tools/sph2pipe-2.5/sph2pipe",
                "-t",
                "0:0.1",
                "-f",
                "raw",
                path / "Signals/Bmr031/chan0.sph",
            ]
        )
    )
for name, root, pat, labels in [
    ("AliMeeting", s / "alimeeting-far-8ch", "*.wav", b / "alimeeting_test/alignment"),
    ("AISHELL4", s / "aishell4/test", "wav/*.flac", s / "aishell4/test/TextGrid"),
]:
    d = init(name, root)
    d["annotation_root"] = str(labels)
    for p in sorted(root.glob(pat)):
        m = p.stem.partition("_MS")[0]
        add(d, m, [p], rttm(labels / (m + ".rttm")))
for name, root in [
    ("AMI SDM", s / "ami"),
    ("AMI ES2004a", base / "ami-test-data/amicorpus/ES2004a"),
    ("AMI ES2008a", base / "practice/datasets/ami_meeting_corpus/amicorpus/ES2008a"),
]:
    d = init(name, root)
    xm = base / "ami-test-data/amicorpus/ami_public_manual_1.6.2"
    d["annotation_root"] = str(xm)
    for p in sorted(root.rglob("*.Array1-01.wav")):
        m = p.name.split(".")[0]
        labels = []
        meeting = et.parse(xm / "corpusResources/meetings.xml").find(
            f".//meeting[@observation='{m}']"
        )
        agents = (
            {
                sp.get("nxt_agent"): sp.get("global_name")
                for sp in meeting.iter("speaker")
            }
            if meeting is not None
            else {}
        )
        for xml in sorted((xm / "segments").glob(m + ".*.segments.xml")):
            sp = xml.name.split(".")[1]
            labels.extend(
                [
                    (
                        q.get("transcriber_start"),
                        q.get("transcriber_end"),
                        agents.get(sp) or m + sp,
                    )
                    for q in et.parse(xml).iter("segment")
                    if q.get("transcriber_start") and q.get("transcriber_end")
                ]
            )
        add(d, m, sorted(p.parent.glob(m + ".Array*.wav")), labels)
path = base / "practice/datasets/libri_css/exp/data-orig/for_release"
d = init("LibriCSS", path)
utt = set()
for p in sorted(path.glob("*/*/record/raw_recording.wav")):
    m = p.parents[1]
    rows = [
        l.split()
        for l in (m / "transcription/meeting_info.txt").read_text().splitlines()[1:]
        if l.strip()
    ]
    utt.update(x[3] for x in rows)
    add(d, m.name, [p], [(x[0], x[1], x[2]) for x in rows])
d["unique_source_ids"] = len(utt)
d["test_clean_reused"] = len(set(D["LS test-clean"]["records"]) & utt)
save()
for split in ("train_set", "dev_set", "eval_set"):
    root = (
        own
        / (
            "data/notsofar/raw/benchmark-datasets"
            if split == "eval_set"
            else "proposal/data/supplement"
        )
    ) / split
    d = init("NOTSOFAR " + split, root)
    d["absent"] = []
    for p in sorted(root.glob("*/*/*/gt_transcription.json")):
        m = p.parent
        ch = m / "mc_plaza_0"
        if not ch.exists():
            ch = (
                own
                / "observation/obs3/assets/notsofar/benchmark-datasets"
                / p.parent.relative_to(root.parent)
                / "mc_plaza_0"
            )
        if not ch.exists():
            d["absent"].append(m.name)
            continue
        rows = read(p)
        rec = add(
            d,
            m.name,
            sorted(ch.glob("ch*.wav")),
            [(q["start_time"], q["end_time"], q["speaker_id"]) for q in rows],
            7,
        )
        if rec:
            rec["array"] = str(ch)
for split in ("val", "test"):
    path = a / "RealMAN"
    d = init("RealMAN " + split, path / split)
    for q in read(path / "selected_manifest.json"):
        if q["split"] != split:
            continue
        f = path / q["filename"]
        r = add(d, f.stem, sorted(f.parent.glob(f.stem + "_CH*.flac")), expected=32)
        if r:
            r.update(speaker_ids=[q["speaker"]], state=q["state"], room=q["room"])
for split in ("dev", "eval"):
    path = s / "locata" / split
    d = init("LOCATA " + split, path)
    for p in sorted(path.rglob("audio_array_benchmark2.wav")):
        r = add(d, str(p.parent.parent.relative_to(path)), [p])
        vad = []
        for q in p.parent.glob("VAD_benchmark2*.txt"):
            v = np.fromstring(q.read_text().split("\n", 1)[1], sep=" ", dtype=np.int16)
            vad.append(v)
        if r and vad and all(len(x) == round(r["seconds"] * r["fs"]) for x in vad):
            r.update(
                overlap_s=float((np.sum(vad, axis=0) > 1).sum() / r["fs"]),
                sources=len(vad),
            )
        else:
            d["errors"][str(p)] = "VAD alignment"
for name, root, pat in [
    ("WOLF", base / "wolf-dataset", "*/audio/*_array1.wav"),
    ("RSL2019", s / "public-audio-cache/rsl2019", "*.wav"),
    ("SPATEX", s / "spatex-official-testsets-e644e84", "**/mixture/*.wav"),
    ("VoxConverse", s / "public-audio-cache/voxconverse", "*.flac"),
    ("AVA-AVD", s / "ava-avd", "*.flac"),
    ("MSDWild", b / "msdwild_few_val", "**/*.wav"),
    ("RAMC", b / "magicdata_ramc", "**/*.wav"),
    ("ArrayDPS", s / "arraydps", "**/mix.wav"),
    ("MIRD", s / "mird", "__none__"),
    ("CHiME6", base / "practice/datasets/chime-6", "**/*.wav"),
]:
    d = init(name, root)
    for p in sorted(root.glob(pat)):
        files = sorted(p.parent.glob("*_array*.wav")) if name == "WOLF" else [p]
        add(d, str(p.relative_to(root)), files)
save()
for root in sorted((base / "uma16-data-gen/data").glob("N*")):
    d = init(root.name, root)
    source = read(root / "plan.json")["source"]
    prog = read(root.parent / "programs" / source / "program.json")
    d["source"] = source
    labels = [
        (x[0], x[1], q["id"])
        for q in prog["participants"]
        for x in q["segments_s"]
        if x[2]
    ]
    d["qc"] = {}
    for qc in sorted(root.glob("episodes/*/qc.json")):
        m = qc.parent
        q = read(qc)
        d["qc"][m.name] = q["verdict"]
        if q["verdict"] != "pass":
            continue
        paths = sorted(m.glob("uma*.wv"))
        sizes = []
        for p in paths:
            info = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "stream=sample_rate,channels,duration",
                        "-of",
                        "json",
                        p,
                    ]
                )
            )["streams"][0]
            assert info["channels"] == 16 and int(info["sample_rate"]) == 16000
            sizes.append(round(float(info["duration"]) * 16000))
        if paths:
            assert (
                len(
                    subprocess.check_output(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-threads",
                            "1",
                            "-i",
                            paths[0],
                            "-t",
                            "0.01",
                            "-f",
                            "s16le",
                            "-",
                        ]
                    )
                )
                == 5120
            )
        if not sizes or abs(sum(sizes) - q["capture_frames"]) > 1:
            d["errors"][m.name] = [sum(sizes), q["capture_frames"]]
            continue
        r = add(
            d,
            m.name,
            [
                root.parent
                / "programs"
                / source
                / (prog["participants"][0]["id"] + ".flac")
            ],
            labels,
        )
        r.update(
            seconds=prog["content_len_s"], fs=16000, channels=16, raw_frames=sum(sizes)
        )
        if (m / "unzipped_16channel").is_dir():
            t = [audio(d, p) for p in sorted(m.glob("unzipped_16channel/*.wav"))]
            r["unzipped"] = len(t) == 16 and set(t) == {(sum(sizes), 16000, 1)}
save()
for k, d in D.items():
    print(
        k,
        d["files"],
        d["n"],
        round(d["hours"], 4),
        d["fs"],
        d["channels"],
        d["speakers"],
        d["overlap_percent"],
        len(d["errors"]),
        len(d.get("absent", [])),
    )
path = s / "ava-avd/benchmark-excerpts"
d = init("AVA excerpts", path)
for p in sorted(path.glob("*.wav")):
    add(d, p.stem, [p])
path = s / "manifests-diar"
d = init("LibriMix recipes", path)
for p in sorted(path.glob("libri[23]*.jsonl.gz")):
    seen = set()
    n = ok = 0
    for line in gzip.open(p):
        n += 1
        sources = set(re.findall(r'"source": "([^"]+)"', line.decode()))
        seen.update(sources)
        if sources and all(P(x).is_file() for x in sources):
            ok += 1
    d[p.name] = dict(
        total=n,
        sources_resolved=ok,
        n_paths=len(seen),
        missing_paths=sum(not P(x).is_file() for x in seen),
    )
save()
