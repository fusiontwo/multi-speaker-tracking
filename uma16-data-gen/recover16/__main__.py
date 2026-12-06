"""RECOVER-16 nightly capture (see README.md).

  python -m recover16 build                  prepare every night: playback programs + A/B plans (silent)
  python -m recover16 run [--date D]         nightly entry point (systemd timer 01:00, and at boot to resume)
  python -m recover16 check                  silent: list speakers, 3 s of UMA-16 idle levels
  python -m recover16 probe                  AUDIBLE: every speaker plays a short sweep + noise
  python -m recover16 restore DIR            rebuild the original capture WAVs of every WavPack chunk under DIR
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import tempfile
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import design, features, program, qc, rig

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "nights.json").read_text())
DATA = ROOT / "data"


def now():
    return dt.datetime.now()


def log(d, msg):
    line = f"[{now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(d / "night.log", "a") as f:
        f.write(line + "\n")


def night_dir(n):
    return DATA / f"N{n['night']:02d}_{n['date']}"


def build():
    """Rank every ICSI meeting (sources.json), build each source's program once, freeze every night's plan."""
    DATA.mkdir(exist_ok=True)
    (DATA / "sources.json").write_text(json.dumps(program.rank(), indent=1))
    seen = set()  # speakers of the earlier nights
    for n in CFG["nights"]:
        pdir = DATA / "programs" / n["source"]
        if not (pdir / "program.json").exists():
            program.build(CFG["sources"][n["source"]], pdir)
        prog = json.loads((pdir / "program.json").read_text())
        before, seen = seen, seen | {q["id"] for q in prog["participants"]}
        try:
            p = design.plan(n, prog, before)
            p |= {k: n.get(k, 0) for k in ("date", "source", "title", "uma_rotation_deg")}  # manifest of the setup
        except Exception as e:  # noqa: BLE001 - report and keep preparing the other nights
            print(f"N{n['night']:02d} PLAN FAILED: {e!r}")
            continue
        night_dir(n).mkdir(parents=True, exist_ok=True)
        (night_dir(n) / "plan.json").write_text(json.dumps(p, indent=1))
        print(f"N{n['night']:02d} {n['date']} {n['source']:<7} {p['rule']:<17} targets {p['targets']} refs {p['refs']} "
              f"B changes {p['B_changed_s']} {p.get('move_at_s', '')}")


def do_probe(d, az0):
    spk = rig.speakers()
    problems = rig.prepare(spk)
    k = len(list(d.glob("probe-*"))) + 1
    p = qc.probe(d / f"probe-{k}", spk, az0)
    p["problems"] += problems
    log(d, f"probe-{k}: " + ", ".join(f"{r['slot']}={r['usb']} az {r['az']} snr {r['snr_db']} start {r['start_offset_ms']:+} ms"
                                      + (f" (delayed {r['delay_frames'] / rig.FS_SPK * 1e3:.1f} ms)" if r["delay_frames"] else "")
                                      for r in p["speakers"])
        + f" | UMA idle {min(p['idle_dbfs'])}..{max(p['idle_dbfs'])} dBFS | problems {p['problems']}")
    return p, f"probe-{k}"


def slot_changes(nd, probe):
    """Speakers that map to another slot than in the last probe of an earlier night (UMA rotation check)."""
    last = [p for p in sorted(DATA.glob("N*/probe-*/probe.json")) if p.parent.parent != nd][-1:]
    old = {r["usb"]: r["slot"] for f in last for r in json.loads(f.read_text())["speakers"]}
    return sum(old.get(r["usb"], r["slot"]) != r["slot"] for r in probe["speakers"])


def episode(nd, label, prog, cond, ring, probe_id):
    """One A or B episode: capture starts, the program plays once through the ring, capture stops."""
    ep = nd / "episodes" / label
    ep.mkdir(parents=True)
    c0 = prog["content_start_s"]
    idx = {s: k for k, (s, _, _) in enumerate(ring)}
    gains = {idx[x["slot"]]: [[c0 + a, c0 + b, x["gain_db"]] for a, b in x["spans_s"]] for x in cond["gains"]}
    delays = {k: sp["delay_frames"] for k, (_, _, sp) in enumerate(ring) if sp.get("delay_frames")}
    meta = {"label": label, "started": f"{now():%Y-%m-%dT%H:%M:%S}", "status": "recording", "probe": probe_id,
            "ring": [[s, p, sp["usb"]] for s, p, sp in ring], "gains": gains, "delays_frames": delays,
            "program_sha256": prog["sha256"]}
    (ep / "episode.json").write_text(json.dumps(meta, indent=1))
    rig.alsa_conf(ep / "ring.conf", [sp for _, _, sp in ring])
    rec, meta["rec_mono"] = rig.record(ep / "uma16.wav")
    time.sleep(2)
    meta["play"] = rig.play({"conf": str(ep / "ring.conf"), "gains": gains, "delays": delays,
                             "inputs": [str(DATA / "programs" / prog["name"] / f"{p}.flac") for _, p, _ in ring]})
    time.sleep(2)
    capturing = rec.poll() is None  # arecord did not die mid-episode
    rig.stop(rec)
    pl, overrun = meta["play"], "overrun" in (ep / "uma16.log").read_text()
    ok = capturing and pl["aplay_rc"] == 0 and not pl["aplay_stderr"] and pl.get("frames") == prog["frames"] and not overrun
    meta.update(status="recorded" if ok else "failed", finished=f"{now():%Y-%m-%dT%H:%M:%S}")
    (ep / "episode.json").write_text(json.dumps(meta, indent=1))
    log(nd, f"{label}: {meta['status']} aplay_rc={pl['aplay_rc']} {pl['aplay_stderr'][:200]!r} "
            f"frames={pl.get('frames')}/{prog['frames']} capturing={capturing} capture_overrun={overrun}")
    return ok


def catch_up():
    """Finish every night whose end-of-night processing was interrupted (e.g. by a reboot after 08:00)."""
    for n in CFG["nights"]:
        nd = night_dir(n)
        if (nd / "episodes").exists() and not (nd / "manifest.json").exists():
            finish(nd, json.loads((DATA / "programs" / n["source"] / "program.json").read_text()))
        elif any(nd.glob("episodes/*/uma16*.wav")):
            archive(nd)


def archive(nd):
    """Replace every capture chunk of a finished night by a lossless WavPack copy (about half the size). A WAV is
    deleted only once header + decoded samples reproduce its SHA-256 in manifest.json."""
    files = {k: v["files"] for k, v in json.loads((nd / "manifest.json").read_text())["episodes"].items()}

    def one(w):
        tmp = w.with_suffix(".wv.part")
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(w), "-c:a", "wavpack", "-compression_level", "3",
                            "-f", "wv", str(tmp)], check=True)
            h = hashlib.sha256(rig.wav_header((w.stat().st_size - 44) // (4 * rig.N_MIC)))
            for b in rig.samples(tmp):
                h.update(b)
            if h.hexdigest() != files.get(w.parent.name, {}).get(w.name):
                raise RuntimeError("the copy does not reproduce the manifest SHA-256")
            tmp.rename(w.with_suffix(".wv"))
            w.unlink()
            return True
        except Exception as e:  # noqa: BLE001 - keep the WAV; retried at the next catch-up
            tmp.unlink(missing_ok=True)
            log(nd, f"{w.parent.name}/{w.name} not archived, WAV kept: {e!r}")
            return False

    wavs = sorted(nd.glob("episodes/*/uma16*.wav"))
    with ThreadPoolExecutor(4) as ex:
        log(nd, f"{sum(ex.map(one, wavs))}/{len(wavs)} capture chunks archived as lossless WavPack")


def restore(d):
    """Rebuild the original capture WAV (byte-identical: check it against manifest.json) of every .wv under d."""
    for wv in sorted(Path(d).rglob("uma16*.wv")):
        with open(wv.with_suffix(".wav"), "xb") as f:
            f.seek(44)
            for b in rig.samples(wv):
                f.write(b)
            n = f.tell() - 44
            f.seek(0)
            f.write(rig.wav_header(n // (4 * rig.N_MIC)))


def finish(nd, prog, with_features=True):
    """QC every recorded episode, then (end of night) spatial features, manifest.json and SUMMARY.md."""
    for ep in sorted((nd / "episodes").glob("*")):
        m = json.loads((ep / "episode.json").read_text())
        if m["status"] != "recorded":
            continue
        probe = json.loads((nd / m["probe"] / "probe.json").read_text())
        try:
            if not (ep / "qc.json").exists():
                q = qc.episode(ep, prog, probe["slot_az"])
                log(nd, f"QC {ep.name}: {q['verdict']} spread {q['start_spread_ms']} ms {q['issues']}")
            if with_features:
                features.extract(ep, probe)
        except Exception as e:  # noqa: BLE001 - one bad episode must not stop the others
            log(nd, f"{ep.name} QC/features ERROR {e!r}")
    if with_features:
        qc.summary(nd)
        report()
        log(nd, "features, manifest.json, SUMMARY.md and data/REPORT.md written")
        archive(nd)


def planned_pairs(prog):
    return round(6 * 3600 / (2 * prog["content_len_s"]))


def report():
    """data/REPORT.md over all nights (slide 30): repeated capture vs unique conversation time and speakers,
    A/B pairs, QC pass rate, and each night's source (split by source, slide 37)."""
    rows, hours, uniq, spk, rec, passed, usable, total = [], 0.0, {}, set(), 0, 0, 0, 0
    for n in CFG["nights"]:
        if not (f := night_dir(n) / "manifest.json").exists():
            continue
        m, prog = json.loads(f.read_text()), json.loads((DATA / "programs" / n["source"] / "program.json").read_text())
        ok = [e for e in m["episodes"].values() if e["status"] == "recorded"]
        good = sum(p["usable"] for p in m["pairs"])
        hours += len(ok) * prog["content_len_s"] / 3600
        if ok:
            uniq[n["source"]] = prog["content_len_s"] / 3600
            spk |= {p["id"] if "icsi" in prog["source"] else f"{n['source']}:{p['id']}" for p in prog["participants"]}
        rec, passed = rec + len(ok), passed + sum(bool(e["qc"]) and e["qc"]["verdict"] == "pass" for e in ok)
        planned = planned_pairs(prog)
        usable, total = usable + good, total + planned
        active = sum(p["speech_s"] >= 10 for p in prog["participants"])
        rows.append(f"| {n['night']:02d} | {n['date']} | {n['source']} | {len(prog['participants'])} ({active} with >= 10 s) "
                    f"| {len(ok)} | {good}/{planned} |")
    (DATA / "REPORT.md").write_text("\n".join([
        "# RECOVER-16 collection report", "",
        f"- repeated capture: {hours:.1f} h of content in recorded episodes",
        f"- unique conversation time: {sum(uniq.values()):.2f} h from {len(uniq)} sources; unique speakers: {len(spk)}",
        f"- usable A/B pairs / planned pairs for reported nights: {usable}/{total}; episode QC pass rate: {passed}/{rec}",
        "- split by source (slide 37): all nights of one source belong to the same train/dev/test split", "",
        "| night | date | source | speakers | recorded episodes | usable / planned pairs |", "|---|---|---|---|---|---|", *rows, ""]))


def run(date):
    night = next((n for n in CFG["nights"] if n["date"] == str(date)), None)
    s = CFG["schedule"]
    at = {k: dt.datetime.combine(date, dt.time.fromisoformat(v)) for k, v in s.items()}
    if not night or not at["start"] - dt.timedelta(minutes=10) <= now() < at["end_by"]:
        print(f"{now():%Y-%m-%d %H:%M}: no night in its capture window")
        if now() >= at["end_by"]:  # daytime start (boot): never run into the next night's 01:00 timer
            catch_up()
        return
    nd = night_dir(night)
    plan = json.loads((nd / "plan.json").read_text())
    prog = json.loads((DATA / "programs" / night["source"] / "program.json").read_text()) | {"name": night["source"]}
    (nd / "episodes").mkdir(parents=True, exist_ok=True)
    log(nd, f"night {night['night']} start: {night['title']} | source {night['source']} | rule {plan['rule']}")
    while not rig.uma_ready() and now() < at["end_by"]:  # after a reboot the devices open only after a seat login
        time.sleep(60)
    for ep in (nd / "episodes").glob("*"):  # resuming after a crash: unfinished episodes failed
        m = json.loads((ep / "episode.json").read_text())
        if m["status"] == "recording":
            (ep / "episode.json").write_text(json.dumps(m | {"status": "crashed"}, indent=1))
            log(nd, f"{ep.name}: marked crashed (night resumed)")
    st = {e.name: json.loads((e / "episode.json").read_text())["status"] for e in (nd / "episodes").glob("*")}
    good = sum(st.get(f"A{k}") == st.get(f"B{k}") == "recorded" for k in range(1, 99))
    k = max([int(n[1:]) for n in st] + [0]) + 1
    pairs = planned_pairs(prog)  # 45 min x 4 or 30 min x 6 = 6 h
    ep_s, az0 = prog["duration_s"] + 20, (CFG["s01_uma_az_deg"] - night.get("uma_rotation_deg", 0)) % 360
    rings, fails = None, 0
    while good < pairs and k <= pairs + 3:
        if good == pairs // 2 and now() < at["block2"]:
            log(nd, f"mid-night check break until {s['block2']}")
            finish(nd, prog, with_features=False)
            time.sleep(max(0, (at["block2"] - now()).total_seconds()))
        if max(now(), at["block1"]) + dt.timedelta(seconds=2 * ep_s) > at["end_by"]:  # before the (audible) probe
            log(nd, f"pair {k} would end after {s['end_by']}; stopping")
            break
        if shutil.disk_usage(DATA).free < 10e9:
            log(nd, "less than 10 GB of disk left; stopping")
            break
        if rings is None:
            try:
                probe, pid = do_probe(nd, az0)
            except Exception as e:  # noqa: BLE001 - e.g. the UMA-16 could not be opened: a failed probe, retried
                probe, pid = {"problems": [f"probe crashed: {e!r}"], "speakers": []}, None
            spk = {r["slot"]: r for r in probe["speakers"]}
            need = set(plan["A"]["slots"]) | set(plan["B"]["slots"])
            if slot_changes(nd, probe) > len(spk) // 2:
                probe["problems"].append("most speakers sit in other slots than last night (array rotated the wrong way?)")
            if probe["problems"] or need - set(spk):
                fails += 1
                log(nd, f"probe failed ({fails}/3): {probe['problems']}, missing slots {sorted(need - set(spk))}")
                if fails == 3:
                    break
                time.sleep(300)
                continue
            rings = {c: [(sl, p, spk[sl]) for sl, p in plan[c]["slots"].items()] for c in "AB"}
        time.sleep(max(0, (at["block1"] - now()).total_seconds()))
        ok = True
        for c in "AB" if k % 2 else "BA":  # ABBA order balances slow time-of-night drifts
            usb = {x["usb"] for x in rig.speakers()}
            lost = [sl for sl, _, sp in rings[c] if sp["usb"] not in usb] or rig.prepare([sp for _, _, sp in rings[c]])
            if lost:
                log(nd, f"{c}{k} not started: {lost}")
                ok = False
                break
            ok = episode(nd, f"{c}{k}", prog, plan[c], rings[c], pid)
            if not ok:
                break
            time.sleep(15)
        good += ok
        if not ok:
            log(nd, f"pair {k} quarantined; re-probing before the next pair")
            rings = None
        k += 1
    finish(nd, prog)
    log(nd, f"night {night['night']} done: {good}/{pairs} usable pairs")
    catch_up()


def check():
    for s in rig.speakers():
        print(f"speaker usb {s['usb']:<12} card {s['card']:>2} {s['pcm']}")
    print("UMA-16:", "ready" if rig.uma_ready() else "MISSING or no access")
    d = DATA / "check"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    p, _ = rig.record(d / "uma16.wav")
    time.sleep(3)
    rig.stop(p)
    x = qc.Capture(d).read(8000, 48000)
    print("UMA-16 idle dBFS ch1..16:", np.round(qc.db((x ** 2).mean(0)), 1).tolist())
    shutil.rmtree(d)


def playback_preflight(date):
    """Exercise the planned speaker count and ALSA ring with silent PCM; leave mixer profiles alone."""
    plan_path, = DATA.glob(f"N*_{date}/plan.json")
    plan = json.loads(plan_path.read_text())
    slots = sorted(set(plan["A"]["slots"]) | set(plan["B"]["slots"]))
    speakers = rig.speakers()
    receipt = {"date": str(date), "slots": slots, "jieli": speakers, "uma_ready": rig.uma_ready(),
               "ring_write": "not attempted", "disk_free_bytes": shutil.disk_usage(DATA).free}
    if len(speakers) >= len(slots) and speakers:
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp) / "ring.conf"
            rig.alsa_conf(conf, speakers)
            channels = len(speakers) * 2
            try:
                proc = subprocess.run(
                    ["aplay", "-q", "-N", "-D", "ring", "-t", "raw", "-f", "S16_LE",
                     "-r", str(rig.FS_SPK), "-c", str(channels)],
                    input=bytes(rig.FS_SPK // 4 * channels * 2), capture_output=True, timeout=5,
                    env=dict(os.environ, ALSA_CONFIG_PATH=str(conf)))
                receipt["ring_write"] = "ok" if proc.returncode == 0 else proc.stderr.decode(errors="replace")
            except subprocess.TimeoutExpired:
                receipt["ring_write"] = "timed out"
    print(json.dumps(receipt, indent=2))
    return receipt["uma_ready"] and receipt["ring_write"] == "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "run", "check", "probe", "playback-preflight", "restore"])
    ap.add_argument("dir", nargs="?", help="restore: a night or episode directory")
    ap.add_argument("--date", type=dt.date.fromisoformat, default=dt.date.today())
    a = ap.parse_args()
    if a.cmd == "playback-preflight":
        raise SystemExit(0 if playback_preflight(a.date) else 1)
    if a.cmd == "probe":
        d = DATA / "probe" / f"{now():%Y%m%d_%H%M%S}"
        d.mkdir(parents=True)
        do_probe(d, CFG["s01_uma_az_deg"])
    else:
        {"build": build, "run": lambda: run(a.date), "check": check, "restore": lambda: restore(a.dir)}[a.cmd]()


if __name__ == "__main__":
    main()
