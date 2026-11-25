"""Check cross-split audio identity on every AMI-Mix and VoxConverse recording, including held-out tests."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import soundfile as sf

from evaluation.io import digest, read_jsonl


def pcm(path):
    h=hashlib.sha256()
    with sf.SoundFile(path) as f:
        rate,channels,frames=f.samplerate,f.channels,len(f)
        for block in f.blocks(blocksize=131072,dtype="int32",always_2d=True):
            h.update(block.astype("<i4",copy=False).tobytes())
    return dict(sample_rate=rate,channels=channels,frames=frames,int32le_pcm_sha256=h.hexdigest())


def check(manifest, ramc_test=None, aishell_test=None, ali_test=None):
    rows=read_jsonl(manifest)
    vox=read_jsonl("data_external/beyond_voxconverse/manifest.jsonl")
    tests=[s for s in vox if s["split"]=="test"]
    for sid in json.loads(Path("data_external/ami_ihm_development/test.json").read_text())["sessions"]:
        tests.append(dict(dataset="ami-mix",session=sid,split="test",recordings=[dict(audio_paths=[f"data_external/ami_ihm/{sid}.flac"])]))
    sdm_rows = [r for r in rows if r["dataset"] == "ami-sdm"]
    if sdm_rows:
        for split, count in (("train",134),("dev",18)):
            far = {r["session"] for r in sdm_rows if r["split"] == split}
            headset = {r["session"] for r in rows if r["dataset"] == "ami-mix" and r["split"] == split}
            if len(far) != count or not far <= headset:
                raise ValueError("AMI physical meeting crosses train/dev splits")
        far_test = json.loads(Path("docs/rebuild/ami_sdm.json").read_text())
        if {r["session"] for r in far_test} != {r["session"] for r in tests if r["dataset"]=="ami-mix"}:
            raise ValueError("AMI SDM and headset test meetings disagree")
        for r in far_test:
            if digest(r["local"]) != r["local_sha256"]:
                raise ValueError(f"Changed held-out AMI SDM wave: {r['session']}")
            tests.append(dict(dataset="ami-sdm",session=r["session"],split="test",recordings=[dict(audio_paths=[r["local"]])]))
    if ramc_test:
        held_out = read_jsonl(ramc_test)
        if (len(held_out)!=43 or any(s["dataset"]!="magicdata-ramc" or s["split"]!="test" for s in held_out)
                or sum(r["dataset"]=="magicdata-ramc" and r["split"]=="train" for r in rows)!=289
                or sum(r["dataset"]=="magicdata-ramc" and r["split"]=="dev" for r in rows)!=19):
            raise ValueError("Unexpected RAMC partitions")
        tests.extend(held_out)
    if aishell_test:
        roster = json.loads(aishell_test.read_text())
        from evaluation.rebuild.benchmark import registered_ids
        official = set(registered_ids("aishell4"))
        if set(roster["meetings"]) != official or len(official) != 20 or roster["frames_with_different_downmix"] != 0:
            raise ValueError("Expected independently verified eight-channel means for the original 20 tests")
        if sum(r["dataset"]=="aishell4" and r["split"]=="train" for r in rows) != 191:
            raise ValueError("Incomplete AISHELL-4 training roster")
        for sid, meta in sorted(roster["meetings"].items()):
            path = str(Path("data_external/aishell4/test/wav") / (sid+".flac"))
            if digest(path) != meta["original_sha256"]:
                raise ValueError(f"Changed original AISHELL-4 test audio: {sid}")
            tests.append(dict(dataset="aishell4",session=sid,split="test",recordings=[dict(audio_paths=[path])]))
    ali_rows = [r for r in rows if r["dataset"] == "alimeeting-far"]
    if bool(ali_rows) != bool(ali_test):
        raise ValueError("The AliMeeting training inputs and held-out test means must be provided together")
    if ali_test:
        recorded = json.loads(ali_test.read_text())["recordings"]
        original = json.loads(Path("results/audit_16/web/alimeeting_test.json").read_text())
        if original["references"].keys() != recorded.keys() or len(recorded) != 20:
            raise ValueError("Different publisher AliMeeting test roster")
        for sid, item in recorded.items():
            if (item["original_sha256"] != original["audio"][item["member"]]["archive_member_sha256"]
                    or digest(item["path"]) != item["mono_sha256"] or any(r["session"] == sid for r in ali_rows)):
                raise ValueError(f"Changed or reused AliMeeting test audio {sid}")
            tests.append(dict(dataset="alimeeting-far", session=sid, split="test", recordings=[dict(audio_paths=[item["path"]])]))
    by_digest=defaultdict(list)
    inventory={}
    for s in rows+tests:
        rec,=s["recordings"]
        path,=rec["audio_paths"]
        result=pcm(path)
        identity=s["dataset"]+"/"+s["session"]
        if identity in inventory:
            raise ValueError("Repeated corpus recording")
        inventory[identity]=dict(path=path,split=s["split"],**result)
        if s["dataset"] == "alimeeting-far" and s["split"] == "test":
            item = recorded[s["session"]]
            if (result["sample_rate"], result["channels"], result["frames"], result["int32le_pcm_sha256"]) != (
                    16000, 1, item["frames"], item["mono_int32le_sha256"]):
                raise ValueError(f"Changed original eight-channel mean in {identity}")
        by_digest[result["sample_rate"],result["channels"],result["frames"],result["int32le_pcm_sha256"]].append(identity)
        if s["dataset"] == "aishell4" and s["split"] == "test":
            downmix = roster["meetings"][s["session"]]
            if result["channels"] != 8 or result["frames"] != downmix["frames"]:
                raise ValueError(f"Changed test clock or channel count in {identity}")
            by_digest[result["sample_rate"],1,result["frames"],downmix["mono_int32le_sha256"]].append(identity)
            inventory[identity]["downmix_int32le_pcm_sha256"] = downmix["mono_int32le_sha256"]
    duplicates=[v for v in by_digest.values() if len({inventory[k]["split"] for k in v})>1]
    expected = (658,291) if ramc_test else (350,248)
    if aishell_test:
        expected = (expected[0]+191, expected[1]+20)
    if sdm_rows:
        expected = (expected[0]+152, expected[1]+16)
    if ali_test:
        expected = (expected[0]+len(ali_rows), expected[1]+20)
    if (len(rows),len(tests))!=expected or duplicates:
        raise ValueError(f"Incorrect roster or shared complete decoded audio across partitions: {duplicates}")
    scope = "Full decoded waveform equality at native sample rate/channels. "
    if aishell_test:
        scope += "Includes the exact eight-microphone mean for AISHELL-4. "
    return dict(train_dev_manifest_sha256=digest(manifest), recordings=inventory, cross_split_duplicates=duplicates,
                train_dev_recordings=len(rows),held_out_test_recordings=len(tests),
                scope=scope+"This check cannot detect a shared excerpt or the same person in different recordings.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--ramc-test",type=Path)
    p.add_argument("--aishell-test",type=Path,help="Independent 8-channel downmix receipt on all original test recordings")
    p.add_argument("--ali-test",type=Path,help="Eight-channel means verified against the original AliMeeting test archive")
    a=p.parse_args()
    report=check(a.manifest,a.ramc_test,a.aishell_test,a.ali_test)
    import os
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", dir=a.output.parent) as f:
        json.dump(report,f,indent=2)
        f.write("\n")
        f.flush()
        try:
            os.link(f.name,a.output)
        except FileExistsError:
            if json.loads(a.output.read_text())!=report:
                raise ValueError(f"New split or waveform evidence differs from {a.output}")
    print(len(report["recordings"]),report["cross_split_duplicates"])
