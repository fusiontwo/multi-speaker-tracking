"""Verify the Community-1 AMI IHM card row from the two installations and original test references."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import soundfile as sf
import yaml

from common.file_hash import sha256_file
from experiments.beyond_der_ami_analysis import nist_score
from scripts.verify_reproduction_release import displayed


def read(path):
    return json.loads(path.read_text())


def verify(proof, repo, output):
    sdm = read(proof/"community_sdm_condition/verified.json")
    rev = sdm["AMI_reference_revision"]
    def original(name):
        return subprocess.check_output(["git","-C",repo,"show",f"{rev}:{name}"])
    db = original("pyannote/database.yml")
    config = yaml.safe_load(db)
    audio_pattern = config["Databases"]["AMI"]
    test = config["Protocols"]["AMI"]["SpeakerDiarization"]["only_words"]["test"]
    if (audio_pattern != "amicorpus/{uri}/audio/{uri}.Mix-Headset.wav" or
            test != {"uri":"../lists/test.meetings.txt","annotation":"../only_words/rttms/test/{uri}.rttm","annotated":"../uems/test/{uri}.uem"}):
        raise ValueError("Different official headset mixture or evaluation population")
    roster = original("lists/test.meetings.txt").decode().split()
    names = set(roster)
    pcm = read(proof/"ami_headset_pcm.json")
    registered = read(Path("docs/reproduction/runtime_config_provenance.json"))["pyannote_community1"]
    model = Path(next(iter(registered["files"]))).parent
    for name, sha in sdm["author_file_sha256"].items():
        if sha256_file(model/name) != sha:
            raise ValueError(f"Different release asset: {name}")
    line, = [r for r in (model/"README.md").read_text().splitlines() if "[AMI]" in r and "(IHM)" in r]
    target = line.split("|")[3].strip()
    labels = ["cpu","gpu"]
    scores = [read(proof/f"community_ihm_{k}.json") for k in labels]
    if (len(names) != len(roster) or len(roster)!=16 or set(pcm["sources"])!=names or
            any(set(s["sessions"])!=names or not s["complete"] or s["skip_overlap"] or s["collar"]!=0 for s in scores)):
        raise ValueError("Incomplete acoustic trial or different scoring options")
    envs, orders, logs = [],[],[]
    for k in labels:
        log = proof/f"community_ihm_{k}.log"
        lines = log.read_text().splitlines()
        env, = {s.split("/lib/python")[0] for s in lines if s.startswith("/") and "/site-packages/pyannote/" in s}
        envs.append(env)
        logs.append(sha256_file(log))
        orders.append([s.split()[0] for s in lines if s.split() and s.split()[0] in names])
    if len(set(envs))!=2 or orders != [sorted(names),sorted(names,reverse=True)]:
        raise ValueError("Expected two independent installations and opposite orders")
    terms = {"reference_speaker_seconds":"total","miss_seconds":"missed detection","false_alarm_seconds":"false alarm","confusion_seconds":"confusion"}
    meetings, refs, uems = {}, [], []
    with tempfile.TemporaryDirectory() as tmp, gzip.open(output.with_suffix(".log.gz"),"xt") as log:
        work = Path(tmp)
        for sid in sorted(names):
            identity = pcm["sources"][sid]
            wave = Path("data_external/ami_ihm")/(sid+".flac")
            if not identity["canonical_url"].endswith(audio_pattern.format(uri=sid)) or sha256_file(wave)!=identity["local_flac_sha256"]:
                raise ValueError(f"Different original Mix-Headset input for {sid}")
            h=hashlib.sha256()
            with sf.SoundFile(wave) as f:
                if (f.samplerate,f.channels,len(f))!=(16000,1,identity["frames"]):
                    raise ValueError(f"Wrong WAV format for {sid}")
                for x in f.blocks(blocksize=131072,dtype="int16"):
                    h.update(x.astype("<i2",copy=False).tobytes())
            if h.hexdigest()!=identity["pcm_int16_le_sha256"]:
                raise ValueError(f"Mix-Headset samples differ for {sid}")
            ref,uem=work/"ref.rttm",work/"ref.uem"
            ref.write_bytes(original(test["annotation"][3:].format(uri=sid)))
            uem.write_bytes(original(test["annotated"][3:].format(uri=sid)))
            refs.append(sha256_file(ref))
            uems.append(sha256_file(uem))
            runs, intervals = [], []
            for k,score in zip(labels,scores,strict=True):
                path=proof/f"community_ihm_{k}"/(sid+".json")
                data=read(path)
                row=score["sessions"][sid]
                if sha256_file(path)!=row["prediction_sha256"] or data["audio_sha256"]!=identity["local_flac_sha256"]:
                    raise ValueError(f"Changed acoustic prediction or input for {k} {sid}")
                log.write(f"\n{k} {sid}\n")
                comp=nist_score(sid,data,ref,uem,work,log)
                delta=max(abs(comp[t]-row["DER"][n]) for t,n in terms.items())
                if delta>.005001:
                    raise ValueError(f"NIST disagreement at {k} {sid}: {delta}")
                runs.append(dict(output_sha256=sha256_file(path),components=comp,max_nist_delta_seconds=delta))
                intervals.append(Counter((s["speaker"],s["start"],s["end"]) for s in data["segments"]))
            left,right=intervals
            meetings[sid]=dict(input_pcm_sha256=h.hexdigest(),reference_sha256=refs[-1],uem_sha256=uems[-1],runs=runs,
                               cpu_only_segments=list((left-right).elements()),gpu_only_segments=list((right-left).elements()))
    if any(s["reference_sha256"]!=sorted(refs) or s["uem_sha256"]!=sorted(uems) for s in scores):
        raise ValueError("The native scorer references differ from the pyannote AMI Git revision")
    native=[100*s["DER"] for s in scores]
    nist=[]
    for i in range(2):
        sums={k:sum(r["runs"][i]["components"][k] for r in meetings.values()) for k in terms}
        nist.append(100*(sums["miss_seconds"]+sums["false_alarm_seconds"]+sums["confusion_seconds"])/sums["reference_speaker_seconds"])
    if any(not displayed(value,target) for value in native+nist):
        raise ValueError("Full original trial missed the frozen publication-precision tolerance")
    result=dict(benchmark="Entire AMI Mix-Headset (IHM) test, only_words, zero collar, overlap scored, estimated count",
                revision=registered["revision"],published_DER_percent=target,native_DER_percent=native,NIST_DER_percent=nist,
                native_JER_percent=[100*s["JER"] for s in scores],different_acoustic_outputs=[
                    sid for sid,r in meetings.items() if r["cpu_only_segments"] or r["gpu_only_segments"]],
                installation_paths=envs,execution_orders=orders,inference_logs_sha256=logs,meetings=meetings,
                author_files_sha256=sdm["author_file_sha256"],AMI_reference_revision=rev,
                database_yaml_sha256=hashlib.sha256(db).hexdigest(),native_scores_sha256=[
                    sha256_file(proof/f"community_ihm_{k}.json") for k in labels],
                frozen_acceptance_sha256=sha256_file("docs/reproduction/protocol.json"),
                original_pcm_receipt_sha256=sha256_file(proof/"ami_headset_pcm.json"),
                nist_log_sha256=sha256_file(output.with_suffix(".log.gz")),md_eval_sha256=sha256_file("vendor/dscore/scorelib/md-eval-22.pl"))
    with output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("proof","reference_repo","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    verify(args.proof,args.reference_repo,args.output)
