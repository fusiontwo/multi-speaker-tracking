"""Verify the two acoustic runs, source files and official AMI SDM card row as one narrowly scoped condition."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import subprocess

from huggingface_hub import HfApi

from evaluation.io import digest


def read(path):
    return json.loads(path.read_text())


def verify(folder, references, repo):
    corpus = Path("configs/ami_test_roster.json")
    roster = read(corpus)
    rev = roster["source"].split("/blob/")[1].split("/")[0]
    def original(path):
        return subprocess.check_output(["git","-C",str(repo),"show",rev+":"+path])
    sessions = set(roster["sessions"])
    if set(original("lists/test.meetings.txt").decode().split())!=sessions or len(sessions)!=16:
        raise ValueError("AMI SDM test enrollment changed")
    summaries = [read(folder/n) for n in ("native_first.json","native_repeat.json")]
    raw = read(folder/"waveform_and_segments.json")
    if (raw["matching"]!=len(sessions) or set(raw["recordings"])!=sessions or
            any(set(r["sessions"])!=sessions or not r["complete"] or r["collar"]!=0 or r["skip_overlap"] for r in summaries)):
        raise ValueError("Independent decoding or scoring roster mismatch")
    ref_hashes, uem_hashes = [], []
    for sid in sorted(sessions):
        for dest, relative in [(ref_hashes,"only_words/rttms/test/"+sid+".rttm"),(uem_hashes,"uems/test/"+sid+".uem")]:
            expected=hashlib.sha256(original(relative)).hexdigest()
            if digest(references/relative)!=expected: raise ValueError(relative)
            dest.append(expected)
        item=raw["recordings"][sid]
        for score, run in zip(summaries,item["runs"],strict=True):
            identity=score["sessions"][sid]["prediction_sha256"]
            if identity != run["sha256"] or identity!=digest(run["path"]):
                raise ValueError(f"Wrong hypothesis scored for {sid}")
        left,right=[r["sessions"][sid] for r in summaries]
        if not item["equal"] or left["DER"]!=right["DER"] or left["JER"]!=right["JER"]:
            raise ValueError(f"Different native components at {sid}")
    if any(r["reference_sha256"]!=sorted(ref_hashes) or r["uem_sha256"]!=sorted(uem_hashes) for r in summaries):
        raise ValueError("Original AMI annotations and the scorer do not agree")
    registered=read(Path("docs/reproduction/runtime_config_provenance.json"))["pyannote_community1"]
    revision=registered["revision"]
    checkpoint=Path(next(iter(registered["files"]))).parent
    model="pyannote/speaker-diarization-community-1"
    release=HfApi(token=False).model_info(model,revision=revision,files_metadata=True)
    names={"README.md","config.yaml","embedding/pytorch_model.bin","segmentation/pytorch_model.bin",
           "plda/plda.npz","plda/xvec_transform.npz"}
    hashes={}
    for f in release.siblings:
        if f.rfilename not in names: continue
        path=checkpoint/f.rfilename
        sha=digest(path)
        if f.lfs:
            equal=sha==f.lfs.sha256
        else:
            blob=path.read_bytes()
            equal=hashlib.sha1(b"blob "+str(len(blob)).encode()+b"\0"+blob).hexdigest()==f.blob_id
        if not equal: raise ValueError(f"Changed author checkpoint file: {f.rfilename}")
        hashes[f.rfilename]=sha
    if names!=hashes.keys() or release.sha!=revision:
        raise ValueError("Incomplete release")
    row,=[line for line in (checkpoint/"README.md").read_text().splitlines() if "[AMI]" in line and "(SDM)" in line]
    target=Decimal(row.split("|")[3].strip())
    values=[100*r["DER"] for r in summaries]
    registered_target=read(Path("docs/reproduction/protocol.json"))["fixed_examples"]["community1_ami_sdm_der_pct"]
    if target!=Decimal(registered_target) or any(Decimal(str(v)).quantize(target,rounding=ROUND_HALF_UP)!=target for v in values):
        raise ValueError("Registered numeric condition missed")
    logs = [Path("results/audit_16")/f for f in ("community1.log","community_clean.log")]
    installs = [".runtime/repro16-community/",".runtime/audit16-community/"]
    if any(env not in p.read_text() or "success" not in p.read_text() for p,env in zip(logs,installs,strict=True)):
        raise ValueError("Missing separate installation logs")
    return dict(model=model,revision=revision,model_card="https://huggingface.co/"+model+"/blob/"+revision+"/README.md",
                benchmark="Entire AMI SDM test only",publication="Model card",meetings=len(sessions),collar_seconds=0,
                score_overlap=True,AMI_reference_revision=rev,AMI_roster_sha256=digest(corpus),
                native_DER_percent=values,published_DER_percent=str(target),difference_pp=values[0]-float(target),
                equal_acoustic_outputs=raw["matching"],native_scorers=[r["pyannote_metrics"] for r in summaries],
                registered_protocol_sha256=digest("docs/reproduction/protocol.json"),author_file_sha256=hashes,
                installation_paths=installs,run_log_sha256=[digest(p) for p in logs],
                input_receipts={n:digest(folder/n) for n in ("native_first.json","native_repeat.json","waveform_and_segments.json")},
                whole_model_grade="OFFICIAL_INFERENCE")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("folder","references","repo"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    proof=verify(a.folder,a.references,a.repo)
    with (a.folder/"verified.json").open("x") as f:
        json.dump(proof,f,indent=2)
        f.write("\n")
    print(proof["native_DER_percent"],proof["published_DER_percent"])
