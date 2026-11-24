"""Register complete public test splits for domain-specific Beyond DER measurements."""
import argparse
import json
from pathlib import Path

import soundfile as sf
from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.rebuild.benchmark import registered_ids


def meeting(dataset, sid, wav, expected_wave, ref, expected_ref, region=None):
    if digest(wav) != expected_wave or digest(ref) != expected_ref:
        raise ValueError(f"Source file differs from its published acquisition receipt: {dataset}/{sid}")
    terms = []
    for line in ref.read_text().splitlines():
        if not line.strip():
            continue
        kind, identity, _, start, length, _, _, speaker, *_ = line.split()
        if kind != "SPEAKER" or identity != sid:
            raise ValueError(f"Unexpected RTTM identity: {ref}")
        terms.append(dict(speaker=speaker, start=float(start), end=float(start)+float(length)))
    info = sf.info(wav)
    regions = [[0.,info.duration]]
    if region:
        lines = [s.split() for s in region.read_text().splitlines() if s.strip()]
        if not lines or any(s[0] != sid for s in lines):
            raise ValueError(f"Unexpected UEM identity: {region}")
        regions = [[float(s[2]),float(s[3])] for s in lines]
    return dict(dataset=dataset, session=sid, split="test", leakage_group=f"{dataset}:{sid}",
                uem=regions, utterances=terms, recordings=[dict(recording="mono" if info.channels==1 else "array",
                channels=info.channels, audio_paths=[str(wav)], duration=info.duration)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--inputs",type=Path,default=Path(".runtime/audit16_nemo_inputs"))
    args=parser.parse_args()
    args.directory.mkdir(parents=True,exist_ok=True)
    rows=[]
    aishell=Path("data_external/aishell4")
    release={r["file"]:r for r in json.loads((aishell/"receipt.json").read_text())["files"]}
    for sid in sorted(registered_ids("aishell4")):
        wav=f"test/wav/{sid}.flac"
        ref=f"test/TextGrid/{sid}.rttm"
        if release[wav]["channels"]!=8:
            raise ValueError("Expected original eight-channel capture")
        rows.append(meeting("aishell4",sid,aishell/wav,release[wav]["sha256"],aishell/ref,release[ref]["sha256"]))

    saved=Path("results/audit_16")
    refs=json.loads((saved/"web/ls_ami_development.json").read_text())["reference_sha256"]
    sdm=json.loads((saved/"ami_audio.json").read_text())
    headset=json.loads((args.inputs/"ami-mhm/input_receipt.json").read_text())["recordings"]
    headwaves={Path(r["audio_filepath"]).stem:Path(r["audio_filepath"])
               for r in read_jsonl(args.inputs/"ami-mhm/manifest.jsonl")}
    root=Path("data_external/ami_ihm_development")
    if set(sdm)!=set(headset) or set(sdm)!=registered_ids("ami"):
        raise ValueError("AMI source microphone lists disagree")
    for sid in sorted(sdm):
        ref=f"only_words/rttms/test/{sid}.rttm"
        region=f"uems/test/{sid}.uem"
        if digest(root/region)!=refs[region]:
            raise ValueError("AMI UEM changed")
        for name,wav,wsha in [("ami-sdm",Path(".runtime/repro16_pristine_ami")/(sid+".wav"),sdm[sid]["sha256"]),
                              ("ami-mix",headwaves[sid],headset[sid]["audio_filepath"])]:
            rows.append(meeting(name,sid,wav,wsha,root/ref,refs[ref],root/region))

    # Beyond DER specifies downmixing but does not identify the AliMeeting microphone track.
    ali=args.inputs/"ali-near"
    reg=json.loads((ali/"input_receipt.json").read_text())
    if digest(ali/"manifest.jsonl")!=reg["manifest_sha256"] or len(reg["recordings"])!=20:
        raise ValueError("AliMeeting near-field roster changed")
    for r in read_jsonl(ali/"manifest.jsonl"):
        wav,ref,uem=[Path(r[k]) for k in ("audio_filepath","rttm_filepath","uem_filepath")]
        sid=wav.stem
        checks=reg["recordings"][sid]
        if digest(uem)!=checks["uem_filepath"]:
            raise ValueError("AliMeeting UEM changed")
        rows.append(meeting("alimeeting-near",sid,wav,checks["audio_filepath"],ref,checks["rttm_filepath"],uem))
    manifest=args.directory/"public_test.jsonl"
    write_jsonl(manifest,rows)
    scopes={"aishell4":"Original 20 arrays, arithmetic mean across 8 channels at feature extraction, original RTTMs and full duration.",
            "ami-sdm":"Original 16 Array1-01 WAVs; public only_words RTTMs and test UEMs.",
            "ami-mix":"Original 16 headset mixes; same AMI references and UEMs as SDM.",
            "alimeeting-near":"20 headset mixes with 60 original tracks and public forced alignment. Beyond DER microphone and reference version unspecified."}
    details={k:dict(scope=v,recordings=sum(r["dataset"]==k for r in rows),
                    crowded=sum(r["dataset"]==k and 5<=len({s["speaker"] for s in r["utterances"]})<=8 for r in rows))
             for k,v in scopes.items()}
    (args.directory/"public_test.json").write_text(json.dumps(dict(manifest_sha256=digest(manifest),domains=details),indent=2)+"\n")


if __name__=="__main__":
    main()
