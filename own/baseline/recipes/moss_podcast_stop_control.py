"""Locate terminal words in the podcast references and transcribe the raw audio across one verified stop."""
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np
import soundfile as sf

from moss import ReleaseDecoder


BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / ".artifacts").resolve()


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def words(text):
    return re.findall(r"[a-z0-9]+",text.lower())


class ReferenceTurn(NamedTuple):
    start: float
    end: float
    text: str


def reference_turns(text):
    markers=list(re.finditer(r'\[([\d.]+)\]',text))
    turns=[]
    for start,end in zip(markers[::2],markers[1::2],strict=True):
        content=text[start.end():end.start()]
        spoken=re.sub(r"\[[^\]]*\]","",content)
        turns.append(ReferenceTurn(float(start[1]),float(end[1]),spoken))
    return turns


def terminal_anchor(predicted, reference, size):
    tokens = [w for segment in predicted for w in words(segment["text"])]
    query = tokens[-size:]
    if len(query) != size:
        return None
    ref_words = [(w,i) for i,s in enumerate(reference) for w in words(s.text)]
    positions = [i for i in range(len(ref_words)-size+1)
                 if [w for w,_ in ref_words[i:i+size]] == query]
    ends = sorted({ref_words[i+size-1][1] for i in positions})
    return dict(words=query,matches=len(positions),reference_turns=ends,
                unique_reference_end=reference[ends[0]].end if len(positions)==1 else None)


def main():
    lock = read(BASE/"locks/moss-google.json")
    digest = {r["rfilename"]:r.get("lfs",{}).get("sha256") for r in lock["files"]}
    corpus = ROOT/"data/moss-google/validation"
    metadata = corpus/"metadata.jsonl"
    metadata_entry, = [r for r in lock["files"] if r["rfilename"] == "validation/metadata.jsonl"]
    raw_metadata = metadata.read_bytes()
    git_blob = b"blob " + str(len(raw_metadata)).encode() + b"\0" + raw_metadata
    assert hashlib.sha1(git_blob).hexdigest() == metadata_entry["blobId"]
    labels = [json.loads(line) for line in metadata.read_text().splitlines()]
    assert len(labels)==25
    extent = read(BASE/"evidence/inputs/moss-podcast-extent.json")
    main_output = ROOT/"outputs/moss-google"
    assert sha(metadata) == read(main_output/"score.json")["metadata_sha256"]
    secondary = ROOT/"outputs/moss-google-independent"
    cases={}
    for label in labels:
        name = label["file_name"]
        file = Path(name).stem+".json"
        primary = read(main_output/file)
        reference = reference_turns(label["transcription"])
        assert sha(main_output/file)==extent["rows"][name]["prediction_sha256"]
        assert primary["input_sha256"]==digest["validation/"+name]
        assert primary["segments"] and max(turn.end for turn in reference)==extent["rows"][name]["reference_end"]
        observed = {}
        if (secondary/file).is_file():
            independent = read(secondary/file)
            tokens = independent["generation"]["observed"]
            observed = dict(sha256=sha(secondary/file),identical_raw=primary["raw_text"]==independent["raw_text"],
                            final_token=tokens["last_token_id"],ended_with_eos=tokens["last_token_id"] in tokens["eos_token_ids"],
                            output_tokens=tokens["generated_tokens"],new_token_limit=tokens["max_new_tokens"])
        predicted_end=primary["segments"][-1]["end"]
        row = dict(prediction_sha256=sha(main_output/file),last_prediction_s=predicted_end,
                   last_reference_s=max(s.end for s in reference),secondary=observed,
                   terminal_3=terminal_anchor(primary["segments"],reference,3),
                   terminal_6=terminal_anchor(primary["segments"],reference,6))
        cases[name]=row
    sample=labels[0]
    name=sample["file_name"]
    first=cases[name]
    assert first["secondary"]["identical_raw"] and first["secondary"]["ended_with_eos"]
    assert first["terminal_3"]["matches"]==1
    turns=reference_turns(sample["transcription"])
    end_idx,=first["terminal_3"]["reference_turns"]
    assert abs(turns[end_idx].end-first["last_prediction_s"])<1
    # Four complete consecutive annotation turns on each side of the unique terminal word match.
    selections={"before_stop":turns[end_idx-3:end_idx+1],"after_stop":turns[end_idx+1:end_idx+5]}
    audio=corpus/name
    assert sha(audio)==digest["validation/"+name]
    info=sf.info(audio)
    assert info.samplerate==16000 and info.channels==1 and info.subtype=="PCM_16"
    directory=ROOT/"outputs/moss-podcast-stop-control"
    directory.mkdir(exist_ok=True)
    decoder=None
    checks={}
    for kind, spans in selections.items():
        assert len(spans)==4
        start,end=spans[0].start,spans[-1].end
        pcm,rate=sf.read(audio,start=round(start*16000),stop=round(end*16000),dtype="int16")
        clip=directory/(kind+".flac")
        if not clip.exists():
            sf.write(clip,pcm,rate,subtype="PCM_16")
        copied,r=sf.read(clip,dtype="int16")
        assert r==rate and np.array_equal(copied,pcm)
        floats=pcm.astype("<f4")/32768.
        identity=dict(frames=len(pcm),f32le_sha256=hashlib.sha256(floats.tobytes()).hexdigest())
        dest=directory/(kind+".json")
        if not dest.is_file():
            if decoder is None:
                decoder=ReleaseDecoder(device="cpu")
            produced=decoder.transcribe(clip,65536,"timestamps",expected_waveform=identity)
            tmp=dest.with_suffix(".pending")
            tmp.write_text(json.dumps(produced,ensure_ascii=False,indent=2)+"\n")
            tmp.replace(dest)
        produced=read(dest)
        assert produced["observed_waveform"]==identity and produced["input_sha256"]==sha(clip)
        assert produced["runtime"]["checkpoint"]==read(BASE/"locks/hub.json")["moss"]["revision"]
        control_words=[w for s in spans for w in words(s.text)]
        out_words=[w for s in produced["segments"] for w in words(s["text"])]
        seq=SequenceMatcher(None,control_words,out_words,autojunk=False).find_longest_match()
        checks[kind]=dict(start=start,end=end,ground_truth_words=control_words,isolated_words=out_words,
                          longest_contiguous_match=control_words[seq.a:seq.a+seq.size],
                          clip_sha256=sha(clip),raw_frame_range=[round(start*rate),round(end*rate)],
                          prediction_sha256=sha(dest),waveform=identity)
    result=dict(dataset_revision=lock["sha"],metadata_sha256=sha(metadata),terminal_matches=cases,control_file=name,
                controls=checks,scope="Literal terminal word anchors and two raw windows around the first recording's stop. Cropped decodes are diagnostic. Published full-split scores retain all audio.")
    dest=BASE/"evidence/inputs/moss-podcast-stop-control.json"
    dest.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print([(k,len(r["longest_contiguous_match"]),len(r["ground_truth_words"])) for k,r in checks.items()],flush=True)


if __name__=="__main__":
    main()
