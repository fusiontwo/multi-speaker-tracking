"""Recover all RAMC test bytes via the pinned test archive and apply the original test partition and RTTM writer."""
import argparse
from contextlib import chdir
import gzip
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from unittest.mock import patch

import requests
import soundfile as sf

from common.file_hash import sha256_file as digest
from scripts.acquire_magicdata_ramc import ARCHIVE_SHA256
from scripts.prepare_magicdata_test import REV, SCRIPT, SCRIPT_SHA, write_test_manifest

PACKAGE_SHA = "f586de2c855682ddf13aa3ff6905aee007496b2e9501af7f9f1987c8e8eb2156"
PACKAGE_REV = "79d508c3c3de40a0db55135f78113a7dfe6066d2"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("package","original_identity","work","receipt"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    work=a.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    identity=json.loads(a.original_identity.read_text())
    if digest(a.package)!=PACKAGE_SHA or not identity["gzip_crc_verified"] or identity["archive_sha256"]!=ARCHIVE_SHA256:
        raise ValueError("Wrong archive identity")
    with requests.Session() as session:
        for part in ("train","dev","test"):
            source=f"https://raw.githubusercontent.com/MagicHub-io/MagicData-RAMC/{REV}/tsv/{part}.tsv"
            res=session.get(source,timeout=30)
            res.raise_for_status()
            (work/(part+".tsv")).write_bytes(res.content)
        res=session.get(SCRIPT,timeout=30)
        res.raise_for_status()
        (work/"prepare_magicdata_180h.py").write_bytes(res.content)
    ids={part:[Path(l).stem for l in (work/(part+".tsv")).read_text().splitlines()] for part in ("train","dev","test")}
    all_ids=[s for names in ids.values() for s in names]
    roster=set(ids["test"])
    if [len(v) for v in ids.values()]!=[289,19,43] or len(set(all_ids))!=351:
        raise ValueError("Noncanonical corpus split")
    recipe=work/"prepare_magicdata_180h.py"
    if digest(recipe)!=SCRIPT_SHA or not all(set(identity[k])==roster for k in ("original_audio_sha256","original_transcript_sha256")):
        raise ValueError("Original tar identities and publisher's test split disagree")
    audio,text=work/"wav",work/"txt"
    audio.mkdir(exist_ok=True)
    text.mkdir(exist_ok=True)
    waves,transcripts={},{}
    with gzip.open(a.package,"rb") as gz, tarfile.open(fileobj=gz,mode="r|") as tar:
        for member in tar:
            path=PurePosixPath(member.name)
            if not member.isfile() or path.suffix not in (".wav",".txt"):
                continue
            sid=path.stem
            if sid not in roster:
                raise ValueError(f"Unexpected test-only package member {path}")
            is_audio=path.suffix==".wav"
            records=waves if is_audio else transcripts
            if sid in records:
                raise ValueError(f"Duplicate test item {sid}")
            want=identity["original_audio_sha256" if is_audio else "original_transcript_sha256"][sid]
            dest=(audio if is_audio else text)/path.name
            tmp=dest.with_suffix(".partial")
            with tar.extractfile(member) as source, tmp.open("wb") as target:
                shutil.copyfileobj(source,target,length=1<<20)
            if digest(tmp)!=want or tmp.stat().st_size!=member.size:
                raise ValueError(f"Redistributed bytes differ from the publisher's original {sid}")
            tmp.replace(dest)
            if is_audio:
                info=sf.info(dest)
                if info.samplerate!=16000:
                    raise ValueError("Unexpected WAV sample rate")
                records[sid]=dict(path=str(dest),sha256=want,sample_rate=info.samplerate,
                        samples=info.frames,channels=info.channels,seconds=info.duration)
            else:
                records[sid]=want
        while gz.read(1<<20):
            pass
    if set(waves)!=roster or set(transcripts)!=roster:
        raise ValueError("Incomplete test delivery")
    source=recipe.read_text()
    for before,after in (('"/home/chenyifan/Datasets_3/MDT2021S003/TXT"',repr(str(text))),
                         ('"/home/chenyifan/Datasets_3/MDT2021S003/WAV"',repr(str(audio))),
                         ("for index, txt_file in enumerate(txt_files):",
                          "for index, txt_file in enumerate(txt_files):\n        if index >= 43: break")):
        if source.count(before)!=1:
            raise ValueError("Unknown publisher recipe")
        source=source.replace(before,after)
    ls=os.listdir
    def official_inventory(path):
        if Path(path)==text:
            return [s+".txt" for s in all_ids]
        if Path(path)==audio:
            return [s+".wav" for s in all_ids]
        return ls(path)
    with chdir(work),patch.object(os,"listdir",official_inventory):
        exec(compile(source,str(recipe),"exec"),{"__name__":"__main__"})
    emitted=[l.split()[0] for l in (work/"wav.scp_test").read_text().splitlines()]
    if emitted!=ids["test"]:
        raise ValueError("Original split generator and independently fetched test.tsv disagree")
    manifest=work/"test_manifest.jsonl"
    write_test_manifest(emitted,waves,work/"rttm_gt_test",manifest)
    result=dict(full_test=True, publisher_split_sha256={k:digest(work/(k+".tsv")) for k in ids},
        recipe_sha256=SCRIPT_SHA,recipe_revision=REV,publisher_archive_sha256=ARCHIVE_SHA256,
        original_member_receipt_sha256=digest(a.original_identity),test_transport_revision=PACKAGE_REV,
        test_transport_sha256=PACKAGE_SHA,gzip_crc_verified=True, test_originals=waves, transcript_sha256=transcripts,
        manifest_sha256=digest(manifest),rttm_sha256=digest(work/"rttm_gt_test"),
        rttm_turns=len((work/"rttm_gt_test").read_text().splitlines()),
        scope="Full publisher roster supplies the directory listings. Original numeric sorter and test annotation body unchanged. Stop at the first non-test recording. All 43 WAV and 43 TXT payloads match previously streamed original OpenSLR members.")
    a.receipt.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
