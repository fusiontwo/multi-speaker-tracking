"""Run the existing PATSE simulator against the pinned Git pointers and LFS audio on disk."""
import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import numpy as np
import requests
from common.file_hash import sha256_file
from baselines.patse import simulated_dialogues as simulation


class OriginalNoiseFiles:
    def __init__(self, index, repository):
        self.index=json.loads(index.read_text())
        self.git=repository
        self.reads=Counter()
        if (self.index["plan_sha256"]!=sha256_file(simulation.ROOT/"scenes.jsonl")
                or self.index["noise_tree"]!=json.loads(simulation.CONFIG.read_text())["dns_noise_tree"]
                or self.index["verified_payloads"]!=3360):
            raise ValueError("Incomplete registered noise source")

    def get(self,url,timeout=None):
        link=urlsplit(url)
        commit=self.index["commit"]
        prefixes={"raw.githubusercontent.com":f"/microsoft/DNS-Challenge/{commit}/datasets/noise/",
                  "media.githubusercontent.com":f"/media/microsoft/DNS-Challenge/{commit}/datasets/noise/"}
        prefix=prefixes.get(link.hostname)
        if link.scheme!="https" or not prefix or not link.path.startswith(prefix) or link.query:
            raise ValueError(f"Unknown DNS source URL: {url}")
        name=unquote(link.path[len(prefix):])
        track=self.index["sources"][name]
        if link.hostname=="raw.githubusercontent.com":
            data=subprocess.check_output(["git","-C",str(self.git),"cat-file","blob",track["git_blob"]])
        else:
            data=(Path(self.index["directory"])/(track["sha256"]+".wav")).read_bytes()
        # The unchanged simulator checks the Git blob and LFS length and SHA before decoding.
        response=requests.Response()
        response.url=url
        response.status_code=200
        response._content=data
        self.reads[link.hostname]+=1
        return response


@contextmanager
def local_sources(transport):
    from baselines.spatialnet.verified_source import VerifiedSpeech

    with ExitStack() as stack:
        stack.enter_context(patch.object(simulation,"requests",transport))
        for backend in ("viewer","parquet"):
            stack.enter_context(patch.object(VerifiedSpeech,backend,side_effect=RuntimeError("Speech source is absent from the verified local cache")))
        yield


def compare(transport):
    rooms=[json.loads(l) for l in (simulation.ROOT/"scenes.jsonl").open()]
    results={}
    cfg=json.loads(simulation.CONFIG.read_text())
    for split in ("train","dev"):
        room=next(r for r in rooms if r["split"]==split)
        with TemporaryDirectory() as direct, TemporaryDirectory() as offline:
            online,original=simulation.get_noise(room["noise"],cfg["dns_commit"],direct)
            with local_sources(transport):
                retained,local=simulation.get_noise(room["noise"],cfg["dns_commit"],offline)
        if original!=local or not np.array_equal(online,retained):
            raise ValueError(f"Online and disk-backed native DNS inputs differ for {room['session']}")
        results[split]=dict(session=room["session"],name=room["noise"]["name"],file_sha256=local,
                            samples=len(online),resampled_float32le_sha256=hashlib.sha256(online.astype("<f4").tobytes()).hexdigest())
    all_inputs = {}
    totals = Counter()
    folder = Path(transport.index["directory"])
    with local_sources(transport):
        for room in sorted(rooms, key=lambda item: item["session"]):
            samples, source = simulation.get_noise(room["noise"], cfg["dns_commit"], folder)
            if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
                raise ValueError(f"Invalid native DNS waveform for {room['session']}")
            digest = hashlib.sha256(samples.astype("<f4", copy=False).tobytes()).hexdigest()
            all_inputs[room["session"]] = dict(samples=len(samples), source=source, pcm_f32le=digest)
            totals[room["split"]] += 1
    if totals != {"train": 3000, "dev": 360} or len(all_inputs) != len(rooms):
        raise ValueError(f"Incomplete native DNS decoding: {totals}")
    return dict(online_controls=results, rooms_by_split=dict(totals), decoded=all_inputs)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index",type=Path)
    parser.add_argument("git_directory",type=Path)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("action",choices=("compare","train-dialogue"))
    parser.add_argument("arguments",nargs=argparse.REMAINDER)
    a=parser.parse_args()
    transport=OriginalNoiseFiles(a.index,a.git_directory)
    report=dict(index_sha256=sha256_file(a.index), simulator_sha256=sha256_file(simulation.__file__),
                transport_sha256=sha256_file(__file__),action=a.action)
    if a.action=="compare":
        report["original_native_decoding"]=compare(transport)
    else:
        report["arguments"]=a.arguments
        with local_sources(transport):
            sys.argv=["scripts.train_patse_dialogue_loss",*a.arguments]
            runpy.run_module("scripts.train_patse_dialogue_loss",run_name="__main__")
    report["disk_requests_by_official_host"]=dict(transport.reads)
    with a.receipt.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
