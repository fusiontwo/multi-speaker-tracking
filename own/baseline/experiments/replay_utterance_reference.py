"""Recover original utterance boundaries only when source text and waveform both verify."""
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

import numpy as np
from scipy.signal import correlate,correlation_lags
import soundfile as sf

from baselines.patse.transcribe import tokens
from evaluation.http_range_stream import RangeStream
from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.patse_asr_control import DATASET, REV, verified_download
from huggingface_hub import HfApi
from scripts.acquire_librispeech460_local import HashingReader
from urllib.parse import quote

ROOT = Path('results/metrics/replay_utterance_references')
URL = 'https://www.openslr.org/resources/12/test-clean.tar.gz'
MD5 = '32fa31d27d2e1cad72775fee3f4849a9'


def source_data():
    audios, texts = {}, {}
    with RangeStream(URL,connections=4,chunk_bytes=4*1024**2) as s:
        reader = HashingReader(s)
        with tarfile.open(fileobj=reader,mode='r|gz') as tar:
            for member in tar:
                name = Path(member.name)
                if name.name.endswith('.trans.txt'):
                    for ln in tar.extractfile(member).read().decode().splitlines():
                        uid,text = ln.split(' ',1)
                        if uid in texts:
                            raise ValueError('Duplicate original transcript')
                        texts[uid] = tokens(text)
                elif name.suffix == '.flac':
                    if name.stem in audios:
                        raise ValueError('Duplicate original utterance')
                    audios[name.stem] = tar.extractfile(member).read()
        while reader.read(1024**2):
            pass
    if reader.md5.hexdigest() != MD5 or set(audios)!=set(texts):
        raise ValueError('Incomplete or unverifiable LibriSpeech source corpus')
    return audios,texts,dict(url=URL,MD5=MD5,sha256=reader.sha.hexdigest(),archive_bytes=reader.bytes,utterances=len(texts))


def partition(words, originals):
    by_first = defaultdict(list)
    for uid,seq in originals.items():
        by_first[seq[0]].append((uid,seq))
    paths = {0:[()]}
    for i,token in enumerate(words):
        if i not in paths:
            continue
        for uid,seq in by_first[token]:
            if words[i:i+len(seq)] != seq:
                continue
            end = i+len(seq)
            existing = paths.setdefault(end,[])
            if len(existing)<2:
                existing.extend((route+(uid,)) for route in paths[i][:2-len(existing)])
    return [list(x) for x in paths.get(len(words),[])]


def locate(x, template, fs):
    reference = template.astype('float64')
    reference -= reference.mean()
    signal = x.astype('float64')
    signal -= signal.mean()
    if len(signal)<len(reference):
        return dict(accepted=False,reason='source longer than playback')
    # Search full lag so leading or trailing silence at corpus cuts does not reject a valid utterance.
    xc = correlate(signal,reference,mode='full',method='fft')
    peak = int(np.argmax(abs(xc)))
    offset = int(correlation_lags(len(signal),len(reference))[peak])
    src_start = max(0,-offset)
    src_end = min(len(reference),len(signal)-offset)
    if src_end<=src_start:
        return dict(accepted=False,reason='no registered samples')
    clip = reference[src_start:src_end]
    target = signal[src_start+offset:src_end+offset]
    energy = float(np.dot(clip,clip)/max(np.dot(reference,reference),1e-15))
    cosine = float(abs(np.dot(target,clip))/max(np.linalg.norm(target)*np.linalg.norm(clip),1e-15))
    # Speech support uses 20ms RMS cells above -45 dB of the loudest cell,
    # only to exclude edge silence after independently verifying signal identity.
    win = fs//50
    padded = np.pad(reference,(0,(-len(reference))%win))
    e = np.mean(padded.reshape(-1,win)**2,axis=1)
    active = np.flatnonzero(e>e.max()*10**(-45/10))
    if not len(active):
        return dict(accepted=False,reason='silent canonical source')
    a,b = int(active[0]*win+offset),int(min(len(reference),(active[-1]+1)*win)+offset)
    good = energy>=.995 and cosine>=.98 and a>=0 and b<=len(x)
    return dict(accepted=bool(good),cosine=cosine,energy_retained=energy,offset_samples=offset,
                start_sample=max(0,a),end_sample=min(len(x),b),start=max(0,a)/fs,end=min(len(x),b)/fs)


def main():
    ROOT.mkdir(exist_ok=True)
    clean = read_jsonl('results/metrics/patse_original_asr/clean_sources.jsonl')
    spec = dict(scope='Independent annotation recovery; all 285 distinct clean playback streams. Match the entire target transcript uniquely to a sequence of canonical same-speaker test-clean utterances, then verify each source with >=.98 full-waveform cosine, >=.995 retained source energy and full active support. Unresolved material remains unscored. Original 20 ms RMS edge support threshold -45 dB relative to peak cell is an analysis choice.',
                source_index_sha256=digest('results/metrics/patse_original_asr/clean_sources.jsonl'),
                driver_sha256=digest(__file__),dataset_revision=REV,archive=URL,md5=MD5)
    lock = ROOT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text()) != spec:
        raise ValueError('New annotation-recovery protocol requires a separate output root')
    lock.write_text(json.dumps(spec,indent=2)+'\n')
    audio,texts,receipt = source_data()
    by_speaker = defaultdict(dict)
    for key,words in texts.items():
        by_speaker[key.split('-')[0]][key]=words
    api = HfApi().dataset_info(DATASET,revision=REV,files_metadata=True)
    index = {f.rfilename:f.lfs.sha256 for f in api.siblings if f.lfs}
    base_url=f'https://huggingface.co/datasets/{DATASET}/resolve/{REV}/'
    def recognize(item):
        speaker=re.search(item['speaker']+r'-(\d+)',item['session'])[1]
        partitions=partition(item['reference'],by_speaker.get(speaker,{}))
        out=dict(path=item['path'],session=item['session'],slot=item['speaker'],speaker=speaker,
                 text_partitions=len(partitions),source_hash=index[item['path']],reference_blob=item['reference_blob'],segments=[])
        if len(partitions)!=1:
            return out
        source=verified_download(base_url+quote(item['path']),index[item['path']])
        x,sr=sf.read(io.BytesIO(source),dtype='float32')
        if x.ndim!=1 or sr!=16000:raise ValueError('Unexpected clean source format')
        for uid in partitions[0]:
            t,fs=sf.read(io.BytesIO(audio[uid]),dtype='float32')
            if fs!=sr or t.ndim!=1:raise ValueError('Unexpected canonical LibriSpeech format')
            out['segments'].append(dict(uid=uid,text=texts[uid],flac_sha256=hashlib.sha256(audio[uid]).hexdigest(),**locate(x,t,fs)))
        # Duplicates or reordered matches are ambiguous and excluded from timing analyses.
        accepted=[s for s in out['segments'] if s['accepted']]
        if any(a['end']>b['start']+.04 for a,b in zip(accepted,accepted[1:])):
            for s in out['segments']:
                s.update(accepted=False,reason='overlapping or reordered transcript partition')
        return out
    rows=[]
    with ThreadPoolExecutor(2) as pool:
        for row in pool.map(recognize,clean):
            rows.append(row)
            if len(rows)%25==0:print(len(rows),flush=True)
    write_jsonl(ROOT/'streams.jsonl',rows)
    segments=[s for r in rows for s in r['segments']]
    done=dict(original_archive=receipt,streams=len(rows),unique_text_partition=sum(r['text_partitions']==1 for r in rows),
        utterance_instances=len(segments),verified_instances=sum(s['accepted'] for s in segments),
        verified_distinct_sources=len({s['uid'] for s in segments if s['accepted']}),
        protocol_sha256=digest(lock),stream_records_sha256=digest(ROOT/'streams.jsonl'))
    (ROOT/'summary.json').write_text(json.dumps(done,indent=2)+'\n')
    print(json.dumps(done,indent=2))


if __name__=='__main__':
    main()
