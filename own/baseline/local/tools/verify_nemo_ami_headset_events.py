"""Compare Nemotron's first extra SDM tracks with synchronous original AMI headset signals."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import wave
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import requests

from verify_nemo_ami_manual_events import base, read, root, rttm, sha

evidence = base/'evidence/inputs'
folder = root/'outputs/nemo-ami-headset-event-audit'
rate = 16000
frames = 64 * rate
last_byte = 2 * frames + 255
origin = 'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus'


def get_prefix(uid, channel):
    url = f'{origin}/{uid}/audio/{uid}.{channel}.wav'
    destination = folder/f'{uid}.{channel}.npz'
    receipt = destination.with_suffix('.json')
    if receipt.exists():
        proof = read(receipt)
        assert proof['url'] == url and sha(destination) == proof['npz_sha256']
        with np.load(destination, allow_pickle=False) as archive:
            raw = archive['prefix'].tobytes()
    else:
        for address in (url,url.replace('/amicorpus/','//amicorpus/')):
            try:
                with requests.get(address,headers={'Range': f'bytes=0-{last_byte}','Accept-Encoding':'identity'},
                                  stream=True,timeout=(8,40)) as response:
                    response.raise_for_status()
                    match = re.fullmatch(r'bytes 0-(\d+)/(\d+)', response.headers.get('Content-Range',''))
                    if response.status_code!=206 or not match or int(match[1])!=last_byte:
                        raise OSError('The server did not return the requested prefix.')
                    raw=response.content
                    break
            except (requests.RequestException,OSError):
                if address!=url:
                    raise
        assert len(raw) == last_byte+1 and int(match[2]) > len(raw)
        pending = destination.with_suffix('.pending')
        with pending.open('wb') as sink:
            np.savez_compressed(sink, prefix=np.frombuffer(raw, dtype=np.uint8))
        pending.replace(destination)
        proof = dict(url=url, content_range=response.headers['Content-Range'], sha256=hashlib.sha256(raw).hexdigest(),
                     npz_sha256=sha(destination), path=str(destination.relative_to(root)))
        receipt.write_text(json.dumps(proof,indent=2)+'\n')
    assert hashlib.sha256(raw).hexdigest() == proof['sha256']
    with wave.open(io.BytesIO(raw)) as source:
        assert (source.getframerate(),source.getnchannels(),source.getsampwidth()) == (rate,1,2)
        samples = np.frombuffer(source.readframes(frames),dtype='<i2')
    assert samples.shape == (frames,)
    return channel, samples, proof


def level(samples):
    x = samples.astype(np.float64)
    ac = np.sqrt(np.mean((x - x.mean())**2))
    return float(20*np.log10(ac / 32768)) if ac else None


def delay_control(array, headset, start, end):
    """Estimate a delay on the first half and apply that one delay to the second half."""
    limit = 512  # 32 ms at the native 16 kHz.
    middle = (start+end)//2
    assert start>=limit and end+limit<=len(array) and len(headset)==len(array)
    x = array[start-limit:middle+limit].astype(np.float64)
    y = headset[start:middle].astype(np.float64)
    y -= y.mean()
    n=len(y)
    sums=np.r_[0.,x.cumsum()]
    squares=np.r_[0.,(x*x).cumsum()]
    energy=squares[n:]-squares[:-n]-(sums[n:]-sums[:-n])**2/n
    norm=np.sqrt(np.maximum(0.,energy))*np.linalg.norm(y)
    cross=np.divide(np.correlate(x,y,mode='valid'),norm,out=np.zeros_like(norm),where=norm>0)
    index=int(np.argmax(np.abs(cross)))
    lag=index-limit
    a=array[middle+lag:end+lag].astype(np.float64)
    b=headset[middle:end].astype(np.float64)
    a-=a.mean()
    b-=b.mean()
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    return dict(array_lag_samples=lag, fit_r=float(cross[index]), held_out_r=float(a@b/norm) if norm else None)


def main():
    folder.mkdir(exist_ok=True)
    synthetic=np.random.default_rng(20261127).integers(-2000,2001,8000,dtype=np.int16)
    delay_test=delay_control(np.roll(-synthetic,73),synthetic,1600,3200)
    assert delay_test['array_lag_samples']==73 and abs(delay_test['held_out_r']+1)<1e-12
    annotation = root/'docs/ami-anno.zip'
    assert sha(annotation) == read(base/'locks/ami-annotations.json')['sha256']
    with ZipFile(annotation) as archive:
        raw_meetings = archive.read('corpusResources/meetings.xml')
    metadata = {m.get('observation'):m for m in ElementTree.fromstring(raw_meetings).iter('meeting')}
    records = read(evidence/'nemo-ami-sdm-manual-event-overlap.json')['SDM']['0.32']
    raw_manifest = [json.loads(line) for line in (root/'outputs/nemo-sdm-0.32/audio.jsonl').read_text().splitlines()]
    meetings = {}
    for uid, record in records.items():
        row, = [r for r in raw_manifest if Path(r['audio_filepath']).stem == uid]
        # Verify the sparse far-field control against the actual end-to-end inference input.
        original = Path(row['audio_filepath'])
        assert sha(original) == record['raw_wave_sha256']
        directory = f'{origin}/{uid}/audio/'
        agents = {s.get('channel'):s.get('nxt_agent') for s in metadata[uid].findall('speaker')}
        numbers = sorted(agents, key=int)
        assert len(numbers) == len(set(agents.values())) >= 3
        channels = ['Array1-01', *['Headset-'+n for n in numbers]]
        with ThreadPoolExecutor(max_workers=3) as pool:
            input_rows = list(pool.map(lambda c: get_prefix(uid,c), channels))
        signals = {c:x for c,x,_ in input_rows}
        with wave.open(str(original)) as local:
            assert local.getframerate() == rate and local.getsampwidth() == 2
            assert local.readframes(frames) == signals['Array1-01'].tobytes()
        reference = Path(row['rttm_filepath'])
        assert sha(reference) == record['reference_sha256']
        intervals = [(max(0,round(float(s)*rate)),min(frames,round(float(e)*rate)),k.split('.')[-1])
                     for s,e,k in rttm(reference) if s<64 and e>0]
        active = {agent:np.zeros(frames,dtype=bool) for agent in sorted(set(agents.values()))}
        for s,e,agent in intervals:
            assert agent in active
            active[agent][s:e] = True
        n_active = sum(mask.astype(np.int8) for mask in active.values())
        mapping = {'Headset-'+n:agents.get(n) for n in numbers}
        def levels(selection):
            return {c:level(signals[c][selection]) for c in channels}
        track, = record['tracks']
        s,e = (round(v*rate) for v in track['first_rttm_span_s'])
        assert 0 <= s < e <= frames
        def lags(start,end):
            return {c:delay_control(signals['Array1-01'],signals[c],start,end) for c in mapping}
        reference_levels = {agent:dict(seconds=float(mask.sum())/rate, ac_rms_dbfs=levels(mask)) for agent in active
                            if (mask := active[agent] & (n_active==1)).any()}
        for agent,control in reference_levels.items():
            exclusive=active[agent] & (n_active==1)
            exclusive[:512]=False
            exclusive[-512:]=False
            edges=np.flatnonzero(np.diff(np.r_[False,exclusive,False].astype(np.int8)))
            for a,b in edges.reshape(-1,2):
                if b-a>=e-s:
                    start=int(a)
                    end=start+e-s
                    control['earliest_equal_length_segment']=dict(samples=[start,end],correlations=lags(start,end))
                    break
        meetings[uid] = dict(recording_directory=directory, headset_agents=mapping,
                             sources={c:proof for c,_,proof in input_rows}, raw_sdm_input_sha256=sha(original),
                             sdm_prefix_pcm_sha256=hashlib.sha256(signals['Array1-01'].tobytes()).hexdigest(),
                             first_extra_track=dict(seconds=track['first_rttm_span_s'],samples=e-s,ac_rms_dbfs=levels(slice(s,e)),
                                                   manual_events=track['first_manual_events'],correlations=lags(s,e)),
                             single_reference_speaker=reference_levels,
                             no_reference_speaker=dict(seconds=float((n_active==0).sum())/rate,ac_rms_dbfs=levels(n_active==0)))
    report = dict(corpus_clock_source='https://groups.inf.ed.ac.uk/ami/corpus/',
                  annotation_sha256=sha(annotation), meeting_map_sha256=hashlib.sha256(raw_meetings).hexdigest(),
                  trace_sha256=sha(evidence/'nemo-ami-sdm-manual-event-overlap.json'), duration_s=64, meetings=meetings,
                  delay_control_synthetic=delay_test, delay_search_samples=[-512,512],
                  scope='AC RMS of the recorded PCM on the original clock. Headset levels can include other speakers, '
                        'background sound and microphone gain differences. No threshold or speaker reassignment was applied.')
    dest = evidence/'nemo-ami-sdm-headset-events.json'
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for uid,row in meetings.items():
        print(uid,row['headset_agents'],row['first_extra_track']['ac_rms_dbfs'])


if __name__ == '__main__':
    main()
