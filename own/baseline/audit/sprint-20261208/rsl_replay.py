"""Verify phrase identities using other recordings of the same loudspeaker playback."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy import fft, signal
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
ART = HERE.parents[1]/'.artifacts'
OUT = ART/'outputs/rsl-published-transcripts-20261209'
DATA = ART/'outputs/phasecoder-llm-20261202/data'
ROSTER = ART/'outputs/phasecoder-paperfaithful-20261202/A/rsl/rsl-dev.json'
ARCHIVE = ART/'data/rsl2019-archive-20261202/RSL2019.tar.gz'
POSITIONS = ((100, 45), (100, 135), (150, 225), (150, 315))
BANK = OUT/'verified-replay-features.npz'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def features(mono):
    # Average short-time log power in speech bands. Temporal centering per band
    # removes a constant room/microphone frequency response. Padding is silence.
    samples = np.pad(mono.astype('f4'), (200, 200))
    frames = np.lib.stride_tricks.sliding_window_view(samples, 400)[::160]
    spec = np.abs(fft.rfft(frames*np.hanning(400).astype('f4'), n=512))**2
    edges = np.unique(np.round(np.geomspace(3, 242, 25)).astype(int))
    bands = np.stack([spec[:, i:j].mean(axis=1) for i,j in zip(edges[:-1], edges[1:], strict=True)], axis=1)
    log = np.log1p(bands / max(float(np.quantile(bands, 0.95))*1e-3, 1e-12))
    log -= log.mean(axis=0)
    magnitude = np.sqrt(np.square(log).sum())
    if not np.isfinite(magnitude) or magnitude == 0:
        raise ValueError('Replay has no measurable spectral envelope')
    return (log/magnitude).astype('f4')


def create_bank():
    rows = json.loads(ROSTER.read_bytes())['recordings']
    wanted = {r['member']:r for r in rows if (r['distance_cm'],r['azimuth_deg']) in POSITIONS}
    counts = Counter((r['speaker'], r['phrase']) for r in wanted.values())
    assert len(counts)==180 and set(counts.values())=={len(POSITIONS)}
    saved = {}
    with tarfile.open(ARCHIVE, 'r|gz') as archive:
        for info in archive:
            if info.name not in wanted:
                continue
            r = wanted[info.name]
            raw = archive.extractfile(info).read()
            assert hashlib.sha256(raw).hexdigest()==r['raw_sha256']
            freq, pcm = wavfile.read(io.BytesIO(raw))
            assert (freq, pcm.shape, pcm.dtype)==(48000, (r['samples'],4), np.dtype('i2'))
            mono = signal.resample_poly(pcm.astype('f4').mean(axis=1), 1, 3)
            saved[info.name] = features(mono)
            if len(saved)==len(wanted):
                break
    assert set(saved)==set(wanted)
    ordered = sorted(saved)
    OUT.mkdir(parents=True, exist_ok=True)
    temp = BANK.with_suffix('.tmp.npz')
    np.savez_compressed(temp, keys=ordered, lengths=[len(saved[k]) for k in ordered],
                        data=np.concatenate([saved[k] for k in ordered]), roster_sha256=sha(ROSTER))
    temp.replace(BANK)
    print(f'Verified {len(saved)} replays from {ARCHIVE}', flush=True)


def read_arrays(path, length_key):
    with np.load(path, allow_pickle=False) as z:
        data, keys, lengths = z['data'], z['keys'].tolist(), z[length_key]
    offsets = np.cumsum([0, *map(int, lengths)])
    assert len(set(keys)) == len(keys) == len(lengths) and offsets[-1] == len(data)
    return {key:data[a:b] for key,a,b in zip(keys, offsets[:-1], offsets[1:], strict=True)}


def match():
    ref = read_arrays(BANK,'lengths')
    with np.load(BANK,allow_pickle=False) as z:
        assert z['roster_sha256'].item()==sha(ROSTER)
    pcm = read_arrays(DATA/'rsl-mono.npz','lens')
    metadata = {v['member']:v for v in json.loads(ROSTER.read_bytes())['recordings']}
    feats = {k:features(v) for k,v in pcm.items()}
    max_frames = max(len(v) for v in (*ref.values(), *feats.values()))
    n_fft = fft.next_fast_len(2*max_frames-1)
    matches = {}
    for speaker in sorted({metadata[k]['speaker'] for k in pcm}):
        speaker_keys = sorted(k for k in ref if metadata[k]['speaker']==speaker)
        ref_fft = np.stack([fft.rfft(ref[k], n_fft, axis=0).conj() for k in speaker_keys])
        for key in sorted(k for k in pcm if metadata[k]['speaker']==speaker):
            f = fft.rfft(feats[key], n_fft, axis=0)
            spectra = np.einsum('kfb,fb->kf',ref_fft,f)
            corr = fft.irfft(spectra, n_fft, axis=1).max(axis=1)
            by_position = {}
            for distance, angle in POSITIONS:
                if (metadata[key]['distance_cm'],metadata[key]['azimuth_deg'])==(distance,angle):
                    continue
                cand = sorted(((float(s), metadata[k]['phrase']) for k,s in zip(speaker_keys,corr,strict=True)
                              if (metadata[k]['distance_cm'],metadata[k]['azimuth_deg'])==(distance,angle)),reverse=True)
                assert len(cand)==30
                by_position[f'{distance}cm_{angle}deg'] = dict(phrase=cand[0][1],correlation=cand[0][0],
                                                               runner_up=cand[1][1],second_correlation=cand[1][0])
            matches[key] = dict(filename_phrase=metadata[key]['phrase'],positions=by_position)
    result = dict(roster_sha256=sha(ROSTER), bank_sha256=sha(BANK), pcm_sha256=sha(DATA/'rsl-mono.npz'),
                  reference_recordings=len(ref), positions=POSITIONS, queries=len(matches), matches=matches)
    (HERE/'rsl-replay.json').write_text(json.dumps(result,indent=1)+'\n')


def verify_conflicts():
    """Check the two proposed identities directly on signed PCM, independent of the envelope matcher."""
    binding = json.loads((OUT/'references.json').read_bytes())
    replay = json.loads((HERE/'rsl-replay.json').read_bytes())
    metadata = {v['member']:v for v in json.loads(ROSTER.read_bytes())['recordings']}
    pcm_path = DATA/'rsl-mono.npz'
    assert sha(pcm_path)==replay['pcm_sha256'] and sha(ROSTER)==replay['roster_sha256']
    queries = read_arrays(pcm_path,'lens')
    conflicts = {k:v for k,v in binding['recordings'].items() if v['filename_id']!=v['archived_id']}
    wanted = {(metadata[k]['speaker'], pos, phrase) for k,v in conflicts.items()
              for pos in POSITIONS for phrase in (v['filename_id'],v['archived_id'])}
    anchors = {k:(r['speaker'],(r['distance_cm'],r['azimuth_deg']),r['phrase']) for k,r in metadata.items()
               if (r['speaker'],(r['distance_cm'],r['azimuth_deg']),r['phrase']) in wanted}
    assert len(anchors)==len(wanted)
    wave = {}
    with tarfile.open(ARCHIVE,'r|gz') as archive:
        for info in archive:
            if info.name not in anchors:
                continue
            raw = archive.extractfile(info).read()
            assert hashlib.sha256(raw).hexdigest()==metadata[info.name]['raw_sha256']
            hz, samples = wavfile.read(io.BytesIO(raw))
            assert hz==48000 and samples.dtype==np.int16 and samples.shape[1]==4
            y = signal.resample_poly(samples.astype('f8').mean(axis=1),1,3)
            y -= y.mean()
            wave[anchors[info.name]] = y/np.linalg.norm(y)
            if len(wave)==len(wanted):
                break
    assert set(wave)==wanted
    checked, corrections = {}, {}
    for k,record in conflicts.items():
        y = queries[k].astype('f8')
        y -= y.mean()
        y /= np.linalg.norm(y)
        filename, previous = record['filename_id'],record['archived_id']
        comparisons = {}
        envelope = replay['matches'][k]['positions']
        for pos in POSITIONS:
            tag = f'{pos[0]}cm_{pos[1]}deg'
            if tag not in envelope:
                continue
            scores = {phrase:float(np.max(np.abs(signal.correlate(y,wave[metadata[k]['speaker'],pos,phrase],
                                                                 mode='full',method='fft'))))
                      for phrase in (filename,previous)}
            comparisons[tag] = dict(filename=scores[filename],archived=scores[previous],
                                    envelope_winner=envelope[tag]['phrase'])
        supported = all(v['filename']>v['archived'] and v['envelope_winner']==filename for v in comparisons.values())
        if len(comparisons)>=3 and supported and record['published_lexicon_asr_id'] in (None, filename):
            corrections[k]=filename
        checked[k]=comparisons
    counts = Counter()
    for k,r in binding['recordings'].items():
        votes = Counter(v['phrase'] for v in replay['matches'][k]['positions'].values())
        winner, support = votes.most_common(1)[0]
        total = sum(votes.values())
        counts['strict_majorities']+=support*2>total
        counts['agreed_with_archived_by_majority']+=support*2>total and winner==r['archived_id']
        counts['unanimous']+=support==total
        counts['unanimous_and_agreed_with_archived']+=support==total and winner==r['archived_id']
    evidence = dict(binding_sha256=sha(OUT/'references.json'),replay_sha256=sha(HERE/'rsl-replay.json'),
                    scored_members=len(binding['recordings']),spectral_votes=counts,
                    waveform_checks=checked,corrections=corrections)
    (HERE/'rsl-confirmed-phrases.json').write_text(json.dumps(evidence,indent=1)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true',help='Stream the released recordings and verify their archive hashes')
    parser.add_argument('--verify-conflicts',action='store_true',help='Check filename disagreements directly against PCM')
    args=parser.parse_args()
    if args.verify_conflicts:
        verify_conflicts()
    else:
        if args.build:
            create_bank()
        match()
