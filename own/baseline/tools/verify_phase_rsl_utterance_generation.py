"""Compare RSL's archived utterance cuts to original WAVs and both PhaseCoder frame rosters."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy import signal
from scipy.io import loadmat, wavfile

from verify_phase_rsl_test_conditions import base, read, root, sha


def compare_raw_extents():
    receipt=read(base/'evidence/inputs/phase-rsl-dev-local-independent.json')
    retained=Path(receipt['member_source']).parent

    def load(distance, angle):
        stem=f'RSL_{distance}_{angle}'
        key=f'RSL2019/{distance}cm/{stem}/{stem}_F001_16.wav'
        path=retained/key
        signature=sha(path)
        assert signature==receipt['members'][key]['raw_sha256']
        rate, pcm=wavfile.read(path)
        assert rate==48000 and pcm.dtype==np.int16 and pcm.shape[1]==4
        return dict(member=key, sha256=signature, samples=len(pcm)), signal.resample_poly(pcm.astype(np.float64),1,6,axis=0)

    def align(ref, trial):
        ref=ref-ref.mean()
        trial=trial-trial.mean()
        correlation=signal.correlate(ref,trial,method='fft')
        peak=int(np.argmax(abs(correlation)))
        lag=int(signal.correlation_lags(len(ref),len(trial))[peak])
        first=max(0,lag)
        end=min(len(ref),len(trial)+lag)
        quarters=[]
        for i in range(first,end-1999,2000):
            a,b=ref[i:i+2000],trial[i-lag:i-lag+2000]
            quarters.append(float(np.corrcoef(a,b)[0,1]))
        return dict(lag_at_8k=lag, overlap_samples=end-first, trial_samples=len(trial),
                    full_normalized_correlation=float(correlation[peak]/(np.linalg.norm(ref)*np.linalg.norm(trial))),
                    aligned_250ms_correlations=quarters)

    raw, ref=load(100,135)
    synthetic=np.random.default_rng(0).normal(size=4000)
    assert align(synthetic,synthetic[400:3000])['lag_at_8k']==400
    controls=[]
    for distance,angle in ((100,135),(100,130),(100,140),(150,135)):
        probe,trial=load(distance,angle)
        channels=[align(ref[:,ch],trial[:,ch]) for ch in range(4)]
        if probe==raw:
            assert all(v['lag_at_8k']==0 and np.isclose(v['full_normalized_correlation'],1) for v in channels)
        controls.append(dict(**probe, per_microphone=channels))
    return dict(reference=raw, probes=controls,
                interpretation='Waveform cross-correlation at 8 kHz with a fixed sign convention. A positive lag '
                               'places the trial start later in the reference. It measures acoustic alignment, '
                               'without estimating the original cut offset or identifying a speech mask.')


def compare_positions():
    """Test whether the same six source-duration vectors explain the raw 250 ms windows at all positions."""
    inputs = base/'evidence/inputs'
    corpus = root/'docs/rsl2019-archive-members'
    proof = read(inputs/'phase-rsl-dev-independent.json')
    pilot = read(inputs/'phase-rsl-utterance-generation-pilot.json')
    assert pilot['probe_rows'] == pilot['predicted_250ms_frame_counts_matching_both_decodes'] == 30
    # These are fixed archive members seen in the raw metadata scan, one per published length vector.
    selected = {'F001':('135','f01'), 'F002':('200','f02'), 'F003':('35','f03'),
                'M001':('200','m01'), 'M002':('250','m02'), 'M003':('25','m03')}
    lengths, sources = {}, {}
    for speaker, (angle, key) in selected.items():
        table = corpus/'RSL2019/100cm'/f'RSL_100_{angle}'/(key+'.mat')
        values = loadmat(table)['length0']
        assert values.shape == (30,1) and all(int(v)==v and v>0 for v in values[:,0])
        lengths[speaker] = list(map(int,values[:,0]))
        sources[str(table.relative_to(corpus))] = sha(table)
    script = corpus/'RSL2019/100cm/RSL_100_135/utterance_generation.m'
    assert sha(script) == pilot['scripts'][str(script.relative_to(corpus))]
    checked = []
    for role, key in [('', 'primary'), ('-independent', 'repeat')]:
        database = root/'outputs'/('phase-rsl-dev-fractional'+role)/'probabilities.sqlite3'
        assert sha(database) == proof[key]['database_sha256']
        with sqlite3.connect(database.as_uri()+'?mode=ro', uri=True) as db:
            checked.append(list(db.execute('SELECT member,raw_sha,frames FROM recordings ORDER BY member')))
    assert checked[0] == checked[1] and len(checked[0]) == proof['inferred'] == 25919
    groups = defaultdict(Counter)
    comparisons = []
    exceptional = Counter()
    for member, raw_sha, frames in checked[0]:
        _, distance, angle, speaker, phrase = Path(member).stem.split('_')
        phrase = int(phrase)
        if speaker == 'M003' and phrase == 30:
            continue  # The corpus publisher ends the final utterance at the end of the positional recording.
        source_length = lengths[speaker][phrase-1]
        predicted = (source_length + 1) // 4000  # Inclusive 48 kHz slice, resampled to 16 kHz.
        groups[distance+'cm/'+angle].update(checked=1, matches=int(predicted==frames))
        if speaker == 'F001' and phrase == 30:
            exceptional[frames] += 1
        comparisons.append((member, raw_sha, frames, predicted))
    assert len(groups) == 144 and len(comparisons) == 25919-144 and sum(exceptional.values()) == 143
    identity = hashlib.sha256(json.dumps(comparisons,separators=(',',':')).encode()).hexdigest()
    sample = lengths['F001'][-1]
    result = dict(source_lengths_sha256=sources, script_sha256=sha(script), paired_decodes_sha256=sha(inputs/'phase-rsl-dev-independent.json'),
                  checked=len(comparisons), frame_count_matches=sum(g['matches'] for g in groups.values()),
                  all_match_positions=sorted(n for n,g in groups.items() if g['matches']==g['checked']),
                  per_position=dict(sorted(groups.items())), ordered_comparison_sha256=identity,
                  paired_raw_extent_controls=compare_raw_extents(),
                  F001_phrase30=dict(checked_other_positions=sum(exceptional.values()), observed_frame_histogram=exceptional,
                                     template_16k_samples=sample, template_48k_samples=3*sample+1,
                                     expected_windows=(sample+1)//4000),
                  scope='Applies the 135-degree archive script as a transfer control. '
                        'Other positions may use different cuts, which cannot be inferred solely from these length vectors.')
    path=inputs/'phase-rsl-duration-transfer.json'
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(path)
    print(result['checked'], result['frame_count_matches'], result['all_match_positions'], result['F001_phrase30'])


def compare(pilot, available=False):
    inputs = base/'evidence/inputs'
    corpus = root/'docs/rsl2019-archive-members'
    suffix = '-pilot' if pilot else ('-available' if available else '')
    target = inputs/f'phase-rsl-utterance-generation{suffix}.json'
    snapshot = read(target) if available and target.exists() else None
    if pilot:
        scripts = [corpus/'RSL2019/100cm/RSL_100_135/utterance_generation.m']
    elif available:
        scripts = [corpus/p for p in snapshot['scripts']] if snapshot else sorted(corpus.rglob('utterance_generation.m'))
    else:
        inventory = read(inputs/'phase-rsl-archive-metadata.json')
        assert inventory['complete_archive_checked']
        for row in inventory['members']:
            assert sha(corpus/row['member']) == row['sha256']
        scripts = sorted(corpus.rglob('utterance_generation.m'))
    retained = Path(read(inputs/'phase-rsl-dev-local-independent.json')['member_source']).parent
    peers = [root/'outputs'/('phase-rsl-dev-fractional'+role)/'probabilities.sqlite3'
             for role in ('','-independent')]
    indices = []
    for path in peers:
        with sqlite3.connect(path.as_uri()+'?mode=ro', uri=True) as db:
            indices.append({m:(h,n) for m,h,n in db.execute('SELECT member,raw_sha,frames FROM recordings')})
    assert indices[0] == indices[1] and len(indices[0]) == 25919
    rows = []
    raw_controls = []
    tables, missing, value_hashes = {}, [], defaultdict(set)
    for script in scripts:
        folder = script.parent
        script_hash = sha(script)
        code = script.read_text().replace('\r','')
        assert '2:5)' in code and 'temp = y1(start:start+temp0,:);' in code
        assert "start_point = input(" in code and 'start = start + 48000 + temp0;' in code
        assert 'temp =  y1(start:size(y1,1),:);' in code
        for i, speaker in enumerate(('F001','F002','F003','M001','M002','M003')):
            if pilot and i:
                break
            key = speaker[0].lower()+speaker[2:]
            assert f"load('{key}.mat')" in code and f'{key} = length0.*3;' in code
            table = folder/(key+'.mat')
            relative = str(table.relative_to(corpus))
            if (snapshot and relative not in snapshot['table_files']) or not table.is_file():
                if pilot or (snapshot and relative in snapshot['table_files']):
                    raise FileNotFoundError(table)
                missing.append(relative)
                continue
            table_hash = sha(table)
            tables[relative] = table_hash
            lengths = loadmat(table)['length0']
            assert lengths.shape == (30,1) and np.all(lengths > 0) and np.array_equal(lengths,lengths.astype(np.int64))
            value_hashes[speaker].add(hashlib.sha256(lengths.astype('<i8').tobytes()).hexdigest())
            for phrase, duration in enumerate(lengths[:,0],1):
                if speaker=='M003' and phrase==30:
                    continue  # Final cut runs to the end of the long recording.
                name = folder.relative_to(corpus)/f'{folder.name}_{speaker}_{phrase}.wav'
                samples = 3*int(duration)+1
                expected = ((samples+2)//3)//4000  # Polyphase conversion to 16 kHz, then 250 ms windows.
                # One author WAV is stereo. Its four-channel inference is absent in both installations.
                if str(name) not in indices[0]:
                    assert str(name) == 'RSL2019/100cm/RSL_100_210/RSL_100_210_F001_30.wav'
                    continue
                digest, decoded_frames = indices[0][str(name)]
                rows.append((str(name), script_hash, table_hash, samples, expected, decoded_frames, digest))
                raw = retained/name
                if raw.is_file():
                    assert sha(raw) == digest
                    rate, pcm = wavfile.read(raw, mmap=True)
                    assert rate == 48000 and pcm.shape[1] in (4,6)
                    raw_controls.append(dict(member=str(name), sha256=digest, rate=rate, channels=pcm.shape[1],
                                             observed_samples=len(pcm), recipe_samples=samples))
    expected_frames_match = sum(r[4]==r[5] for r in rows)
    assert rows and raw_controls
    identity = hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
    result = dict(pilot=pilot, scripts={str(p.relative_to(corpus)):sha(p) for p in scripts},
                  probe_rows=len(rows), predicted_250ms_frame_counts_matching_both_decodes=expected_frames_match,
                  rows_sha256=identity, mismatches=[r for r in rows if r[4]!=r[5]], raw_controls=raw_controls,
                  scope='The recording-author code cuts utterances using 16 kHz source lengths at 48 kHz and extracts raw channels 2–5. These cuts describe utterance extent. They do not define which 250 ms evaluation frames contain speech.')
    if not pilot:
        result.update(table_files=tables, tables_unavailable_for_this_check=missing,
                      length_vector_hashes={k:sorted(v) for k,v in sorted(value_hashes.items())},
                      metadata_scan_complete=not available)
    if snapshot:
        assert snapshot == json.loads(json.dumps(result))
    pending = target.with_suffix('.pending')
    pending.write_text(json.dumps(result, indent=2)+'\n')
    pending.replace(target)
    print(len(scripts), len(rows), expected_frames_match, len(raw_controls),
          sum(r['recipe_samples']==r['observed_samples'] for r in raw_controls))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--pilot', action='store_true')
    mode.add_argument('--available-tables', action='store_true', help='Freeze the available original local script/table pairs and compare their own recordings.')
    mode.add_argument('--compare-positions', action='store_true')
    options = parser.parse_args()
    if options.compare_positions:
        compare_positions()
    else:
        compare(options.pilot, options.available_tables)
