"""Compare RSL's archived utterance cuts to original WAVs and both PhaseCoder frame rosters."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

from scipy.io import loadmat, wavfile

from verify_phase_rsl_test_conditions import base, read, root, sha


def compare(pilot):
    inputs = base/'evidence/inputs'
    corpus = root/'docs/rsl2019-archive-members'
    if pilot:
        scripts = [corpus/'RSL2019/100cm/RSL_100_135/utterance_generation.m']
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
            table_hash = sha(table)
            lengths = loadmat(table)['length0']
            assert lengths.shape == (30,1)
            for phrase, duration in enumerate(lengths[:,0],1):
                if speaker=='M003' and phrase==30:
                    continue  # Final cut runs to the end of the long recording.
                name = folder.relative_to(corpus)/f'{folder.name}_{speaker}_{phrase}.wav'
                samples = 3*int(duration)+1
                expected = ((samples+2)//3)//4000  # Polyphase conversion to 16 kHz, then 250 ms windows.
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
    target = inputs/('phase-rsl-utterance-generation'+('-pilot' if pilot else '')+'.json')
    pending = target.with_suffix('.pending')
    pending.write_text(json.dumps(result, indent=2)+'\n')
    pending.replace(target)
    print(len(scripts), len(rows), expected_frames_match, len(raw_controls),
          sum(r['recipe_samples']==r['observed_samples'] for r in raw_controls))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    compare(parser.parse_args().pilot)
