"""Cross-reference the RSL source recording design and the exceptional stereo archive member."""
from collections import Counter
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess

import numpy as np
from scipy.io import wavfile

from verify_phase_rsl_test_conditions import base, read, root, sha


def main():
    inputs=base/'evidence/inputs'
    source=read(inputs/'rsl-source-description.json')
    design=dict(speakers=6,phrases=30,angles=72,distances_cm=[100,150],expected_speech_utterances=25920)
    assert source['utterances']==design['speakers']*design['phrases'] and source['azimuth_step_degrees']==5
    paper=root/'docs/rsr2015-authors-larcher2014.pdf'
    text=subprocess.check_output(['pdftotext','-raw',paper,'-'],text=True)
    assert '30 pass-phrases extracted from the' in text and 'TIMIT database' in text
    roster=inputs/'rsl-dev-before-stereo.jsonl.gz'
    manifest=read(inputs/'rsl-dev-stereo-interruption.json')
    assert sha(roster)==manifest['manifest_sha256']
    folder=root/'outputs/phase-rsl-dev-fractional'
    db=sqlite3.connect('file:'+str(folder/'probabilities.sqlite3')+'?mode=ro',uri=True)
    with gzip.open(roster,'rt') as file:
        recordings={row['member']:row['audio_sha256'] for row in map(json.loads,file)}
    assert len(recordings)==manifest['complete_inputs']
    verified=dict(db.execute('SELECT member,raw_sha FROM recordings'))
    speakers=Counter()
    phrases=set()
    angles=set()
    distances=set()
    for name,digest in recordings.items():
        assert verified[name]==digest
        m=re.fullmatch(r'RSL2019/(100|150)cm/RSL_\1_(\d+)/RSL_\1_\2_([FM]00[123])_(\d+)\.wav',name)
        assert m and int(m[2]) in range(0,360,5) and int(m[4]) in range(1,31)
        distances.add(int(m[1]))
        angles.add(int(m[2]))
        speakers[m[3]]+=1
        phrases.add(int(m[4]))
    stereo=folder/'unavailable-2ch.wav'
    member=manifest['interrupted_member']
    wanted,rate,samples,ch=db.execute('SELECT raw_sha,rate,samples,channels FROM unavailable WHERE member=?',(member,)).fetchone()
    db.close()
    assert sha(stereo)==wanted
    sr,pcm=wavfile.read(stereo)
    assert (sr,len(pcm),pcm.shape[1])==(rate,samples,ch)==(44100,98247,2)
    wave=pcm.astype('float64')
    result=dict(rsl_paper='https://doi.org/10.1109/O-COCOSDA46868.2019.9060842',
                rsr_paper='https://www.isca-archive.org/interspeech_2014/larcher14_interspeech.pdf',
                rsr_pdf_sha256=sha(paper),rsl_dataset_source_receipt=sha(inputs/'rsl-source-description.json'),
                source_design=design,phasecoder_reported_training_recordings=26199,
                difference_in_published_counts=26199-design['expected_speech_utterances'],
                checked_prefix=dict(roster_sha256=sha(roster),recordings=len(recordings),speakers=dict(sorted(speakers.items())),
                                    distances_cm=sorted(distances),angles_deg=sorted(angles),phrase_ids=sorted(phrases)),
                stereo_member=dict(name=member,sha256=wanted,rate=rate,samples=samples,channels=ch,
                                   peak_pcm16=np.max(np.abs(wave),axis=0).tolist(),
                                   rms_pcm16=np.sqrt((wave**2).mean(axis=0)).tolist(),correlation=float(np.corrcoef(wave.T)[0,1])),
                scope='The authors of RSL identify RSR2015 Part I as the recordings. The 30 sentence texts in that corpus come from TIMIT. '
                      'The original design has 25,920 speech utterances and separate noise/TSP calibration recordings. '
                      'The PhaseCoder training count of 26,199 has no published member-level list. The stereo WAV lacks the four required raw microphone channels.')
    (inputs/'phase-rsl-utterance-inventory.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(len(recordings),len(phrases),speakers,result['stereo_member']['rms_pcm16'])


def full_inventory():
    inputs = base/'evidence/inputs'
    design = read(inputs/'phase-rsl-utterance-inventory.json')['source_design']
    pair = read(inputs/'phase-rsl-dev-independent.json')
    source = read(inputs/'rsl-source-description.json')
    recording_ids = set()
    for distance in design['distances_cm']:
        for angle in range(0, 360, source['azimuth_step_degrees']):
            prefix = f'RSL_{distance}_{angle}'
            for speaker in ('F001','F002','F003','M001','M002','M003'):
                for phrase in range(1, design['phrases']+1):
                    recording_ids.add(f'RSL2019/{distance}cm/{prefix}/{prefix}_{speaker}_{phrase}.wav')
    counts = []
    for role in ('', '-independent'):
        folder = root/'outputs'/('phase-rsl-dev-fractional'+role)
        coverage = read(folder/'recordings.json')
        assert coverage['archive_verified'] and not pair['pilot']
        with sqlite3.connect((folder/'probabilities.sqlite3').as_uri()+'?mode=ro', uri=True) as db:
            recorded = dict(db.execute('SELECT member,raw_sha FROM recordings'))
            unavailable = dict(db.execute('SELECT member,raw_sha FROM unavailable'))
        assert not recorded.keys() & unavailable.keys()
        assert recorded.keys() | unavailable.keys() == recording_ids
        assert unavailable == {r['member']:r['raw_sha256'] for r in pair['missing_four_channel_inputs']}
        assert len(recorded) == pair['inferred'] and len(recording_ids) == pair['members']
        sample = folder/'unavailable-2ch.wav'
        assert len(unavailable) == 1 and sha(sample) == next(iter(unavailable.values()))
        counts.append(coverage['other_members'])
        if not role:
            reference = {**recorded, **unavailable}
        else:
            assert {**recorded, **unavailable} == reference
    assert counts[0] == counts[1]
    paper = root/'docs/phase-author-assets/camera-ready.txt'
    assert 'The train and test sets contain 26,199 and 80 record-' in paper.read_text()
    archive = read(root/'data/rsl2019-origin/manifest.json')
    assert archive['archive_bytes'] == source['source_archive']['size']
    assert source['source_archive']['checksum'] == 'md5:'+archive['archive_md5']
    assert counts[0]['.wav:other'] == len(archive['files']) == 80
    non_speech_wavs = counts[0]['.wav:NOISE'] + counts[0]['.wav:TSP']
    result = dict(archive_url=archive['url'], archive_sha256=archive['archive_sha256'],
                  archive_md5=archive['archive_md5'], archive_bytes=archive['archive_bytes'],
                  paper_url='https://proceedings.mlr.press/v306/dementyev26a.html', paper_text_sha256=sha(paper),
                  source_description_sha256=sha(inputs/'rsl-source-description.json'),
                  development_design=design, expected_speech_members=len(recording_ids), matched_speech_members=len(reference),
                  ordered_raw_member_hashes_sha256=hashlib.sha256(
                      json.dumps(sorted(reference.items()),separators=(',',':')).encode()).hexdigest(),
                  input_unavailable=pair['missing_four_channel_inputs'], decoded_in_each_environment=pair['inferred'],
                  other_archive_members=counts[0], paper_train_recordings=26199,
                  speech_minus_paper_train=len(reference)-26199, speech_and_calibration_minus_paper_train=len(reference)+non_speech_wavs-26199,
                  pair_receipt_sha256=sha(inputs/'phase-rsl-dev-independent.json'),
                  scope='Every corpus-design speech ID and raw member hash matched in both complete archive reads. The training count in the PhaseCoder paper does not identify its Table 1 development roster or speech activity mask.')
    target = inputs/'phase-rsl-complete-corpus-inventory.json'
    pending = target.with_suffix('.pending')
    pending.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    pending.replace(target)
    print(result['matched_speech_members'], pair['inferred'], result['speech_minus_paper_train'], result['speech_and_calibration_minus_paper_train'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    if parser.parse_args().full:
        full_inventory()
    else:
        main()
