"""Compare the released RSL cutting tables and filename orders without changing any benchmark input."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

from scipy.io import loadmat, wavfile

from verify_phase_rsl_test_conditions import base, read, root, sha

proofs=base/'evidence/inputs'
speakers=('F001','F002','F003','M001','M002','M003')


def inspect(pilot):
    source=proofs/'phase-rsl-utterance-generation.json'
    release=read(source)
    inventory=read(proofs/'phase-rsl-complete-corpus-inventory.json')
    assert release['metadata_scan_complete'] and inventory['matched_speech_members']==25920
    metadata=read(proofs/'phase-rsl-archive-metadata.json')
    docs=Path(metadata['checked_member_directory'])
    assert metadata['complete_archive_checked'] and metadata['compressed_prefix_or_archive_sha256']==inventory['archive_sha256']
    indices=[]
    for role in ('','-independent'):
        path=root/'outputs'/('phase-rsl-dev-fractional'+role)/'probabilities.sqlite3'
        with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as db:
            indices.append({k:(h,n) for k,h,n in db.execute('SELECT member,raw_sha,frames FROM recordings')})
    assert indices[0]==indices[1] and len(indices[0])==25919
    retained=Path(read(proofs/'phase-rsl-dev-local-independent.json')['member_source']).parent
    published={}
    position_rows={}
    controls=[]
    for fn,expected_hash in sorted(release['scripts'].items()):
        script=docs/fn
        folder=script.parent
        name=folder.name
        if pilot and name not in ('RSL_100_35','RSL_100_135'):
            continue
        assert sha(script)==expected_hash
        code=script.read_text()
        prefix='speaker_'+name.split('_',1)[1]+'_'
        assert code.count("sprintf('"+prefix+"%d.wav', count)")==7
        counts=Counter()
        by_speaker={}
        for group,speaker in enumerate(speakers):
            if pilot and speaker!='F001':
                continue
            stem=speaker[0].lower()+speaker[2:]
            table=folder/(stem+'.mat')
            assert sha(table)==release['table_files'][str(table.relative_to(docs))]
            lengths=loadmat(table,mat_dtype=True)['length0'][:,0]
            assert lengths.shape==(30,) and all(float(n)==int(n)>0 for n in lengths)
            start=group*30+1
            stop=start+29
            assert f'for count={start}:1:{min(stop,179)}' in code
            filenames=[f'{prefix}{n}.wav' for n in range(start,stop+1)]
            lexical=sorted(range(30),key=filenames.__getitem__)
            speaker_counts=Counter()
            for phrase in range(1,31):
                if speaker=='M003' and phrase==30:
                    continue   # The last utterance extends to the end of the original session.
                member=str(folder.relative_to(docs)/f'{name}_{speaker}_{phrase}.wav')
                raw_sha,frames=indices[0][member]
                numeric_index=phrase-1
                lexical_index=lexical[numeric_index]
                samples=[3*int(lengths[i])+1 for i in (numeric_index,lexical_index)]
                frames_predicted=[((n+2)//3)//4000 for n in samples]
                # Hypothesis fixed from the release writer's unpadded %d at 35 degrees.
                expected_index=1 if name=='RSL_100_35' else 0
                speaker_counts.update(recordings=1,numeric_matches=int(frames_predicted[0]==frames),
                                      lexical_matches=int(frames_predicted[1]==frames),
                                      position_rule_matches=int(frames_predicted[expected_index]==frames))
                published[member]=dict(sha256=raw_sha,decoded_frames=frames,numeric_frames=frames_predicted[0],
                                       lexical_frames=frames_predicted[1],numeric_samples=samples[0],lexical_samples=samples[1],
                                       lexical_source_phrase=lexical_index+1)
                if (retained/member).is_file():
                    path=retained/member
                    assert sha(path)==raw_sha
                    rate,audio=wavfile.read(path,mmap=True)
                    controls.append(dict(member=member,raw_sha256=raw_sha,rate=rate,channels=audio.shape[1],
                                         wave_samples=len(audio),numeric_samples=samples[0],lexical_samples=samples[1]))
            counts.update(speaker_counts)
            by_speaker[speaker]=dict(speaker_counts)
        position_rows[name]=dict(total=dict(counts),speaker=by_speaker)
    total=Counter()
    for detail in position_rows.values():
        total.update(detail['total'])
    if not pilot:
        initial=read(proofs/'phase-rsl-utterance-order-pilot.json')
        for name,group in initial['positions'].items():
            assert group['speaker']['F001']==position_rows[name]['speaker']['F001']
        assert total['recordings']==release['probe_rows'] and total['numeric_matches']==release['predicted_250ms_frame_counts_matching_both_decodes']
    scope=('Diagnostic of the mapping from duration-table columns to released names. Compare numeric order against lexicographic sort '
           'inside each original 30-file speaker group. The position rule uses lexicographic order only at 100 cm/35 degrees and '
           'numeric order at the other script locations. No relabeling, VAD choice, frame selection or inference changes. '
           'Agreement of frame counts does not prove phrase content, a historical rename utility or the paper roster.')
    result=dict(cutting_receipt_sha256=sha(source),pilot=pilot,positions=position_rows,totals=dict(total),
                predicted_extents_sha256=hashlib.sha256(json.dumps(published,sort_keys=True).encode()).hexdigest(),
                raw_waveforms=controls,scope=scope)
    out=proofs/('phase-rsl-utterance-order-'+('pilot' if pilot else 'full')+'.json')
    if out.exists():
        assert read(out)==result
    else:
        tmp=out.with_suffix('.pending');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(out)
    print(dict(total))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true')
    inspect(p.parse_args().pilot)
