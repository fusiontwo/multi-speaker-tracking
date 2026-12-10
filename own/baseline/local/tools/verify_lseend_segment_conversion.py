"""Run the cited EEND Kaldi annotation conversion on the AMI analysis inputs and compare labels."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from verify_lseend_sad_effect import base, labels, read, repo, root, sha, src
from datasets.feature import get_labeledSTFT
from datasets.kaldi_data import KaldiData

upstream = root / 'src/hitachi-eend-data-recipe'
recipe = 'egs/callhome/v1/run_prepare_shared_eda.sh'
inputs = base / 'evidence/inputs'


def digest(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def git(tree, *args):
    return subprocess.check_output(['git','-C',str(tree),*args])


def upstream_programs(revision):
    code = git(upstream,'show',f'{revision}:{recipe}').decode()
    assert code == (upstream/recipe).read_text()
    block = code.split('# Regenerate segments file from fullref.rttm',1)[1].split('# Generate rttm files for scoring',1)[0]
    programs = re.findall(r"awk '([^']+)'",block)
    assert len(programs)==2 and '%.2f %.2f' in programs[0] and 'split($1,A' in programs[1]
    return programs


def convert(programs, raw):
    env = dict(os.environ, LC_ALL='C')
    def call(args, data):
        return subprocess.check_output(args,input=data,env=env)
    segments = call(['sort'],call(['awk',programs[0]],raw))
    utts = call(['awk',programs[1]],segments)
    return segments, utts


def native_sample(uid, split, legacy, converted, start, end):
    tag = 'ls-ami-dev' if split=='dev' else 'ls-ami-main'
    packed=read(root/'staging/lseend-audio'/tag/(uid+'.wav.json'))
    audio=root/packed['flac']
    assert sha(audio)==packed['flac_sha256']
    native=[]
    with TemporaryDirectory() as temp:
        folder=Path(temp)
        (folder/'wav.scp').write_text(f'{uid} {audio}\n')
        for seg,utt in (legacy,converted):
            (folder/'segments').write_bytes(seg)
            (folder/'utt2spk').write_bytes(utt)
            y,t=get_labeledSTFT(KaldiData(str(folder)),uid,start,end,frame_size=200,frame_shift=80)
            native.append((y,t))
    assert np.array_equal(native[0][0],native[1][0])
    return dict(window_10ms=[start,end],lossless_8k_source_sha256=packed['flac_sha256'],
                wave_input_sha256=packed['wav_sha256'],stft_sha256=digest(native[0][0]),
                labels_sha256=[digest(t) for _,t in native],changed_frame_labels=int(np.count_nonzero(native[0][1]!=native[1][1])))


def check(pilot):
    prior=read(inputs/'lseend-oracle-effect.json')
    ann=read(inputs/'lseend-annotation-sets.json')
    revision=read(inputs/'lseend-ami-sox-upstream-pilot.json')['source_url'].split('/')[5]
    assert git(upstream,'rev-parse','HEAD').decode().strip()==revision and 'hitachi-speech/EEND' in (repo/'README.md').read_text()
    programs=upstream_programs(revision)
    rows={}
    examples={}
    totals=Counter()
    for split in ('dev',) if pilot else ('dev','test'):
        run=root/'outputs'/('lseend-native-'+split)
        linked=prior['splits'][split]
        assert all(sha(run/k)==v for k,v in linked['kaldi_sha256'].items())
        utt_map=dict(line.split() for line in (run/'utt2spk').read_text().splitlines())
        by_uid={}
        for line in (run/'segments').read_text().splitlines():
            utt,uid,start,end=line.split()
            by_uid.setdefault(uid,[]).append((utt,line,utt_map[utt],start,end))
        roster=sorted((root/'src/ami/lists'/(split+'.meetings.txt')).read_text().split())
        assert set(roster)==set(by_uid)
        for uid in (['IS1008c'] if pilot else roster):
            path=root/'src/ami/only_words/rttms'/split/(uid+'.rttm')
            assert sha(path)==ann['splits'][split]['variants']['only_words']['rttm_sha256'][uid]
            cseg,cutt=convert(programs,path.read_bytes())
            lines=cseg.decode().splitlines()
            renamed=dict(line.split() for line in cutt.decode().splitlines())
            assert len(lines)==len(renamed)==len(by_uid[uid])
            alt=[]
            for line in lines:
                utt,rec,start,end=line.split()
                assert rec==uid and renamed[utt].startswith(uid+'_')
                alt.append((renamed[utt][len(uid)+1:],Decimal(start),Decimal(end)))
            old=sorted((speaker,Decimal(a),Decimal(b)) for _,_,speaker,a,b in by_uid[uid])
            alt=sorted(alt)
            assert [v[0] for v in old]==[v[0] for v in alt]
            count=sum(x!=y for x,y in zip(old,alt))
            frames=10*linked['recordings'][uid]['samples_100ms']
            masks=[labels([(s,float(a),float(b)) for s,a,b in vals], frames) for vals in (old,alt)]
            assert digest(masks[0])==linked['recordings'][uid]['fine_label_sha256']
            changed=int(np.count_nonzero(masks[0]!=masks[1]))
            rows[uid]=dict(split=split,source_rttm_sha256=sha(path),converted_segments_sha256=hashlib.sha256(cseg).hexdigest(),
                           converted_utt2spk_sha256=hashlib.sha256(cutt).hexdigest(),utterances=len(lines),
                           changed_intervals=count,label_elements=masks[0].size,changed_labels=changed,
                           label_sha256=[digest(m) for m in masks])
            totals.update(recordings=1,utterances=len(lines),changed_intervals=count,label_elements=masks[0].size,changed_labels=changed)
            if count:
                first=next(x for x,y in zip(old,alt) if x!=y)
                lo=int(first[1]*100)-25
                hi=int(first[2]*100)+25
                origseg=''.join(line+'\n' for _,line,_,_,_ in by_uid[uid]).encode()
                origutt=''.join(utt+' '+speaker+'\n' for utt,_,speaker,_,_ in by_uid[uid]).encode()
                examples[uid]=native_sample(uid,split,(origseg,origutt),(cseg,cutt),lo,hi)
    result=dict(source_revision=revision,source_url=f'https://github.com/hitachi-speech/EEND/blob/{revision}/{recipe}',
                source_file_sha256=sha(upstream/recipe),annotation_commit=ann['source_commit'],
                ls_eend_commit=prior['source_commit'],programs=programs,rows=rows,native_examples=examples,totals=dict(totals),
                scope='This upstream recipe prepares CALLHOME. This is a controlled test of RTTM-to-Kaldi timing and speaker coding on frozen AMI files. The authors did not identify their AMI conversion.')
    target=inputs/('lseend-ami-segment-conversion-'+('pilot' if pilot else 'full')+'.json')
    if target.is_file():
        assert read(target)==result
    else:
        pending=target.with_suffix('.pending')
        pending.write_text(json.dumps(result,indent=2)+'\n')
        pending.replace(target)
    print(dict(totals),examples,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    check(parser.parse_args().pilot)
