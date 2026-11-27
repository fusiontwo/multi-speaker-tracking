"""Compare the released ASR loader against AMI PCM and the full meeting's oracle speaker times."""
import argparse
from collections import Counter
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf
from lhotse import CutSet
from transformers import AutoProcessor

from dixtral_asr_runs import base, root, sha

repo = root/'src/dixtral'
sys.path.insert(0, str(repo/'src'))
from data.local_datasets import LhotseLongFormDataset


def read(path):
    return json.loads(path.read_bytes())


def array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def verify(pilot):
    protocol = read(base/'evidence/inputs/dixtral-asr-protocol.json')
    spec = protocol['table_3']['AMI SDM']
    full = root/'data/manifests/ami/ami-sdm_cutset_test.jsonl.gz'
    split = root/'data/manifests'/spec['manifest']
    assert sha(full)==protocol['ami_original_sha256'] and sha(split)==spec['cutset_sha256']
    dataset_file = repo/'src/data/local_datasets.py'
    assert dataset_file.read_bytes()==subprocess.check_output(
        ['git','-C',str(repo),'show',protocol['dixtral_commit']+':src/data/local_datasets.py'])
    with gzip.open(full,'rt') as stream:
        parents = {row['id']:row for row in (json.loads(line,parse_float=Decimal) for line in stream)}
    raw_origins = {r['session']:r for r in read(base/'evidence/inputs/ami-recordings.json') if r['channel']=='sdm'}
    cuts = CutSet.from_file(split).to_eager()
    extractor = AutoProcessor.from_pretrained(root/'models/dixtral',local_files_only=True).feature_extractor
    native = LhotseLongFormDataset(cutset=cuts,feature_extractor=extractor)
    step = native.model_features_subsample_factor*extractor.hop_length
    assert step==320 and extractor.n_samples==480000 and len(cuts)==110 and len(native)==423
    # First two consecutive chunks exercise both zero and nonzero offsets, independent of output scores.
    selected = list(cuts)[:2] if pilot else list(cuts)
    records, origins = [], {}
    for cut in selected:
        parent_id = cut.id.rsplit('-',1)[0]
        par = parents[parent_id]
        source, = par['recording']['sources']
        wav = Path(source['source'])
        origin = raw_origins[wav.parent.parent.name]
        if wav.name not in origins:
            origins[wav.name] = sha(wav)
            assert origins[wav.name]==origin['sha256']
        rate = cut.sampling_rate
        start = round(Decimal(str(cut.start))*rate)
        with sf.SoundFile(wav) as audio:
            assert audio.samplerate==rate==16000 and audio.channels==1 and len(audio)==origin['frames']
            audio.seek(start)
            original = audio.read(cut.num_samples,dtype='int16')
        raw = original.astype(np.float32)/32768
        speakers = sorted({s.speaker for s in cut.supervisions})
        first = native.cut_to_sample(cut,speakers[0])
        observed = first['input_features']
        assert first['idx']==cut.id+','+speakers[0] and first['attention_mask'] is None
        assert observed.shape==raw.shape and observed.dtype==raw.dtype
        sample_differences = int(np.count_nonzero(observed!=raw))
        assert sample_differences==0, (cut.id,start,sample_differences)
        frames = (cut.num_samples+(-cut.num_samples%extractor.n_samples))//step
        active = {speaker:np.zeros(frames,dtype=bool) for speaker in speakers}
        edges = np.zeros(frames,dtype=bool)
        differences_by_edge = Counter()
        edge_examples = []
        turn_ids = {s.id:s for s in cut.supervisions}
        seen = set()
        for turn in par['supervisions']:
            if turn['id'] not in turn_ids:
                continue
            sup = turn_ids[turn['id']]
            assert turn['speaker']==sup.speaker and turn['text']==sup.text
            begin = round(turn['start']*rate)-start
            end = round((turn['start']+turn['duration'])*rate)-start
            assert 0<=begin<=end<=len(raw)
            assert abs(sup.start*rate-begin)<0.51 and abs(sup.end*rate-end)<0.51
            left, right = begin//step, (end+step-1)//step
            old_edges = (int(sup.start*rate/step), min(int(np.ceil(sup.end*rate/step)),frames))
            if (left,right)!=old_edges:
                moved = (left!=old_edges[0], right!=old_edges[1])
                kind = {(True,True):'both',(True,False):'start',(False,True):'end'}[moved]
                differences_by_edge[kind]+=1
                if len(edge_examples)<4:
                    edge_examples.append(dict(id=sup.id,speaker=sup.speaker,parent_start_sample=begin+start,
                        parent_end_sample=end+start,native_frames=old_edges,integer_frames=[left,right]))
            active[sup.speaker][left:right] = True
            for edge in (left,right):
                edges[max(0,edge-1):edge+1] = True
            seen.add(sup.id)
        assert seen==set(turn_ids)
        number = np.sum(list(active.values()),axis=0)
        targets = []
        for speaker in speakers:
            mask = first['stno_mask'].numpy() if speaker==speakers[0] else native.get_stno_mask(cut,speaker)
            assert mask.shape==(frames,4) and np.all(mask.sum(axis=1)==1)
            actual = mask.argmax(axis=1).astype(np.uint8)
            reference = np.select([number==0,active[speaker]&(number==1),~active[speaker]], [0,1,2], default=3).astype(np.uint8)
            changed = actual!=reference
            assert not np.any(changed & ~edges)
            targets.append(dict(speaker=speaker,frames=frames,native_sha256=array_hash(actual),
                integer_sha256=array_hash(reference),boundary_differences=int(changed.sum())))
        records.append(dict(id=cut.id,wav=wav.name,start_sample=start,samples=len(raw),source_pcm_sha256=array_hash(original),
            native_float_sha256=array_hash(observed),different_waveform_samples=sample_differences,
            turns=len(turn_ids),turn_quantization_changes=dict(differences_by_edge),examples=edge_examples,targets=targets))
    if not pilot:
        assert len(origins)==16 and sum(len(r['targets']) for r in records)==423
        assert sum(r['turns'] for r in records)==sum(len(c['supervisions']) for c in parents.values())
        assert sum(r['samples'] for r in records)==sum(r['frames'] for r in raw_origins.values())
    result = dict(commit=protocol['dixtral_commit'],source_sha256=sha(dataset_file),cutset_sha256=sha(split),
        parent_sha256=sha(full),checkpoint_revision=protocol['checkpoint_revision'],audio_sha256=origins,
        chunks=len(records),samples=sum(r['samples'] for r in records),turns=sum(r['turns'] for r in records),
        target_inputs=sum(len(r['targets']) for r in records),target_frames=sum(t['frames'] for r in records for t in r['targets']),
        different_pcm_samples=sum(r['different_waveform_samples'] for r in records),
        turns_with_changed_edge=sum(sum(r['turn_quantization_changes'].values()) for r in records),
        different_mask_frames=sum(t['boundary_differences'] for r in records for t in r['targets']),
        rows=records,scope='Compares the native chunked input to original PCM and whole-meeting integer-time annotations. The official floating-point masks remain the inference inputs.')
    tag='pilot' if pilot else 'full'
    path=base/'evidence/inputs'/f'dixtral-ami-inputs-{tag}.json'
    if path.is_file():
        assert read(path)==json.loads(json.dumps(result))
    else:
        pending=path.with_suffix('.pending')
        pending.write_text(json.dumps(result,indent=2)+'\n')
        pending.replace(path)
    print({k:v for k,v in result.items() if isinstance(v,int)},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    verify(parser.parse_args().pilot)
