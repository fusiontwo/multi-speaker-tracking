"""Verify Table 3 for the released QA checkpoint and prepare its official AMI evaluation chunks."""
import ast
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from lhotse import CutSet
from lhotse.cut import MixedCut, PaddingCut
import yaml
from dixtral_asr_runs import native_batches, roster

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
repo = root/'src/dixtral'
data = root/'data/manifests'
sys.path[:0]=[str(repo/'src'),str(repo)]
from data.local_datasets import LhotseLongFormDataset


@lru_cache(maxsize=None)
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


source = read(base/'locks/sources.json')['dixtral']['commit']
pdf = root/'docs/dixtral.pdf'
assert sha(pdf) == next(f['sha256'] for f in read(base/'evidence/paper-files.json') if f['file']==pdf.name)
text = subprocess.check_output(['pdftotext', '-raw', str(pdf), '-'], text=True)
table = text.split('Table 3: Ablation study (cpWER %, oracle diarization).',1)[1]
target = [float(s) for s in re.search(r'^QA\+Summ ft ((?:[\d.]+ ){5}[\d.]+)$',table,re.M)[1].split()]
assert len(target)==6 and 'Small SDM 1 2 3 CH4' in table
cfg = {}
for name in ['decode/qa_ft.yaml','decode/w_lora.yaml','base.yaml']:
    path=repo/'configs'/name
    raw=subprocess.check_output(['git','-C',str(repo),'show',f'{source}:configs/{name}'])
    assert raw==path.read_bytes()
    cfg[name]=yaml.safe_load(raw)
qa, asr, common = cfg.values()
assert qa['defaults']==['/decode/w_lora'] and qa['model']['reinit_from']=='BUT-FIT/Dixtral_QA'
assert asr['training']['decode_only'] and asr['training']['generation_max_length']==4000
assert common['training']['eval_metrics_list']==['cp_wer']
lock=read(base/'locks/hub.json')['dixtral']
weights={f:r['sha256'] for f,r in lock['files'].items() if f.endswith('.safetensors')}
assert len(weights)==2
for f,h in weights.items():
    assert sha(root/'models/dixtral'/f)==h
libri=read(base/'evidence/inputs/librispeech-test-clean.json')['files']
nsf=read(root/'data/diarization-benchmarks/nsf/manifest.json')
ami=read(base/'evidence/inputs/ami-recordings.json')
expected_audio = {root/'data/libri-verified'/p:h for p,h in libri.items() if p.endswith('.flac')}
expected_audio.update({Path(r['file']):r['sha256'] for r in nsf})
for r in ami:
    if r['channel']=='sdm':
        expected_audio[root/'data/asr-ami'/r['session']/'audio'/Path(r['file']).name]=r['sha256']
cuts = [data/p.removeprefix('${oc.env:MANIFEST_DIR}/') for p in asr['data']['eval_cutsets']]
original = data/'ami/ami-sdm_cutset_test.jsonl.gz'
chunker = repo/'utils/chunk_longform_cutset.py'
assert chunker.read_bytes()==subprocess.check_output(['git','-C',str(repo),'show',f'{source}:utils/chunk_longform_cutset.py'])
if not cuts[1].is_file():
    subprocess.run([sys.executable,str(chunker),str(original),'--target-duration','300','--output-dir',str(original.parent)],check=True)
parent = {c.id:c for c in CutSet.from_file(original)}
ami_chunks=CutSet.from_file(cuts[1])
sessions={}
for c in ami_chunks:
    uid,idx=c.id.rsplit('-',1)
    assert uid in parent and c.recording.sources==parent[uid].recording.sources
    sessions.setdefault(uid,[]).append((int(idx),c))
assert sessions.keys()==parent.keys() and len(parent)==16
details={}
for uid, value in sessions.items():
    parts=[c for _,c in sorted(value)]
    assert parts[0].start==0 and all(abs(a.end-b.start)<=1/16000 for a,b in zip(parts,parts[1:]))
    assert abs(parts[-1].end-parent[uid].end)<=1/16000
    original_turns={s.id:s for s in parent[uid].supervisions}
    turns=[(s,c) for c in parts for s in c.supervisions]
    assert Counter(s.id for s,c in turns)==Counter(original_turns.keys())
    for s,c in turns:
        orig=original_turns[s.id]
        assert (s.text,s.speaker)==(orig.text,orig.speaker) and abs(s.start+c.start-orig.start)<=1/16000 and abs(s.end+c.start-orig.end)<=1/16000
    details[uid]=dict(chunks=len(parts),turns=len(turns),windows_seconds=[[c.start,c.end] for c in parts])

def evaluation_pairs(cuts):
    # Exercise the released speaker-index mapping without repeating raw audio inference.
    dataset=LhotseLongFormDataset(cutset=CutSet.from_cuts(cuts))
    dataset.cut_to_sample=lambda cut,speaker,index: (cut.id,speaker)
    items=[dataset[i] for i in range(len(dataset))]
    return [items[i:i+2] for i in range(0,len(items),2)]


labels=['NOTSOFAR-1 Small-SDM','AMI SDM','LibriSpeechMix 1 speaker','LibriSpeechMix 2 speakers','LibriSpeechMix 3 speakers','Mixer 6 CH4']
report={}
for i,(label,path,published) in enumerate(zip(labels,cuts,target,strict=True)):
    row=dict(cpWER_percent=published,manifest=str(path.relative_to(data)))
    if i!=5:
        cutset=CutSet.from_file(path)
        paths=set()
        for c in cutset:
            tracks=[t.cut for t in c.tracks if not isinstance(t.cut,PaddingCut)] if isinstance(c,MixedCut) else [c]
            for track in tracks:
                for a in track.recording.sources:
                    assert a.type=='file'
                    paths.add(Path(a.source))
        for audio in paths:
            assert sha(audio)==expected_audio[audio]
        batch_size=common['training']['per_device_eval_batch_size']
        assert batch_size==2
        stored=list(cutset)
        complete=evaluation_pairs(stored)
        batches=[]
        groups=native_batches(roster(path),32 if label.startswith('LibriSpeech') else 1)
        for start,end in groups:
            batches.extend(evaluation_pairs(stored[start:end]))
        assert batches==complete
        row.update(cuts=len(cutset),raw_files=len(paths),cutset_sha256=sha(path),
                   native_eval_batches=len(complete),groups=len(groups),target_speaker_inputs=sum(map(len,complete)),
                   native_eval_batch_order_sha256=hashlib.sha256(json.dumps(complete).encode()).hexdigest(),
                   audio_manifest_sha256=hashlib.sha256(json.dumps(sorted((str(p),sha(p)) for p in paths)).encode()).hexdigest())
    else:
        row['author_manifest_available']=path.is_file()
        row['licensed_source_verified']=False
    report[label]=row
mapping=next(node for node in ast.parse((root/'src/chime-utils/chime_utils/dgen/mixer6.py').read_bytes()).body
             if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='c8_mixer6_sess2split' for t in node.targets))
mixer=sorted(k for k,v in ast.literal_eval(mapping.value).items() if v=='eval')
result=dict(paper_pdf_sha256=sha(pdf),dixtral_commit=source,checkpoint_revision=lock['revision'],weights=weights,
            decode_configuration_sha256={f:sha(repo/'configs'/f) for f in cfg},
            table_3=report,ami_original_sha256=sha(original),ami_chunker_sha256=sha(chunker),ami_meetings=details,
            chime8_published_eval_sessions=mixer,mixer_access='https://catalog.ldc.upenn.edu/LDC2025S07')
out=base/'evidence/inputs/dixtral-asr-protocol.json'
out.write_text(json.dumps(result,indent=2)+'\n')
print([(k,v.get('cuts'),v.get('raw_files'),v['cpWER_percent']) for k,v in report.items()])
