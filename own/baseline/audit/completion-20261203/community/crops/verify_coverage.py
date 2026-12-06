"""Check window duration, stride, coverage, and A/B file bindings without importing either reader."""
import ast
import hashlib
import json
from pathlib import Path
import pickletools
import wave
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
ART=(ROOT/'.artifacts').resolve()

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    result=read(HERE/'result.json')
    hub=read(ROOT/'locks/hub.json')['community']
    ckpt=ART/'models/community/segmentation/pytorch_model.bin'
    assert sha(ckpt)==hub['files']['segmentation/pytorch_model.bin']['sha256']
    with zipfile.ZipFile(ckpt) as z:
        pickle,=[v for v in z.namelist() if v.endswith('data.pkl')]
        ops=list(pickletools.genops(z.read(pickle)))
    numbers={}
    for key in ('duration','sample_rate'):
        i,=[i for i,(_,value,_) in enumerate(ops) if value==key]
        numbers[key]=ops[i+2][1]
    assert numbers=={'duration':10.,'sample_rate':16000}
    for tree in ('community-benchmark-20250814','community'):
        code=ART/'src'/tree/'src/pyannote/audio/pipelines/speaker_diarization.py'
        cls,=[n for n in ast.parse(code.read_bytes()).body if isinstance(n,ast.ClassDef) and n.name=='SpeakerDiarization']
        init,=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__']
        defaults=dict(zip((a.arg for a in init.args.args[-len(init.args.defaults):]),init.args.defaults,strict=True))
        assert ast.literal_eval(defaults['segmentation_step'])==0.1
        assert 'step=self.segmentation_step * segmentation_duration' in code.read_text()
    assert 'segmentation_step:' not in (ART/'models/community/config.yaml').read_text()
    collections=[]
    for folder in ('community-benchmark-msdwild','community-benchmark-independent-msdwild'):
        arr=read(ART/'outputs'/folder/'recordings.json')
        collections.append({v['uri']:v for v in arr})
        assert len(arr)==len(collections[-1])==490
    a,b=collections
    keys=set(a)
    assert keys==set(b)==set(result['records'])
    total=0
    for k in sorted(keys):
        p=HERE/'meetings'/(k+'.json')
        assert result['records'][k]==sha(p)
        row=read(p)
        assert row['source_sha256']==a[k]['input_sha256']==b[k]['input_sha256']
        with wave.open(a[k]['source']) as w:
            length=w.getnframes()
            rate=w.getframerate()
        assert rate==numbers['sample_rate']
        window=int(numbers['duration']*rate)
        starts=list(range(0,length-window+1,rate))
        if not starts or starts[-1]+window<length:
            starts.append(starts[-1]+rate if starts else 0)
        assert len(starts)==row['windows'] and starts[-1]+window>=length
        total+=len(starts)
    assert total==result['windows'] and len(keys)==result['meetings']
    out=dict(meetings=len(keys),windows=total,segmentation_step_seconds=1.,
             checkpoint_sha256=sha(ckpt),snapshot=hub['revision'],native_comparison_sha256=sha(HERE/'result.json'),**numbers)
    tmp=HERE/'coverage.pending'
    tmp.write_text(json.dumps(out,indent=1)+'\n')
    tmp.replace(HERE/'coverage.json')

if __name__=='__main__':
    main()
