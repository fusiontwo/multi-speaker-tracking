"""Determine where a forced one-centroid KMeans is incompatible with archived exclusive labels."""
import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ART=(HERE.parents[2]/'.artifacts').resolve()
TREE=ART/'src/community'
OLD=ART/'src/community-benchmark-20250814'
BASE=Path('src/pyannote/audio')


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def blob(tree,path):
    data=subprocess.check_output(['git','-C',str(tree),'show','HEAD:'+str(path)])
    assert data==(tree/path).read_bytes()
    return data


def guards():
    path=BASE/'pipelines/clustering.py'
    original=blob(OLD,path)
    current=blob(TREE,path)
    def vbx(raw):
        root=ast.parse(raw)
        cls,=[c for c in root.body if getattr(c,'name','')=='VBxClustering']
        return next(f for f in cls.body if getattr(f,'name','')=='__call__')
    old=vbx(original)
    assert not any(isinstance(n,ast.Name) and n.id=='KMeans' for n in ast.walk(old))
    f=vbx(current)
    branch,=[n for n in f.body if isinstance(n,ast.If) and 'auto_num_clusters < min_clusters' in ast.unparse(n.test)]
    decision,=[n for n in f.body if isinstance(n,ast.If) and 'num_clusters != auto_num_clusters' in ast.unparse(n.test)]
    assert 'constrained_assignment = False' in ast.unparse(decision)
    assert 'KMeans(n_clusters=num_clusters' in ast.unparse(decision)
    code=compile(ast.Module([branch],[]),str(path),'exec')
    test=compile(ast.Expression(decision.test),str(path),'eval')
    bounds_src=blob(TREE,BASE/'pipelines/utils/diarization.py')
    resolver,=[f for f in ast.parse(bounds_src).body if getattr(f,'name','')=='set_num_speakers']
    source=compile(ast.Module([resolver],[]),str(path),'exec')
    from typing import Optional
    scope={'np':SimpleNamespace(inf=math.inf),'Optional':Optional}
    exec(source,scope)
    def requested(auto,number=None,lo=None,hi=None):
        n,lo,hi=scope['set_num_speakers'](number,lo,hi)
        env=dict(auto_num_clusters=auto,num_clusters=n,min_clusters=lo,max_clusters=hi)
        exec(code,env)
        return env['num_clusters'] if eval(test,env) else None
    assert [requested(n) for n in (0,1,2,8)]==[1,None,None,None]
    assert (requested(3,number=4),requested(5,hi=3),requested(2,lo=3))==(4,3,3)
    release=blob(TREE,BASE/'pipelines/speaker_diarization.py').decode()
    assert 'count.data = np.minimum(count.data, 1)' in release
    assert release.index('count.data = np.minimum(count.data, 1)')<release.index('exclusive_discrete_diarization = self.reconstruct')
    assert 'exclusive_diarization = exclusive_diarization.rename_labels(mapping=mapping)' in release
    return {str(q):sha(q) for q in (OLD/path,TREE/path,TREE/BASE/'pipelines/utils/diarization.py',
                         TREE/BASE/'pipelines/speaker_diarization.py',TREE/BASE/'__main__.py')}


def main():
    bindings=guards()
    panel={}
    counts={}
    for side,folder in [('A','community-benchmark-msdwild'),('B','community-benchmark-independent-msdwild')]:
        root=ART/'outputs'/folder
        protocol=json.loads((root/'protocol.json').read_bytes())
        assert protocol['records']==490 and protocol['num_speakers']=='auto' and not protocol['optimize']
        assert protocol['benchmark_sha256']==sha(TREE/BASE/'__main__.py')
        name='Evalmsdwild.SpeakerDiarization.Benchmark.test'
        group=Counter()
        roster=json.loads((root/'recordings.json').read_bytes())
        assert len({r['uri'] for r in roster})==len(roster)==490
        for r in roster:
            uid=r['uri']
            source=root/name/'json'/(uid+'.json')
            assert sha(root/name/'rttm'/(uid+'.rttm'))==r['output_sha256']
            result=json.loads(source.read_bytes())
            exclusive=result['exclusive_diarization']
            raw_labels={x['speaker'] for x in exclusive}
            assert all(type(value) in (str,int) for value in raw_labels)
            labels=sorted(raw_labels,key=lambda value:(type(value).__name__,str(value)))
            group[len(labels)]+=1
            shared=panel.setdefault(uid,{})
            shared[side]=dict(labels=labels,serialized_json_sha256=sha(source),rttm_sha256=r['output_sha256'])
        counts[side]=group
        bindings[str(root/'protocol.json')]=sha(root/'protocol.json')
        bindings[str(root/'recordings.json')]=sha(root/'recordings.json')
    assert all(set(r)=={'A','B'} for r in panel.values())
    matched=sum(r['A']['serialized_json_sha256']==r['B']['serialized_json_sha256'] for r in panel.values())
    excluded=sum(all(len(v['labels'])>1 for v in r.values()) for r in panel.values())
    remaining=[k for k,r in panel.items() if any(len(v['labels'])<=1 for v in r.values())]
    out=dict(source_sha256=bindings,auto_count_guards=[None,1,'infinity'],guard_controls=7,
             exclusive_count_histogram=counts,identical_serialized_AB=matched,recordings=len(panel),
             count_fallback_excluded_on_both=excluded,not_decidable_from_labels=remaining,
             panel=panel,scope='Changed fallback in local automatic-count release path; other code and paper-time configuration unresolved.')
    p=HERE/'branch-scope.json'
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=1)+'\n')
    os.replace(tmp,p)
    print(dict(counts),matched,excluded,len(remaining))


if __name__=='__main__':
    main()
