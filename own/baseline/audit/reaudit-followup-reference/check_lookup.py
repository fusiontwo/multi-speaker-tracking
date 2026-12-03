"""Read only the existing gate's registry loader and pure lookup/predicate definitions."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
GATE = BASE/'tools/acceptance_test.py'
ART = (BASE/'.artifacts').resolve()


def main():
    nodes=ast.parse(GATE.read_text()).body
    def assignment(n,name):
        return isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)
    start,=[i for i,n in enumerate(nodes) if assignment(n,'BLOBS')]
    end,=[i for i,n in enumerate(nodes) if isinstance(n,ast.FunctionDef) and n.name=='provenance']
    loader=nodes[start:end+1]
    # Fail closed if unrelated gate stages are inserted here.
    assert [type(n).__name__ for n in loader]==['Assign','For','Assign','Assign','For','FunctionDef']
    assert assignment(loader[2],'ADOPTED') and assignment(loader[3],'AUDITED_REFERENCES')
    predicate,=[n for n in nodes if isinstance(n,ast.FunctionDef) and n.name=='rule_reference']
    helpers=[n for n in nodes if assignment(n,'sha') or assignment(n,'blob')]
    assert len(helpers)==2
    ns=dict(base=BASE,r=ART,hashlib=hashlib,Path=Path,json=json,subprocess=subprocess)
    exec(compile(ast.Module(body=helpers+[predicate]+loader,type_ignores=[]),str(GATE),'exec'),ns)
    refs=json.loads((HERE/'reference_registry.json').read_bytes())['references']
    name=str((HERE/'reference_registry.json').relative_to(BASE))
    full=ns['AUDITED_REFERENCES']
    previous={k:v for k,v in full.items() if v['registry']!=name}
    assert full.keys()-previous.keys()==refs.keys()
    counts={}
    for tag,entries in [('without_new_registry',previous),('with_new_registry',full)]:
        ns['AUDITED_REFERENCES']=entries
        totals={}
        for mode,dataset in [('msdwild','MSDWild'),('ramc','RAMC')]:
            for side in ('','independent-'):
                folder=ART/'outputs'/('community-benchmark-'+side+mode)
                files=list((folder/'protocol/truth').glob('*.rttm'))
                yes=0
                for f in files:
                    record=ns['provenance'](f,dataset)
                    passed,_=ns['rule_reference'](record,f,'DER_percent','DER_percent')
                    if passed:
                        assert record['post_hoc'] is False and name in record['source']
                    yes+=passed
                assert len(files)==(490 if mode=='msdwild' else 43)
                assert yes==(490 if mode=='msdwild' and tag=='with_new_registry' else 0)
                totals[folder.name]=dict(paths=len(files),recognized=yes)
        alt=list((ART/'data/ramc-speaker-reference').glob('*.rttm'))
        assert len(alt)==43 and all(ns['provenance'](f,'RAMC') is None for f in alt)
        counts[tag]=dict(consumed=totals,unrecognized_two_participant_controls=len(alt))
    receipt=dict(gate_sha256=ns['sha'](GATE),registry_sha256=ns['sha'](HERE/'reference_registry.json'),
                 full_acceptance_executed=False,**counts)
    (HERE/'lookup.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    if not __debug__: raise RuntimeError('validation requires assertions')
    main()
