"""Run each registered scorer in its own existing environment on the identical held panel."""
import json
import math
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ART=HERE.parents[2]/'.artifacts'

def portable(value):
    if isinstance(value,dict):
        return {key:portable(item) for key,item in value.items()}
    if isinstance(value,list):
        return [portable(item) for item in value]
    if isinstance(value,float) and not math.isfinite(value):
        return None
    return value

def leaves(value,path=()):
    if isinstance(value,dict):
        for key,item in value.items():
            yield from leaves(item,(*path,key))
    else:
        yield path,value

def score_pair(rows,references):
    payload=json.dumps([rows,references]).encode()
    result={}
    for name,exe in [('primary',ART/'env/dixtral/bin/python'),('independent','/usr/bin/python3')]:
        output=subprocess.check_output([str(exe),'-IB',__file__,name],input=payload)
        result[name]=json.loads(output)
    a=dict(leaves(result['primary']))
    b=dict(leaves(result['independent']))
    assert set(b) <= set(a)
    for path,number in b.items():
        other=a[path]
        if number is None or other is None:
            assert number is other,path
        else:
            assert abs(other-number)<=1e-9,(path,other,number)
    result['verified_common_fields']=len(b)
    return result

if __name__=='__main__':
    sys.path.insert(0,str(ART/'outputs/phasecoder-llm-20261202/scripts'))
    if sys.argv[1]=='primary':
        from pllm_score import score
    elif sys.argv[1]=='independent':
        from pllm_score_independent import score
    else:
        raise ValueError(sys.argv[1])
    print(json.dumps(portable(score(*json.load(sys.stdin))),allow_nan=False))
