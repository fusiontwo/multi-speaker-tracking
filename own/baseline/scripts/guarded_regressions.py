"""Record CPU and GPU-environment regression runs without replacing a successful receipt on failure."""
import json
import os
from pathlib import Path
import subprocess
import argparse
from evaluation.io import digest
from scripts.serial_experiments import save

LOG=Path('results/logs')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--receipt',default='regressions')
    name_arg=parser.parse_args().receipt
    if not name_arg.replace('_','').isalnum():raise ValueError('Invalid receipt name')
    evidence={}
    overlay="import sys;sys.path.append('.venv/lib/python3.11/site-packages');import pytest;sys.exit(pytest.main(['-q']))"
    for name,python,args in [('cpu','.venv/bin/python',['-m','pytest','-q']),('gpu','.venv-gpu/bin/python',['-c',overlay])]:
        dest=LOG/('original_asset_followup'+('_gpu' if name=='gpu' else '')+'_tests.log')
        temp=LOG/'serial_experiments'/(name_arg+'_'+name+'_pytest.log')
        env=dict(os.environ,PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        with temp.open('w') as f:
            subprocess.run([python,*args],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
        text=temp.read_text()
        if ' passed' not in text.splitlines()[-1]:
            raise ValueError('Unexpected test result')
        dest.write_text(text)
        evidence[name]=dict(result=text.splitlines()[-1],sha256=digest(dest))
    save(LOG/'serial_experiments'/(name_arg+'.json'),evidence)


if __name__=='__main__':
    main()
