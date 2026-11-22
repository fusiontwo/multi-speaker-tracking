"""Run each baseline's independent regression entry point and retain its own transcript."""
from pathlib import Path
import argparse
import os
import subprocess
import time
from evaluation.io import digest
from scripts.serial_experiments import save

OUT=Path('results/logs/baseline_entrypoints')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUT)
    output=parser.parse_args().output
    output.mkdir(exist_ok=True,parents=True)
    data={}
    for name in ('beyond_der','mca_dcf_ds','spatialnet','patse','phasecoder','arraydps','raise'):
        script=Path('baselines')/name/'test.sh'
        logfile=output/(name+'.log')
        begin=time.monotonic()
        with logfile.open('w') as sink:
            subprocess.run(['bash',str(script)],stdout=sink,stderr=subprocess.STDOUT,check=True,
                           env={**os.environ,'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
        last=logfile.read_text().strip().splitlines()[-1]
        if 'passed' not in last:raise ValueError('Unexpected test status for '+name)
        data[name]=dict(command=['bash',str(script)],entrypoint_sha256=digest(script),log_sha256=digest(logfile),
                        result=last,seconds=time.monotonic()-begin)
        print(name,last,flush=True)
    save(output/'completion.json',data)


if __name__=='__main__':main()
