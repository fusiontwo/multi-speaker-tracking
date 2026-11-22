"""Finish one local TA loss condition, preserving the frozen comparison settings."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from evaluation.io import digest
from scripts.serial_experiments import save


BASE = Path('baselines/beyond_der')
CONTROL = Path('checkpoints/beyond_der_local_baseline')
PLAN = Path('configs/beyond_der_local_loss_comparison.json')
OUT = Path('results/metrics/beyond_der_local_loss_comparison')


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('profile', choices=['gated_duration','hybrid_duration'])
    profile = parser.parse_args().profile
    folder = Path('checkpoints') / ('beyond_der_local_' + profile)
    evidence = OUT/profile
    evidence.mkdir(parents=True, exist_ok=True)
    guard = (evidence/'lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = BASE/f'train_{profile}_config.json'
    compare = read(BASE/'train_baseline_config.json')
    compare['training']['objective'] = profile.split('_')[0]
    original_plan = Path('configs/beyond_der_local_evaluation.json')
    plan = read(PLAN)
    if read(config)!=compare or digest(original_plan)!=plan['parent_evaluation_sha256']:
        raise ValueError('Unintended change from the local TA control')
    for key,value in read(original_plan).items():
        if key not in ('profiles','comparison') and value!=plan[key]:
            raise ValueError('Different original evaluation setting: '+key)
    registered = dict(config=digest(config), plan=digest(PLAN), control=digest(CONTROL/'completion.json'),
                      source={p:digest(p) for p in [__file__,'experiments/beyond_der_local.py',
                          'baselines/beyond_der/train_cached.py','baselines/beyond_der/run.py']})
    registration = evidence/'protocol.json'
    if registration.is_file():
        if read(registration)!=registered:
            raise ValueError('Changed training or inference worker')
    else:
        save(registration,registered)
    def run(module,*args):
        command=[sys.executable,'-u','-m',module,*map(str,args)]
        with (evidence/'commands.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(started=time.time(),argv=command))+'\n')
        subprocess.run(command,check=True)
    if not (folder/'completion.json').is_file():
        resume = (folder/'latest.pt').is_file()
        if folder.exists() and not resume:
            # Preserve an interruption during first-epoch feature extraction.
            folder.rename(folder.with_name(folder.name+f'.interrupted_{time.time_ns()}'))
        run('baselines.beyond_der.train_cached','--datasets','mcorec','notsofar','--config',config,
            '--output',folder,'--device','cuda',*(['--resume'] if resume else []))
    completion=read(folder/'completion.json')
    if (completion['epochs'],completion['training_steps'],completion['retained_checkpoints'])!=(150,2400,10):
        raise ValueError('Incomplete local training')
    prior=read(CONTROL/'provenance.json')
    provenance=read(folder/'provenance.json')
    for key in ('seed','manifest_sha256','initialization_sha256','source_sha256','train_groups','dev_groups','batch_convention'):
        if prior[key]!=provenance[key]:
            raise ValueError('Training differs from the scored local TA control: '+key)
    def features(path):
        return [{k:v for k,v in r.items() if k!='feature_seconds'} for r in read(path)]
    if features(CONTROL/'feature_evidence.json')!=features(folder/'feature_evidence.json'):
        raise ValueError('Different reference labels, recording or feature samples')
    weights = folder/'averaged.pt'
    if not weights.is_file():
        tmp=weights.with_suffix('.tmp')
        run('baselines.beyond_der.run','average','--index',folder/'validation_index.json','--output',tmp)
        tmp.replace(weights)
    run('experiments.beyond_der_local','evaluate','--plan',PLAN,'--profile',profile,'--checkpoint',weights,
        '--training',folder,'--device','cuda')
    evaluations={}
    for cohort in plan['cohorts']:
        path=Path('results/metrics/beyond_der_local')/profile/cohort['dataset']/'completion.json'
        if read(path)['sessions']!=cohort['sessions']:
            raise ValueError('Incomplete local test split')
        evaluations[str(path)]=digest(path)
    save(evidence/'complete.json',dict(profile=profile,weights_sha256=digest(weights),model_epochs=150,
        optimizer_steps=2400,training_config_sha256=digest(config),protocol_sha256=digest(registration),
        training_receipt_sha256=digest(folder/'completion.json'),evaluations=evaluations,
        scope='Local TA from the control initialization seed; ten lowest development DER checkpoints. '
              'The gated-only condition explicitly uses duration reduction. The original 80 kh pretrained prior is unavailable.'))


if __name__ == '__main__':
    main()
