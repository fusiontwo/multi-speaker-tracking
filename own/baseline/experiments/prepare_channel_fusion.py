"""Actual7ch native frontends, followed separately by qualified NSD inference."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from evaluation.io import digest

ROOT=Path('results/metrics/nsd_channel_fusion_diagnostic')


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','infer']);a=p.parse_args()
    source=Path('results/metrics/nsd_full_cohort/dev/000')
    meta=json.loads((source/'frontend/metadata.json').read_text())
    prior=Path('results/metrics/espnet_libricss_sc_dev/000/prior.json')
    if a.mode=='prepare':
        ROOT.mkdir(parents=True,exist_ok=False)
        channels=[dict(channel=0,frontend=str(source/'frontend'),nsd=str(source/'nsd'))]
        for c in range(1,7):
            out=ROOT/f'channel{c}';out.mkdir()
            command=['.venv/bin/python','-m','baselines.mca_dcf_ds.kaldi_features','--dataset','libricss',
                '--session',meta['session'],'--recording','array','--prior',str(prior),'--channel',str(c),
                '--fbank-frame-shift-ms','10','--output',str(out/'frontend'),'--seed','2026']
            (out/'frontend_command.json').write_text(json.dumps(command,indent=2)+'\n')
            with (out/'frontend.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
            channels.append(dict(channel=c,frontend=str(out/'frontend'),nsd=str(out/'nsd')))
            print(json.dumps(dict(prepared_channel=c)),flush=True)
        (ROOT/'plan.json').write_text(json.dumps(dict(channels=channels,
            input_waveform_profile='Raw original seven-channel recording; isolated channel-fusion diagnostic, without paper WPE or adapted RTM',
            prior_sha256=digest(prior),source_sha256=digest(__file__)),indent=2)+'\n')
    else:
        plan=json.loads((ROOT/'plan.json').read_text())
        if plan['source_sha256']!=digest(__file__):raise ValueError('Prepared driver changed')
        for row in plan['channels'][1:]:
            path=Path(row['nsd'])
            if path.exists():raise FileExistsError('No unverified resume/overwrite: '+str(path))
            command=['.venv/bin/python','-m','baselines.mca_dcf_ds.session_nsd','--frontend',row['frontend'],'--output',row['nsd'],'--seed','2026']
            with path.with_suffix('.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
            print(json.dumps(dict(inferred_channel=row['channel'])),flush=True)
        subprocess.run(['.venv/bin/python','-m','baselines.mca_dcf_ds.channel_fusion','--inputs',str(ROOT/'plan.json'),'--output',str(ROOT/'fusion')],check=True)
        subprocess.run(['.venv/bin/python','-m','evaluation.run','--predictions',str(ROOT/'fusion/predictions.jsonl'),'--output',str(ROOT/'evaluation')],check=True)
        (ROOT/'completion.json').write_text(json.dumps(dict(channels=7,recordings=1,split='dev',
            profile='raw_input_qualified_channel_fusion_diagnostic',full_MCA_reproduction=False),indent=2)+'\n')


if __name__=='__main__':main()
