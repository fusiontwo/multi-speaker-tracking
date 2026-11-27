"""Audit the released stopping rule and compare independently generated SMS-WSJ draws."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import wave

import numpy as np

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
evidence = base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def audit_room(room, independent):
    suffix='-independent' if independent else ''
    env='arraydps-independent' if independent else 'arraydps-gpu'
    scores=evidence/f'arraydps-sms-native-scores-{room}{suffix}.json'
    scored=read(scores)
    folder=root/'outputs'/f'arraydps-sms-native-release-room{room}{suffix}'
    completed,=folder.glob('attempt-*/completed.json')
    run=read(completed)
    command=read(completed.parent/'command.json')
    assert run['command_sha256']==sha(completed.parent/'command.json') and scored['native_run']==sha(completed)
    assert scored['observer']==env and command['python']==str(root/'env'/env/'bin/python')
    source=root/'src/arraydps-paper'
    assert subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()==scored['source_commit']
    assert sha(source/'separate.py')==command['entry_sha256']
    script=(source/'separate.py').read_text()
    assert 'max_snr = sdr.item() if sdr.item() > max_snr else max_snr' in script
    assert 'max_snr >= args_configurable.snr_stop' in script
    flags=dict(zip(command['arguments'][1::2],command['arguments'][2::2],strict=True))
    trials=run['trials']
    caps=[int(flags[f'--max_trials{s}']) for s in ('','2','3')]
    thresholds=[float(flags[f'--snr_stop{s}']) for s in ('','2','3')]
    assert int(flags['--num_steps'])==400 and caps==[5,5,5] and thresholds==[35,14,10]
    sdr, likelihood = [], []
    for trial in range(trials):
        val=float(run['recorded'][f'SDR{trial}'])
        snr=float(run['recorded'][f'Mix SNR {trial}'])
        assert math.isfinite(val) and math.isfinite(snr)
        sdr.append(val)
        likelihood.append(snr)
        best=max(sdr)
        count=trial+1
        stopped=(best>=thresholds[0] or (best>=thresholds[1] and count>=caps[0])
                 or (best>=thresholds[2] and count>=caps[1]) or count>=caps[2])
        assert stopped==(count==trials)
    selected=int(np.argmax(likelihood))
    assert scored['local_summary']['maximum_likelihood_trial']==selected
    tracks={}
    for name,digest in run['outputs'].items():
        path=completed.parent/name
        assert sha(path)==digest
        key=tuple(Path(name).parts[-2:])
        assert key not in tracks
        tracks[key]=path
    assert len(tracks)==2*trials
    info=dict(python=command['python'],command_sha256=run['command_sha256'],scores_sha256=sha(scores),
              checkpoint_sha256=scored['checkpoint_sha256'],source_commit=scored['source_commit'],
              source_entry_sha256=command['entry_sha256'],seed=command['seed'],trials=trials,
              running_best_stop_statistic='Reference-dependent native SDR',
              stop_thresholds=thresholds,trial_limits=caps,native_sdr=sdr,native_mixture_snr=likelihood,
              maximum_native_sdr_trial=int(np.argmax(sdr)),maximum_likelihood_trial=selected,
              published_demo_selection=scored['author_summary']['maximum_likelihood_trial'],
              projected_source=scored['local'][0]['source'],selected_scores=scored['local_summary']['maximum_likelihood'])
    return info,tracks


def pcm(path):
    with wave.open(str(path),'rb') as stream:
        assert stream.getsampwidth()==2 and stream.getnchannels()==1 and stream.getframerate()==8000
        return np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2').astype(np.int32)


def main(room, paired):
    primary,tracks=audit_room(room,False)
    report=dict(room=room,scope='One reconstructed public listening example. The seed in these runs is local.',
                primary=primary)
    if paired:
        repeat,other=audit_room(room,True)
        assert primary['python']!=repeat['python']
        assert all(primary[k]==repeat[k] for k in ('checkpoint_sha256','source_commit','source_entry_sha256','seed'))
        report['independent']=repeat
        shared=sorted(tracks.keys() & other.keys())
        compared=[]
        for key in shared:
            a,b=tracks[key],other[key]
            assert not a.samefile(b)
            left,right=pcm(a),pcm(b)
            assert left.shape==right.shape and left.size>0
            diff=left-right
            compared.append(dict(track='/'.join(key),primary_sha256=sha(a),independent_sha256=sha(b),
                                 samples=diff.size,changed_samples=int(np.count_nonzero(diff)),
                                 max_absolute_pcm16_difference=int(np.abs(diff).max())))
        report.update(compared_virtual_tracks=compared,primary_only=len(tracks)-len(shared),independent_only=len(other)-len(shared),
                      independent_minus_primary_selected={k:repeat['selected_scores'][k]-v for k,v in primary['selected_scores'].items()})
    path=evidence/f"arraydps-sms-native-draws-{room}{'-paired' if paired else ''}.json"
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(path.name,primary['trials'],primary['maximum_native_sdr_trial'],primary['maximum_likelihood_trial'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=int,choices=(0,15,999,1015,1120))
    parser.add_argument('--paired',action='store_true')
    args=parser.parse_args()
    main(args.room,args.paired)
