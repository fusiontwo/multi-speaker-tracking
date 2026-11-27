"""Compare both released SPATEX entry points and change only directional evaluation autocast."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from spatex_figure2 import base, checkpoint, checkpoint_hash, read, root, sha, source, write


def prepare(subset, control):
    work = root / 'outputs/spatex-recovered-seed'
    figure = root / 'outputs' / f'spatex-recovered-doa-cuda-{subset}-pilot/offset-+0'
    table = work / 'table-cuda' / subset / '500'
    destination = root / 'outputs' / f'spatex-directional-autocast-{subset}'
    destination.mkdir(exist_ok=True)
    figure_command = read(figure/'command.json')
    table_command = read(table/'command.json')
    fig_identity = read(figure.parent/'command.json')
    batch = read(table/'batches/000000.json')
    first_pair = ['000000','000001']
    assert batch['ids'] == first_pair and batch['command_sha256'] == sha(table/'command.json')
    assert figure_command['source_commit'] == table_command['source_commit'] == fig_identity['source_commit']
    assert figure_command['input_manifest_sha256'] == sha(figure.parent/'command.json')
    assert table_command['checkpoint_sha256'] == fig_identity['checkpoint_sha256'] == checkpoint_hash == sha(checkpoint)
    inputs = work / (subset+'-500-inputs.json')
    assert sha(inputs) == table_command['input_hash_manifest']
    images = read(inputs)['sha256']
    for uid in first_pair:
        files = [f'meta/{uid}.json'] + [f'{name}/{uid}.wav' for name in ('target','enrollment','mixture')]
        assert images[uid] == [sha(work/'data/seg_2s'/subset/f) for f in files] == [fig_identity['files'][f] for f in files]
    command = figure_command['command'].copy()
    assert command[0] == table_command['python'] == fig_identity['python'] and '--use_amp' not in command
    assert all(command[command.index(flag)+1] == v for flag,v in
               (('--num_samples','2'),('--batch_size','2'),('--device','cuda:0'),('--offsets','0')))
    cmd_table = table_command['command']
    assert cmd_table[cmd_table.index('--eval_batch_size')+1] == '2' and '--no_amp' not in cmd_table
    args = read(figure/'spatex_variable'/subset/'manifest.json')
    assert args['use_amp'] is False and args['amp_dtype']=='float16'
    target = destination/'waveforms'
    if control:
        command[command.index('--output_root')+1] = str(destination)
        command.append('--use_amp')
        config = dict(command=command, source_commit=figure_command['source_commit'], input_receipt=sha(figure.parent/'command.json'),
                      checkpoint_sha256=checkpoint_hash, baseline_receipt=sha(figure/'completed.json'))
        record = destination/'command.json'
        if record.exists():
            assert read(record)==config
        else:
            write(record,config)
        if not (target/'recordings.json').exists():
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', SPATEX_WAVEFORMS=str(target))
            with (root/'large-gpu.lock').open('a') as lease, (destination/'execution.log').open('a') as log:
                fcntl.flock(lease, fcntl.LOCK_EX)
                subprocess.run([sys.executable,base/'recipes/scheduled_gpu.py',*command],cwd=source,env=env,
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        manifest = read(destination/'spatex_variable'/subset/'manifest.json')
        assert {k:v for k,v in args.items() if k!='use_amp'} == {k:v for k,v in manifest.items() if k!='use_amp'}
        assert manifest['use_amp'] is True
    table_receipt = read(table/'completed.json')
    normal_receipt = read(figure/'waveforms/recordings.json')
    assert normal_receipt['python']==fig_identity['python'] and normal_receipt['torch']==table_command['torch']
    rows=[]
    for uid in first_pair:
        path = table/'waveforms'/(uid+'.npz')
        assert sha(path) == batch['waveforms'][uid] == table_receipt['waveforms'][uid]['file_sha256']
        with np.load(path,allow_pickle=False) as archive:
            table_audio=archive['output']
        def measured(folder, receipt):
            file=folder/(uid+'.npz')
            assert sha(file)==receipt['outputs'][uid]['file_sha256']
            with np.load(file, allow_pickle=False) as data:
                wave=data['output']
                mask=data['mic_mask'].astype(bool)
            assert wave.shape[1]==table_audio.shape[1]==16000 and int(mask.sum())==len(table_audio)
            assert np.array_equal(np.flatnonzero(mask),np.arange(len(table_audio))) and not np.any(wave[~mask])
            diff=wave[mask].astype(np.float64)-table_audio
            return dict(file_sha256=sha(file), valid_channel_samples=diff.size, changed_samples=int(np.count_nonzero(diff)),
                        max_absolute_error=float(np.max(np.abs(diff))), rmse=float(np.sqrt(np.mean(diff**2))))
        row=dict(scene=uid,table_file_sha256=sha(path),directional_default=measured(figure/'waveforms',normal_receipt))
        if control:
            trial_receipt=read(target/'recordings.json')
            assert trial_receipt['python']==normal_receipt['python'] and trial_receipt['torch']==normal_receipt['torch']
            row['directional_autocast']=measured(target,trial_receipt)
        rows.append(row)
    report=dict(source_commit=figure_command['source_commit'],checkpoint_sha256=checkpoint_hash,
                table_command_sha256=sha(table/'command.json'),directional_command_sha256=sha(figure/'command.json'),
                subset=subset,batch=2,offset_deg=0,rows=rows)
    if control:
        report['autocast_command_sha256']=sha(destination/'command.json')
    write(base/'evidence/inputs'/('spatex-entry-precision-'+subset+('-controlled' if control else '')+'.json'),report)
    print(rows,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subset',choices=('3_var_match','1_4ch_fixed'))
    parser.add_argument('--control',action='store_true')
    args=parser.parse_args()
    prepare(args.subset,args.control)
