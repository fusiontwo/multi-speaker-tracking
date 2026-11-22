"""Compare recorded scientific state on the common steps before and after the kernel panic."""
import json
from pathlib import Path
from evaluation.io import read_jsonl,digest
from scripts.serial_experiments import save

M=Path('results/metrics')
LOG=Path('results/logs/host_incident_20261122')
FIELDS=['update','epoch','batch','mean_epoch_loss','last_batch','mixtures']


def main():
    before=M/'spatialnet_full_source_local/progress.jsonl'
    after=M/'spatialnet_full_source_recovery/progress.jsonl'
    lookup={r['update']:r for r in read_jsonl(before)}
    snapshots=[]
    for r in read_jsonl(after):
        if r['update'] not in (2020,2040):continue
        expected={k:lookup[r['update']][k] for k in FIELDS}
        if expected!={k:r[k] for k in FIELDS}:raise ValueError('Replay diverged at '+str(r['update']))
        snapshots.append(expected)
    if {r['update'] for r in snapshots}!={2020,2040}:raise ValueError('Missing common recorded steps')
    save(LOG/'spatialnet_replayed_updates.json',dict(parent_log_sha256=digest(before),fields=FIELDS,
        steps=snapshots,source_integrity=digest('results/logs/spatialnet_recovered_mixer_parity.json'),
        scope='Identical original logged values on the common observations after the durable update-2000 checkpoint. No full-parameter snapshot exists at 2020 or 2040. Time and device performance are separate.'))
    parent=M/'patse_full_dialogue_pass/state.json'
    child=M/'patse_full_dialogue_recovery/milestone_71.json'
    if child.is_file():
        prior=json.loads(parent.read_text())
        replay=json.loads(child.read_text())
        keys=('epoch','session','split','windows','noise_sha256','rir_sha256','achieved_noise_SNR_dB','common_gain')
        a=prior['latest'];b=replay['last']
        if prior['completed_rooms']!=replay['rooms'] or any(a[k]!=b[k] for k in keys):
            raise ValueError('Different PATSE scene or supervision')
        if digest(child.with_suffix('.pt'))!=replay['checkpoint_sha256']:
            raise ValueError('Damaged replayed PATSE checkpoint')
        save(LOG/'patse_replayed_room.json',dict(original_state_sha256=digest(parent),replay_receipt_sha256=digest(child),
            scope='Post-restart room 71 after restoring the original 70-room model, optimizer and RNG state. The original unsaved room 71 has a loss trace only. Native TIGER uses CUDA atomic gradient accumulation with warn_only deterministic mode. This run cannot isolate the cause of the loss difference.',
            identical_scene_fields={k:b[k] for k in keys},original_summed_loss=a['sum_loss'],replayed_summed_loss=b['sum_loss'],
            mean_window_loss_delta=(b['sum_loss']-a['sum_loss'])/a['windows'],waveform_comparison_sha256=replay['parity'],
            recovered_checkpoint_sha256=replay['checkpoint_sha256'],bitwise_loss_match=a['sum_loss']==b['sum_loss']))


if __name__=='__main__':main()
