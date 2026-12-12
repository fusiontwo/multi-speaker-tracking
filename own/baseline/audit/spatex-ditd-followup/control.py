"""Same-waveform positive control on retained fixed-four estimates and their official evaluator CSV."""
import io
import json
import os
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score import ART, CKPT_SHA, FS, TREE, file_hash, get_subset_path, independently_score
from provenance import AUTHOR, RELEASE, author_blob
from summarize import indexed_csv, integer_bins


def check():
    import numpy as np
    import soundfile as sf
    import torch
    sys.path.insert(0,str(TREE))
    from src.training.network_TACDeFTAN2 import _spatial_metric_values, itd_gccphat
    assert torch.__version__ == '2.4.1+cpu' and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(1)
    root = ART/'outputs/spatex-recovered-seed'
    subset = '1_4ch_fixed'
    run = root/'table-cuda'/subset/'500'
    original = root/'data/seg_2s'/subset/'target'
    manifest = root/(subset+'-500-inputs.json')
    completed = json.loads((run/'completed.json').read_bytes())
    command = json.loads((run/'command.json').read_bytes())
    assert command['source_commit'] == RELEASE and command['checkpoint_sha256'] == CKPT_SHA
    assert command['input_hash_manifest'] == file_hash(manifest)
    assert completed['command_sha256'] == file_hash(run/'command.json')
    csv_path = run/completed['csv']
    assert completed['csv_sha256'] == file_hash(csv_path)
    inputs = json.loads(manifest.read_bytes())
    target_idx = inputs['file_order'].index('target')
    with csv_path.open() as stream:
        observed = indexed_csv(stream,subset)
    public = indexed_csv(io.StringIO(author_blob(AUTHOR).decode()),subset)
    pair = np.triu_indices(4,1)
    mask = torch.ones((1,4))
    independent, release, mismatches = [], [], []
    equal_pcm = 0
    max_target_lsb = 0
    target_lag_changes = 0
    swapped_target_scores = []
    for uid, value in sorted(observed.items()):
        wave = run/'waveforms'/(uid+'.npz')
        target = original/(uid+'.wav')
        assert file_hash(wave) == completed['waveforms'][uid]['file_sha256']
        assert file_hash(target) == inputs['sha256'][uid][target_idx]
        with np.load(wave,allow_pickle=False) as saved:
            output = saved['output']
        ref, sr = sf.read(str(target),dtype='float32',always_2d=True)
        public_ref, public_sr = sf.read(str(get_subset_path(subset)/'target'/target.name),dtype='float32',always_2d=True)
        assert sr == public_sr == FS and output.shape == (4,16000) and ref.shape == public_ref.shape == (16000,4)
        equal_pcm += int(np.array_equal(ref,public_ref))
        pred_lag = independently_score(output,pair)[0]
        ref_lag = independently_score(ref.T,pair)[0]
        public_lag = independently_score(public_ref.T,pair)[0]
        max_target_lsb = max(max_target_lsb, int(np.abs(ref-public_ref).max()*32768))
        target_lag_changes += int(np.count_nonzero(ref_lag != public_lag))
        swapped_target_scores.append(int(np.abs(pred_lag-public_lag).sum())*125/6)
        steps = int(np.abs(pred_lag-ref_lag).sum())
        native = _spatial_metric_values(itd_gccphat, torch.from_numpy(output)[None],
                                        torch.from_numpy(ref.T)[None],mask,FS)[0]
        if not steps == integer_bins(native,6) == integer_bins(value,6):
            mismatches.append(uid)
        independent.append(steps*125/6)
        release.append(native)
    result = dict(saved_run='artifact/outputs/spatex-recovered-seed/table-cuda/1_4ch_fixed/500',
                  provenance_sha256=file_hash(run/'completed.json'), target_manifest_sha256=file_hash(manifest),
                  saved_scene_csv_sha256=file_hash(csv_path), scenes=len(independent), pairs=len(independent)*6,
                  same_bins_all_three=len(independent)-len(mismatches), differing_ids=mismatches,
                  mean_independent_us=statistics.mean(independent), mean_release_cpu_us=statistics.mean(release),
                  mean_saved_local_export_us=statistics.mean(observed.values()),
                  archived_target_decoded_samples_equal_released_scenes=equal_pcm,
                  maximum_decoded_target_difference_pcm16_steps=max_target_lsb,
                  target_lag_changes_if_using_released_wavs=target_lag_changes,
                  score_changes_if_using_released_targets=sum(x!=y for x,y in zip(independent,swapped_target_scores)),
                  mean_us_if_using_released_targets=statistics.mean(swapped_target_scores),
                  public_author_mean_us=statistics.mean(public.values()),
                  saved_local_equal_public_author_scenes=sum(integer_bins(observed[k],6)==integer_bins(public[k],6) for k in public))
    (HERE/'control.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    check()
