"""Apply the author's zero-offset spatial scorer to raw Table 1 outputs from the same environment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
source = root/'src/spatex'
sys.path.insert(0, str(source))
from src.training import eval_doa_preservation as upstream


def sha(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def run(subset, count, device):
    work = root/'outputs/spatex-recovered-seed'
    table = work/('table-'+device)/subset/'500'
    scenes = work/'data/seg_2s'/subset
    inputs = work/(subset+'-500-inputs.json')
    raw_config = read(table/'command.json')
    assert raw_config['python'] == sys.executable and raw_config['device'] == device
    assert raw_config['input_hash_manifest'] == sha(inputs)
    checkpoint = source/'checkpoints/spatex_variable.pt'
    assert raw_config['checkpoint_sha256'] == sha(checkpoint)
    pilot = root/'outputs'/f'spatex-recovered-doa-{device}-{subset}-pilot/offset-+0'
    pilot_receipt = read(pilot/'completed.json')
    destination = work/('spatial-'+device)/subset/str(count)
    destination.mkdir(parents=True, exist_ok=True)
    metadata = read(inputs)['sha256']
    raw_receipt = None
    if count == 500:
        pilot_check = read(destination.parent/'2/comparison.json')
        assert pilot_check['identical_to_native_pilot_rows'] == 2
        raw_receipt = read(table/'completed.json')
        assert raw_receipt['command_sha256'] == sha(table/'command.json')
        assert len(raw_receipt['waveforms']) == len(metadata) == 500
    scored = destination/'spatex_variable'/subset
    completed = destination/'comparison.json'
    if completed.is_file():
        saved = read(completed)
        assert saved['raw_command_sha256'] == sha(table/'command.json') and saved['input_manifest_sha256'] == sha(inputs)
        assert saved['scenes'] == len(saved['raw_files']) == count and saved['pilot_receipt'] == pilot_receipt
        assert saved['csv_sha256'] == sha(scored/'per_sample.csv') and saved['summary'] == rows(scored/'summary.csv')[0]
        assert all(sha(table/'waveforms'/(uid+'.npz')) == digest for uid,digest in saved['raw_files'].items())
        return
    cli = ['eval_doa_preservation', 'spatex_variable', '--project_root', str(source), '--testset', str(scenes),
           '--output_root', str(destination), '--label_cache', str(destination/'labels.csv'),
           '--pretrain_path', str(checkpoint), '--device', 'cpu', '--n_workers', '0', '--batch_size', '2',
           '--num_samples', str(count), '--offsets', '0']
    if not (destination/'labels.json').is_file():
        with patch.object(sys, 'argv', [cli[0], *cli[2:], '--build_label_cache']):
            upstream.main()
    unpack = upstream.unpack_batch
    load = upstream.utils.load_checkpoint
    batch_ids = []
    traces = {}

    def unpack_batch(*args, **kwargs):
        batch = unpack(*args, **kwargs)
        batch_ids[:] = [str(m['sample_id']) for m in batch[-1]]
        assert all(m['clue_azim_deg'] == m['azim_deg'] for m in batch[-1])
        return batch

    def load_model(path, model, **kwargs):
        result = load(path, model, **kwargs)

        def table_output(mixture, *args, mic_mask, **kwargs):
            estimates = []
            for i, uid in enumerate(batch_ids):
                assert uid not in traces
                paths = [scenes/'meta'/(uid+'.json')] + [
                    scenes/name/(uid+'.wav') for name in ('target','enrollment','mixture')]
                assert [sha(p) for p in paths] == metadata[uid]
                wave = table/'waveforms'/(uid+'.npz')
                digest = sha(wave)
                with np.load(wave, allow_pickle=False) as archive:
                    values = torch.from_numpy(archive['output'])
                n = read(paths[0])['n_valid_mics']
                assert values.shape == (n, 16000) and values.dtype == torch.float32
                assert mic_mask[i].tolist() == [1.0]*n + [0.0]*(mixture.shape[1]-n)
                values = F.pad(values,(0,0,0,mixture.shape[1]-n))
                if int(uid) < 2:
                    pilot_wave = pilot/'waveforms'/(uid+'.npz')
                    assert sha(pilot_wave) == read(pilot/'waveforms/recordings.json')['outputs'][uid]['file_sha256']
                    with np.load(pilot_wave, allow_pickle=False) as native:
                        assert np.array_equal(native['output'], values.numpy())
                        assert np.array_equal(native['mic_mask'], mic_mask[i].numpy())
                if raw_receipt:
                    assert digest == raw_receipt['waveforms'][uid]['file_sha256']
                traces[uid] = digest
                estimates.append(values)
            return torch.stack(estimates), None

        model.forward = table_output
        return result

    with patch.object(sys, 'argv', cli), patch.object(upstream, 'unpack_batch', unpack_batch), \
            patch.object(upstream.utils, 'load_checkpoint', load_model):
        upstream.main()
    native_rows = rows(pilot/'spatex_variable'/subset/'per_sample.csv')
    assert rows(scored/'per_sample.csv')[:2] == native_rows
    assert len(native_rows) == 2 and len(traces) == count
    result = dict(scenes=count, raw_table=str(table), raw_command_sha256=sha(table/'command.json'),
                  input_manifest_sha256=sha(inputs), pilot_receipt=pilot_receipt,
                  identical_to_native_pilot_rows=len(native_rows), raw_files=traces,
                  csv_sha256=sha(scored/'per_sample.csv'), summary=rows(scored/'summary.csv')[0],
                  scope=f'Spatial scoring of same-environment raw {device.upper()} table inference, offset zero.')
    pending = destination/'comparison.pending'
    pending.write_text(json.dumps(result, indent=2)+'\n')
    pending.replace(completed)
    print(count, result['summary']['mean_doa_drift_deg'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subset', choices=('1_4ch_fixed','3_var_match'))
    parser.add_argument('--count', type=int, choices=(2,500), required=True)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    options = parser.parse_args()
    run(options.subset, options.count, options.device)
