"""Frozen, exploratory transfer of dev input/decoder diagnosis; no weight changes."""
from pathlib import Path
import argparse, datetime, json, sys, time
import numpy as np
from evaluation.io import digest, write_jsonl
from evaluation.locata import load_recording
from evaluation.phasecoder_transfer import common_gain

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'vendor/phasecoder'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/phasecoder_locata_transfer.json')
    parser.add_argument('--output', default='results/metrics/phasecoder_locata_transfer')
    parser.add_argument('--split', choices=['dev', 'eval'], required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.output)/args.split
    if out.exists():
        raise FileExistsError('Preserve completed and interrupted inference evidence')
    base = Path('results/metrics/phasecoder_locata')/args.split
    original_lock = json.loads((base/'protocol_lock.json').read_text())
    folders = list(map(Path, original_lock['cohort']))
    out.mkdir(parents=True)
    lock = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        config=cfg, config_sha256=digest(args.config), runner_sha256=digest(__file__),
        adapter_sha256=digest(ROOT/'evaluation/locata.py'),
        preprocessing_sha256=digest(ROOT/'evaluation/phasecoder_transfer.py'),
        original_protocol_sha256=digest(base/'protocol_lock.json'),
        dev_diagnostic_sha256=digest(cfg['dev_evidence']), cohort=original_lock['cohort'])
    (out/'protocol_lock.json').write_text(json.dumps(lock, indent=2))
    import jax
    from phasecoder_jax import checkpoint_utils, phasecoder_model, utils
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    tick = time.perf_counter()
    model, leaves = load_published_ocdbt(ROOT/'vendor/phasecoder/checkpoints/v1')
    load_seconds = time.perf_counter() - tick
    costs = []
    for folder in folders:
        tick = time.perf_counter()
        full_audio, full_xyz, full_records, full_meta = load_recording(folder, cfg['selected_channels_for_gain'])
        gain, peak = common_gain(full_audio, cfg['common_peak_target'])
        common_seconds = time.perf_counter() - tick
        for profile in cfg['profiles']:
            start = time.perf_counter()
            if profile['channels'] == cfg['selected_channels_for_gain']:
                windows, xyz, records, meta = full_audio, full_xyz, full_records, full_meta
            else:
                windows, xyz, records, meta = load_recording(folder, profile['channels'])
                np.testing.assert_array_equal(windows, full_audio[:, :, profile['channels']])
            # Never mutate cached full-channel samples/records.
            batch_audio = windows * gain
            mic = phasecoder_model.arbitrary_mic_geometry_embeddings(xyz)
            if profile['MPE'] == 'zero':
                mic = np.zeros_like(mic)
            if not np.isfinite(mic).all():
                raise ValueError('Nonfinite original positional encoding')
            preprocessing = time.perf_counter() - start
            task, rec = folder.parents[1].name, folder.parent.name
            rid = f'{args.split}/{task}/{rec}/benchmark2'
            target = out/profile['name']; target.mkdir(exist_ok=True)
            heads = [[], [], [], []]; feature_time = model_time = 0.
            for first in range(0, len(windows), cfg['batch_size']):
                batch = batch_audio[first:first+cfg['batch_size']]; n = len(batch)
                if n < cfg['batch_size']:
                    batch = np.pad(batch, ((0, cfg['batch_size']-n), (0, 0), (0, 0)))
                tick = time.perf_counter()
                features = utils.get_mag_phase_features(batch); features.block_until_ready()
                feature_time += time.perf_counter() - tick
                tick = time.perf_counter()
                predictions = [np.asarray(x)[:n] for x in checkpoint_utils.eval_step(model, features, mic)]
                model_time += time.perf_counter() - tick
                for i, values in enumerate(predictions):
                    if not np.isfinite(values).all():
                        raise ValueError('Nonfinite published-model output')
                    heads[i].extend(values)
            arrays = dict(zip(['azimuth', 'distance', 'elevation', 'embeddings'], map(np.asarray, heads)))
            name = f'{task}_{rec}'
            np.savez_compressed(target/(name+'.npz'), **arrays)
            rows = [dict(r, dataset='LOCATA', split=args.split, task=task, recording=rid,
                session=rid, profile=profile['name'], channel_subset=profile['channels'],
                common_gain=gain, reference_peak=peak, ablation_scope=profile['scope'],
                azimuth_bin=int(arrays['azimuth'][i].argmax()),
                distance_bin=int(arrays['distance'][i].argmax()),
                elevation_bin=int(arrays['elevation'][i].argmax()),
                azimuth_confidence=float(arrays['azimuth'][i].max()),
                no_source_probability=float(arrays['azimuth'][i, -1])) for i, r in enumerate(records)]
            write_jsonl(target/(name+'.jsonl'), rows)
            costs.append(dict(profile=profile['name'], recording=rid, **meta,
                common_gain=gain, reference_peak=peak, common_preprocessing_seconds=common_seconds,
                profile_preprocessing_seconds=preprocessing, feature_seconds=feature_time,
                model_seconds=model_time, profile_wall_seconds=time.perf_counter()-start,
                standalone_wall_seconds=common_seconds+time.perf_counter()-start,
                FLOPs=None, peak_GPU_memory_bytes=None,
                cost_scope='CPU; common full8 IO/resampling/GT/gain charged to every standalone profile; subset IO charged additionally; JIT included; model load separate; no streaming latency claim'))
            (out/'costs.json').write_text(json.dumps(costs, indent=2))
            print(json.dumps(dict(recording=rid, profile=profile['name'], frames=len(rows),
                seconds=costs[-1]['standalone_wall_seconds'])), flush=True)
    original = json.loads((base/'provenance.json').read_text())
    provenance = dict(status='completed_exploratory_contract_transfer_and_channel_MPE_ablations',
        exact_paper_table_reproduction=False, untouched_test_claim=False,
        recordings=len(folders), profiles=len(cfg['profiles']),
        frames_per_profile=sum(c['complete_frames'] for c in costs if c['profile']==cfg['profiles'][0]['name']),
        loaded_checkpoint_leaves=leaves, checkpoint_load_seconds=load_seconds,
        checkpoint_tree_sha256=original['checkpoint_tree_sha256'],
        upstream_commit=original['upstream_commit'], devices=[str(d) for d in jax.devices()],
        protocol_lock_sha256=digest(out/'protocol_lock.json'))
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance), flush=True)


if __name__ == '__main__':
    main()
