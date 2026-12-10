"""Compare the released frame-by-frame decoder with Lightning on the same AMI raw audio."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import hyperpyyaml
import numpy as np
import torch

from lseend_ami import ROOT, SOURCE, load_model, prepare
from datasets.feature import extract_fbank
from metrics import DiarizationErrorRate, gen_ref
from streaming_infer_dia import build_streaming_cnn, streaming_predict


def sha(path):
    with path.open('rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def environment_python(executable):
    path = Path(executable)
    return str(path.parent.resolve()/path.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['dev', 'test'])
    parser.add_argument('--pilot', action='store_true', help='Process only the shortest original recording.')
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1]
    dataset = ROOT/'data'/('ami-dev' if args.split == 'dev' else 'ami')
    roster = [r for r in json.loads((dataset/'manifest.json').read_text()) if r['channel'] == 'ihm']
    expected = set((ROOT/'src/ami/lists'/f'{args.split}.meetings.txt').read_text().split())
    assert len(roster) == len(expected) and {r['session'] for r in roster} == expected
    rows = sorted(roster, key=lambda r: (r['frames'], r['session']))
    if args.pilot:
        rows = rows[:1]
    out = ROOT/'outputs'/f'lseend-streaming-{args.split}'
    out.mkdir(exist_ok=True)
    native = ROOT/'outputs'/f'lseend-native-{args.split}'
    reference = {r['uid']: r for r in json.loads((native/'recordings.json').read_text())}
    config_path = SOURCE/'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
    with config_path.open() as stream:
        cfg = hyperpyyaml.load_hyperpyyaml(stream)
    config = cfg['data']
    weights = ROOT/'models/lseend/ami.ckpt'
    release = json.loads((base/'locks/sources.json').read_text())['lseend']['commit']
    module = SOURCE/'streaming_infer_dia.py'
    assert module.read_bytes() == subprocess.check_output(['git', '-C', SOURCE, 'show', release+':LS-EEND/streaming_infer_dia.py'])
    python = environment_python(sys.executable)
    identity = dict(python=python, model_commit=release, streaming_module_sha256=sha(module),
                    config_sha256=sha(config_path), checkpoint_sha256=sha(weights), split=args.split,
                    max_speakers=config['max_speakers'], threshold=0.5, median=1,
                    scorer_sha256=sha(SOURCE/'metrics.py'), command=[python, str(Path(__file__).resolve()), args.split])
    assert identity['checkpoint_sha256'] == json.loads((base/'locks/direct.json').read_text())['lseend/ami.ckpt']['sha256']
    device = torch.device('cpu')
    with (out/'.writer.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if (out/'command.json').is_file():
            previous = json.loads((out/'command.json').read_text())
            previous['python'] = environment_python(previous['python'])
            previous['command'][0] = environment_python(previous['command'][0])
            assert previous == identity
        else:
            save(out/'command.json', identity)
        model = load_model(cfg).to(device)
        cnn = build_streaming_cnn(model, device)
        results = []
        for row in rows:
            uid = row['session']
            released = reference[uid]
            control = native/released['native_npy']
            assert sha(control) == released['native_npy_sha256'] and released['raw_sha256'] == row['sha256']
            directory = out/uid
            directory.mkdir(exist_ok=True)
            receipt = directory/'recording.json'
            logits_file = directory/(uid + '.npy')
            posterior_file = directory/(uid + '.h5')
            if receipt.is_file():
                record = json.loads(receipt.read_text())
                assert record['uid'] == uid and record['raw_sha256'] == row['sha256']
                assert record['logits_sha256'] == sha(logits_file) and record['posterior_sha256'] == sha(posterior_file)
                assert record['lightning_logits_sha256'] == sha(control)
                results.append(record)
                continue
            with TemporaryDirectory(dir=os.getenv('XDG_RUNTIME_DIR')) as temp:
                work = Path(temp)
                prepare(work, [row], dataset, args.split)
                wave = work/(uid+'.wav')
                assert sha(wave) == released['pcm_8k_wav_sha256']
                feat = extract_fbank(str(wave), context_size=config['context_recp'], input_transform=config['feat_type'],
                                     frame_size=config['feat']['win_length'], frame_shift=config['feat']['hop_length'],
                                     subsampling=config['subsampling'])
                with torch.inference_mode():
                    all_logits = streaming_predict(model, cnn, feat, config['max_speakers']+2, device)
                logits = all_logits[:,1:-1].contiguous().numpy()
                assert np.isfinite(logits).all() and logits.shape == (len(feat), config['max_speakers'])
                np.save(logits_file, logits)
                with h5py.File(posterior_file, 'w') as stream:
                    stream['T_hat'] = torch.sigmoid(all_logits[:,1:-1]).numpy()
                config['val_data_dir'] = str(work)
                metric = DiarizationErrorRate(collar=0, skip_overlap=False)
                gen_ref(cfg, str(directory), metric, threshold=0.5, median=1)
                batch = np.load(control, allow_pickle=False)
                common = min(len(logits), len(batch))
                differences = logits[:common] - batch[:common]
                record = dict(uid=uid, raw_sha256=row['sha256'], pcm_8k_wav_sha256=sha(wave),
                              feature_sha256=hashlib.sha256(feat.numpy().tobytes()).hexdigest(), frames=len(logits),
                              lightning_frames=len(batch), common_frames=common, lightning_logits_sha256=sha(control),
                              changes_on_common_frames=int(np.count_nonzero((logits[:common]>0) != (batch[:common]>0))),
                              max_abs_logit_difference=float(np.abs(differences).max()),
                              logits_sha256=sha(logits_file), posterior_sha256=sha(posterior_file),
                              components={k:float(v) for k,v in metric.accumulated_.items()})
                save(receipt, record)
                results.append(record)
                print(uid, record['frames'], record['changes_on_common_frames'], flush=True)
        totals = {k:sum(r['components'][k] for r in results) for k in results[0]['components']}
        der = 100*sum(totals[k] for k in ('confusion', 'false alarm', 'missed detection'))/totals['total']
        save(out/('pilot.json' if args.pilot else 'score.json'),
             dict(split=args.split, full_split=not args.pilot, recordings=len(results), DER_percent=der,
                  components=totals, rows=results))
        print('DER', der, flush=True)


if __name__ == '__main__':
    main()
