"""Run the released simulated-data test_step and scorer on the two published raw mixtures."""
import argparse
from decimal import Decimal
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import hyperpyyaml
import numpy as np
import soundfile
import yaml

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
source = root / 'src/lseend'
official = source / 'LS-EEND'
sys.path.insert(0, str(official))
from metrics import DiarizationErrorRate, gen_ref


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--restore-decoder-names',action='store_true',help='Apply the checkpoint name migration from the released streaming entry.')
    parser.add_argument('--resume-score',action='store_true',help='Recover scoring after the native test and conversion succeeded.')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=args.resume_score)
    if args.resume_score:
        assert (out/"conversion.log").stat().st_size > 0 and not (out/"score.json").exists()
    revision = json.loads((base / 'locks/sources.json').read_bytes())['lseend']['commit']
    ckpt = root / 'models/lseend/simu_1-8spk.ckpt'
    expected = json.loads((base / 'locks/direct.json').read_bytes())['lseend/simu_1-8spk.ckpt']['sha256']
    assert sha(ckpt) == expected

    def pinned(relative):
        path = source / relative
        assert path.read_bytes() == subprocess.check_output(['git','-C',source,'show',f'{revision}:{relative}'])
        return path

    data = out / 'data'
    data.mkdir(exist_ok=args.resume_score)
    rows = []
    tables = {name: [] for name in ('wav.scp','segments','utt2spk','reco2dur')}
    for wav, rttm in [('FS-EEND/example/mix_0000077.wav','FS-EEND/example/rttm_0000077'),
                      ('LS-EEND/test_samples/mix_0000176.wav','LS-EEND/test_samples/ground_truth_4spk_mix176_rttm')]:
        audio, ref = pinned(wav), pinned(rttm)
        info = soundfile.info(audio)
        assert info.samplerate == 8000 and info.channels == 1
        lines = [line.split() for line in ref.read_text().splitlines() if line.strip()]
        uid, = {line[1] for line in lines}
        assert 'swb_sre_ts_ns4_beta9_500_' in uid and uid.endswith(audio.stem)
        assert len({line[7] for line in lines}) == 4
        tables['wav.scp'].append(f'{uid} {audio}')
        tables['reco2dur'].append(f'{uid} {Decimal(info.frames)/8000}')
        for index, line in enumerate(lines):
            key = f'{uid}-{index:04d}'
            end = Decimal(line[3]) + Decimal(line[4])
            tables['segments'].append(f'{key} {uid} {line[3]} {end}')
            tables['utt2spk'].append(f'{key} {line[7]}')
        rows.append(dict(uid=uid, audio=wav, reference=rttm, audio_sha256=sha(audio), reference_sha256=sha(ref),
                         samples=info.frames, segments=len(lines)))
    empty = out / 'empty-train'
    empty.mkdir(exist_ok=args.resume_score)
    for name, lines in tables.items():
        (data / name).write_text('\n'.join(lines)+'\n')
        (empty / name).write_text('')
    conf = pinned('LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_infer.yaml')
    with conf.open() as stream:
        cfg = hyperpyyaml.load_hyperpyyaml(stream)
    cfg['data'].update(train_data_dir=str(empty), val_data_dir=str(data))
    cfg['training'].update(n_workers=0)
    cfg['log']['log_dir'] = str(out / 'logs/model')
    config = out / 'evaluation.yaml'
    config.write_text(yaml.safe_dump(cfg))
    native = out / 'native'
    (native/'train').mkdir(parents=True,exist_ok=args.resume_score)
    if not args.resume_score:
        (native/'train/utils').symlink_to(official/'train/utils',target_is_directory=True)
    assert (native/'train/utils').resolve() == official/'train/utils'
    check = out/'checkpoint'
    check.mkdir(exist_ok=args.resume_score)
    if not args.resume_score:
        (check/ckpt.name).symlink_to(ckpt)
    assert (check/ckpt.name).resolve() == ckpt
    patches = []
    def adapt(name, replacements):
        src = pinned('LS-EEND/' + name)
        original = src.read_text()
        updated = original
        for old,new in replacements:
            assert updated.count(old) == 1, old
            updated = updated.replace(old, new)
        if args.resume_score:
            assert (native/name).read_text() == updated
        else:
            (native/name).write_text(updated)
        patches.extend(difflib.unified_diff(original.splitlines(True),updated.splitlines(True),
                                             fromfile='official/'+name,tofile='run/'+name))
    entry = 'train_dia_simu.py'
    load_line = 'state_dict = torch.load(test_folder + "/" + c, map_location="cpu")\n'
    if args.restore_decoder_names:
        streaming = pinned('LS-EEND/streaming_infer_dia.py').read_text()
        assert 'attractor_decoder.layers' in streaming and 'dec.layers' in streaming
        load_line += ('        renamed = {k.replace("dec.attractor_decoder.layers.", "dec.layers."): v '
                      'for k, v in state_dict.items()}\n'
                      '        assert len(renamed) == len(state_dict) and set(renamed) == set(spk_dia_main.state_dict())\n'
                      '        state_dict = renamed\n')
    adapt(entry, [('state_dict = torch.load(test_folder + "/" + c)\n', load_line)])
    test = 'train/oln_tfm_enc_dec_on_the_fly.py'
    marker = '    def test_step(self, batch, batch_index):\n        feats, labels, rec = batch'
    adapt(test, [(marker, marker + '\n        np.save(rec[0]+".features.npy", feats[0].detach().cpu().numpy())\n'
                   '        np.save(rec[0]+".labels.npy", labels[0].detach().cpu().numpy())'),
                  ('        # np.save(f"./outputs/data/onl_{num_spks}spk_version{version}/preds/',
                   '        np.save(f"./outputs/data/onl_{num_spks}spk_version{version}/preds/')])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(official),os.getenv('PYTHONPATH','')]))
    command = [sys.executable, str(native/entry), '--configs', str(config), '--test_from_folder', str(check)]
    if args.resume_score:
        assert json.loads((out/'command.json').read_bytes()) == command
    else:
        write(out/'command.json', command)
        (out/'native.patch').write_text(''.join(patches))
        with (out/'test.log').open('x') as log:
            subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    pred_dir, = (out/'outputs').rglob('preds')
    converter = pinned('LS-EEND/visualize/gen_h5_output.py')
    from_pattern = '/mnt/home/liangdi/projects/pl_version/ls_eend/outputs/data/onl_allspk_version_10w_ver_204_ch_ver_88/'
    (native/'visualize').mkdir(exist_ok=args.resume_score)
    adapt('visualize/gen_h5_output.py', [(f'"{from_pattern}preds"', repr(str(pred_dir))),
                                          (f'"{from_pattern}preds_h5"', repr(str(out)))])
    if args.resume_score:
        assert (out/'native.patch').read_text() == ''.join(patches)
    else:
        (out/'native.patch').write_text(''.join(patches))
        with (out/'conversion.log').open('x') as log:
            subprocess.run([sys.executable,str(native/'visualize/gen_h5_output.py')],cwd=out,env=env,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    metric = DiarizationErrorRate(collar=50)
    gen_ref(cfg, str(out), metric)
    for row in rows:
        uid = row['uid']
        with h5py.File(out/(uid+'.h5')) as handle:
            probs=handle['T_hat'][:]
            row['posterior_sha256']=hashlib.sha256(probs.tobytes()).hexdigest()
            row['posterior_shape']=list(probs.shape)
        for label,path in [('logits',pred_dir/(uid+'.npy')),('features',out/(uid+'.features.npy')),
                           ('labels',out/(uid+'.labels.npy'))]:
            arr=np.load(path,allow_pickle=False)
            row[label+'_sha256']=sha(path)
            row[label+'_shape']=list(arr.shape)
            assert np.isfinite(arr).all()
    write(out/'score.json',dict(scope='Two released four-speaker example mixtures from the ts_ns4_beta9_500 recipe.',
         recordings=rows,source_commit=revision,checkpoint_sha256=expected,patch_sha256=sha(out/'native.patch'),
         scorer_sha256=sha(pinned('LS-EEND/metrics.py')),converter_sha256=sha(converter),python=sys.executable,
         der_percent=100*float(abs(metric)),components={k:float(v) for k,v in metric.accumulated_.items()}))


if __name__ == '__main__':
    main()
