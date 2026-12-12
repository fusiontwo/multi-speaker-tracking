"""Trace a fixed development recording through the release STFT, log mel and cumulative mean."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import hyperpyyaml
import numpy as np
import soundfile as sf

from lseend_ami import BASE, ROOT, SOURCE, prepare, validation_set
from lseend_ami_resampling_probe import sha
from datasets import feature


def fingerprint(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def main():
    inputs = BASE / 'evidence/inputs'
    prior_file = inputs / 'lseend-ami-dither-control.json'
    prior = json.loads(prior_file.read_bytes())
    uid = prior['recording']
    data = ROOT / 'data/ami-dev'
    row, = (r for r in json.loads((data/'manifest.json').read_bytes()) if r['session'] == uid)
    cfg_file = SOURCE / 'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
    with cfg_file.open() as stream:
        cfg = hyperpyyaml.load_hyperpyyaml(stream)['data']
    assert sha(cfg_file) == prior['configuration_sha256'] and sha(data/row['file']) == prior['source_sha256']
    assert sha(Path(shutil.which('sox'))) == prior['sox_sha256']
    expected = prior['comparisons']['upstream_vs_no_dither']
    observations = []
    facts = {}
    logs = []
    with tempfile.TemporaryDirectory() as work:
        original = Path(work)/'control'
        original.mkdir()
        prepare(original, [row], data, 'dev')
        for idx, (name, command) in enumerate(zip(('default_dither','disabled'), prior['commands'], strict=True)):
            folder = Path(work)/name
            folder.mkdir()
            wav = folder/(uid+'.wav')
            with (data/row['file']).open('rb') as source, wav.open('wb') as out:
                subprocess.run(command, stdin=source, stdout=out, stderr=subprocess.PIPE, check=True)
            for file in ('segments','utt2spk','reco2dur'):
                shutil.copyfile(original/file, folder/file)
            (folder/'wav.scp').write_text(f'{uid} {wav}\n')
            assert fingerprint(sf.read(wav,dtype='int16')[0]) == expected['pcm']['sha256'][idx]
            dataset = validation_set(folder,cfg)
            rec, _, st, ed = dataset.chunk_indices[0]
            assert rec == uid and st == 0 and len(dataset) == 1
            spectrum, labels = feature.get_labeledSTFT(dataset.data, rec, st, ed, dataset.frame_size,
                                                        dataset.frame_shift, dataset.n_speakers)
            unnormalized = feature.transform(spectrum, 'logmel23', dtype=np.float64)
            centered = feature.transform(spectrum, 'logmel23_cummn')
            # This normal WAV branch uses float64. Match the dtype returned by the release reader.
            assert spectrum.dtype == np.complex128
            cumulative = np.cumsum(unnormalized,axis=0) / np.arange(1,len(unnormalized)+1)[:,None]
            np.testing.assert_array_equal((unnormalized - cumulative).astype(np.float32), centered)
            spliced, labels = feature.subsample(feature.splice(centered,dataset.context_size), labels, dataset.subsampling)
            assert fingerprint(spliced) == expected['features']['sha256'][idx]
            observations.append((unnormalized, centered, spliced, labels))
            del spectrum, cumulative
            facts[name] = dict(wav_sha256=sha(wav), log_mel_sha256=fingerprint(unnormalized),
                               normalized_sha256=fingerprint(centered), model_input_sha256=fingerprint(spliced),
                               floor_bins=int(np.sum(unnormalized == -10.0)))
            path = ROOT/'outputs'/('lseend-upstream-sox-dev' if idx == 0 else 'lseend-development-dither')/(uid+'.npy')
            logits = np.load(path,allow_pickle=False)
            assert fingerprint(logits) == expected['logits']['sha256'][idx]
            logs.append(logits)
    (log_a,cm_a,spliced_a,labels),(log_b,cm_b,spliced_b,other_labels) = observations
    np.testing.assert_array_equal(labels,other_labels)
    diff = np.abs(log_a - log_b)
    normalized_diff = np.abs(cm_a-cm_b)
    changed = (logs[0] > 0) != (logs[1] > 0)
    assert int(changed.sum()) == expected['changed_decisions']
    assert diff.shape == normalized_diff.shape and diff.shape[1] == 23
    crossover = (log_a == -10.0) != (log_b == -10.0)
    index = tuple(map(int, np.unravel_index(np.argmax(diff), diff.shape)))
    per_band = [dict(mel_band=b,mean_abs_log_delta=float(diff[:,b].mean()),max_abs_log_delta=float(diff[:,b].max()),
                     floor_crossings=int(crossover[:,b].sum())) for b in range(diff.shape[1])]
    active = labels.any(axis=1)
    max_context = np.max(np.abs(spliced_a-spliced_b),axis=1)
    masks = {'speech':active, 'silence':~active}
    groups = {name:dict(model_frames=int(mask.sum()),changed_frames=int(changed[mask].any(axis=1).sum()),
                        changed_speaker_decisions=int(changed[mask].sum()),
                        mean_max_context_delta=float(max_context[mask].mean())) for name,mask in masks.items()}
    basis = feature.librosa.filters.mel(sr=8000,n_fft=256,n_mels=23)
    band = np.where(basis[index[1]] > 0)[0]
    report=dict(recording=uid,split='development',source_sha256=prior['source_sha256'],prior_sha256=sha(prior_file),
                official_feature_source=sha(Path(feature.__file__)),official_mel_basis_sha256=fingerprint(basis),
                fft_size=256,window_samples=dataset.frame_size,hop_samples=dataset.frame_shift,python_inputs=facts,
                original_10ms_frames=len(diff),bands=23,threshold_crossings=int(crossover.sum()),
                mean_abs_log_delta=float(diff.mean()),max_abs_log_delta=float(diff.max()),
                max_bin=dict(frame_10ms=index[0],mel_band=index[1],frequency_bin_support_Hz=[float(i * 8000 / 256) for i in (band[0],band[-1])],
                             default_log_mel=float(log_a[index]),no_dither_log_mel=float(log_b[index])),
                mean_abs_normalized_delta=float(normalized_diff.mean()),max_abs_normalized_delta=float(normalized_diff.max()),
                mel_bands=per_band,groups=groups,total_changed_decisions=int(changed.sum()),
                scope='One previously selected AMI development session. The authors’ resampling command is unknown.')
    dest=inputs/'lseend-ami-dither-front-end-stages.json'
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(uid,index,diff.max(),int(crossover.sum()),groups,flush=True)


if __name__=='__main__':
    main()
