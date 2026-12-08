"""Reconstruct the two Beth inputs from the release WAVs without loading the decoder."""
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperFeatureExtractor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def captured_array(run, entry):
    path = run/entry['path']
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == entry['file_sha256']
    return np.load(path, mmap_mode='r')


def main():
    torch.set_num_threads(1)
    run = ROOT/'audit/completion-20261203/dixtral/run-mq68ljcc'
    capture = json.loads((run/'observed-inputs.json').read_bytes())
    extractor = WhisperFeatureExtractor.from_pretrained(ROOT/'.artifacts/models/dixtral', local_files_only=True)
    results = {}
    for call, slot in ((0, 0), (1, 1)):
        cut, speaker = capture['native_batches'][call][slot]
        assert speaker == 'Beth'
        device = cut.split('MTG_32069_')[1].split('-')[0]
        (path,) = (ROOT/'.artifacts/data/nsf-audio').glob('benchmark-datasets/eval_set/*/MTG/MTG_32069/'+device+'/ch0.wav')
        x, rate = sf.read(path, dtype='float32')
        assert rate == 16000 and sf.info(path).subtype == 'PCM_16'
        pcm = captured_array(run, capture['audio'][cut]).reshape(-1)
        np.testing.assert_array_equal(x, pcm)
        native = capture['calls'][call]['input_features']
        features = captured_array(run, native).view(np.float32).reshape(native['shape'])
        got = extractor(x, sampling_rate=rate, return_tensors='np', padding=True, truncation=False,
                        pad_to_multiple_of=480000)['input_features'].reshape(128,12,3000).transpose(1,0,2)
        rows = []
        for i, chunk in enumerate(got):
            raw = x[480000*i:480000*(i+1)]
            ref = features[12*slot+i]
            err = np.abs(chunk-ref)
            np.testing.assert_array_equal(chunk, ref)
            rows.append(dict(chunk=i, samples=len(raw), rms_dbfs=float(10*np.log10(np.mean(raw.astype(float)**2))),
                             peak=float(abs(raw).max()), full_scale=int(np.sum((raw==-1)|(raw==32767/32768))),
                             zero=int((raw==0).sum()), feature_max_error=float(err.max()),
                             feature_mean_error=float(err.mean())))
        results[cut] = dict(wav_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), chunks=rows)
    (HERE/'dixtral-frontend.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
