"""RSL2019 reference transcripts for the PLLM RSL QA set: DiCoW v3.3 (BUT-FIT, Whisper-large-v3-turbo based TS-ASR, local copy
.artifacts/models/dicow), CPU, greedy, English, every frame of the clip marked 'target' in the STNO mask (single speaker),
frames after the clip 'silence'. Independent of the system under test (granite-speech). Usage: rsl_asr.py <mono.npz> <out.json>
or rsl_asr.py --wav <file.wav>."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
MD = '/home/yereum/proj/multi-speaker/own/baseline/.artifacts/models/dicow'


def load():
    from transformers import WhisperFeatureExtractor, WhisperTokenizer
    sys.path.insert(0, str(Path(MD).parent))                 # local model code imported as namespace package 'dicow'
    from dicow.modeling_dicow import DiCoWForConditionalGeneration
    m = DiCoWForConditionalGeneration.from_pretrained(MD, local_files_only=True, torch_dtype=torch.float32).eval()
    tk = WhisperTokenizer.from_pretrained(MD)
    m.tokenizer = tk                                          # DiCoW's generate post-processing reads model.tokenizer
    return m, WhisperFeatureExtractor.from_pretrained(MD), tk


@torch.no_grad()
def transcribe(m, fe, tk, x16):
    ff = fe(x16, sampling_rate=16000, return_tensors='pt', return_attention_mask=True)
    f = ff['input_features']
    nfr = min(1500, int(np.ceil(len(x16) / 320)))
    stno = torch.zeros(1, 4, 1500)
    stno[0, 1, :nfr] = 1.0
    stno[0, 0, nfr:] = 1.0
    out = m.generate(input_features=f, attention_mask=ff['attention_mask'], stno_mask=stno, language='en', task='transcribe', num_beams=1, do_sample=False,
                     max_new_tokens=200)
    seq = out['sequences'] if isinstance(out, dict) else out
    return tk.decode(seq[0], skip_special_tokens=True).strip()


if __name__ == '__main__':
    torch.set_num_threads(int(__import__('os').environ.get('ASR_THREADS', '4')))
    m, fe, tk = load()
    if sys.argv[1] == '--wav':
        import soundfile as sf
        from scipy.signal import resample_poly
        x, fs = sf.read(sys.argv[2], dtype='float32')
        x = x[:, :4].mean(1) if x.ndim == 2 else x
        x16 = resample_poly(x, 1, fs // 16000).astype(np.float32)
        t0 = time.time()
        print(json.dumps(dict(file=sys.argv[2], text=transcribe(m, fe, tk, x16), sec=time.time() - t0, dur=len(x16) / 16000)))
    else:
        z = np.load(sys.argv[1])
        keys, lens, data = z['keys'].tolist(), z['lens'], z['data']
        offs = np.concatenate([[0], np.cumsum(lens)])
        res = {}
        t0 = time.time()
        for i, k in enumerate(keys):
            x16 = data[offs[i]:offs[i + 1]].astype(np.float32) / 32768.0
            res[k] = transcribe(m, fe, tk, x16)
            if i % 25 == 0:
                print(f'{time.strftime("%H:%M:%S")} {i}/{len(keys)} {time.time() - t0:.0f}s {k}: {res[k]}', flush=True)
        Path(sys.argv[2]).write_text(json.dumps(dict(model='DiCoW v3.3 local copy', decoding='greedy en, all-target STNO',
                                                     transcripts=res), indent=1))
