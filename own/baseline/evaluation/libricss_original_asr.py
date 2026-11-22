"""Author LibriCSS BLSTM/fbank + native Kaldi decoding, without PyKaldi bindings.

The original modules/weights are loaded unchanged. Only archive IO, subprocess
orchestration and removed numpy/OpenFst spellings are adapted. Oracle utterance
boundaries and reference-based output-stream selection are evaluation-only.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import soundfile as sf
import torch
import kaldiio
import yaml

from evaluation.io import digest, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = ROOT/'vendor/pykaldi2_libricss'
KALDI = ROOT/'.kaldi/bin'
GRID = [(lmwt, wip) for wip in (0., .5, 1.) for lmwt in range(7, 18)]


class NumpyCompatibility:
    """Module-local deprecated dtype alias; no global numpy monkey patch."""
    int = int
    def __getattr__(self, name):
        return getattr(np, name)


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, AUTHOR/relative)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def word_error(reference, hypothesis):
    # Same token edit distance as author utt_wer.py; no additional normalizer.
    previous = list(range(len(hypothesis)+1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(hypothesis, 1):
            current.append(min(previous[j]+1, current[-1]+1, previous[j-1]+(a != b)))
        previous = current
    return previous[-1]


def original_inputs(split, limit=None):
    sessions = [s for s in read_jsonl(ROOT/'results/manifests/sessions.jsonl')
        if s['dataset'] == 'libricss' and s['split'] == split]
    if len(sessions) != (6 if split == 'dev' else 54):
        raise ValueError('Incomplete official session partition')
    rows = []
    for session in sessions:
        recording = Path(session['recordings'][0]['audio_paths'][0]).parent
        transcript = recording.parent/'transcription/utterance_transcription.txt'
        lines = transcript.read_text().splitlines()
        if len(lines) != len(session['utterances']):
            raise ValueError('Release/manifest utterance count mismatch')
        for i, line in enumerate(lines):
            name, text = line.split('\t', 1)
            if name != f'utterance_{i}.wav':
                raise ValueError('Unexpected original release ordering')
            path = recording/'utterances'/name
            info = sf.info(path)
            if info.samplerate != 16000 or info.channels != 7:
                raise ValueError('Original seven-channel utterance required')
            rows.append(dict(utterance_id=session['session']+'_'+Path(name).stem,
                manifest_utterance_id=session['utterances'][i]['utterance_id'],
                session=session['session'], split=split, path=str(path),
                audio_sha256=digest(path), frames=info.frames,
                reference=text.replace('<NOISE>', '').replace('<SPOKEN_NOISE>', '').split(),
                annotation_sha256=digest(transcript)))
    return rows if limit is None else rows[:limit]


class Features(torch.utils.data.Dataset):
    def __init__(self, inputs, provider):
        self.inputs = inputs
        self.provider = provider
        self.author = module('libricss_author_features', 'feature/feature.py')
        self.author.np = NumpyCompatibility()

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        item = self.inputs[index]
        wave = self.provider(item)
        if wave.dtype != np.float32 or wave.ndim != 1 or not np.isfinite(wave).all():
            raise ValueError('Finite float32 mono ASR stream required')
        features = self.author.logfbank80(wave)
        features = features-np.mean(features, axis=0, keepdims=True)
        return features, [item['decode_id']]


def raw_provider(item):
    wave, rate = sf.read(item['path'], dtype='float32', always_2d=True)
    if rate != 16000:
        raise ValueError('No implicit resampling')
    return wave[:, item['channel']]


def author_model(assets, device):
    config = yaml.safe_load((AUTHOR/'example/OpenCSS/configs/decode_960.yaml').read_text())
    m = config['model_config']
    source = module('libricss_author_lstm', 'models/lstm.py')
    model = source.NnetAM(source.LSTMStack(m['feat_dim'], m['hidden_size'], m['num_layers'],
        m['dropout'], True), m['hidden_size']*2, m['label_size'])
    state = torch.load(assets/'model.mmi.tar', map_location='cpu', weights_only=True)['model']
    if all(k.startswith('module.') for k in state):
        state = {k[7:]:v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    prior = kaldiio.load_mat(str(assets/'tri6b/final.occs')).reshape(-1)
    if len(prior) != m['label_size'] or np.any(prior <= 0):
        raise ValueError('Original acoustic prior mismatch')
    return model.to(device).eval(), torch.from_numpy(np.log(prior/prior.sum())), config


def pipeline(commands, log_path, output=None):
    """No shell expansion. Check every process, including upstream failures."""
    processes = []
    with Path(log_path).open('wb') as log:
        sink = Path(output).open('wb') if output else subprocess.DEVNULL
        try:
            for i, command in enumerate(commands):
                previous = processes[-1].stdout if processes else None
                proc = subprocess.Popen(command, stdin=previous,
                    stdout=sink if i == len(commands)-1 else subprocess.PIPE, stderr=log)
                if previous is not None:
                    previous.close()
                processes.append(proc)
            codes = [proc.wait() for proc in processes]
        finally:
            if output:
                sink.close()
        if any(codes):
            raise RuntimeError(f'Kaldi pipeline failed {codes}; see {log_path}')


def decode(inputs, assets, output, device='cpu', seed=2026, provider=raw_provider):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    assets = Path(assets)
    begin = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    dataset = Features(inputs, provider)
    loader_module = module('libricss_author_loader', 'data/dataloader.py')
    loader = loader_module.SeqDataloader(dataset, batch_size=20, test_only=True,
        global_mvn=True, transform=None)
    model, log_prior, config = author_model(assets, device)
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    command = [str(KALDI/'latgen-faster-mapped-parallel'), '--num-threads=12',
        '--min-active=200', '--max-active=7000', '--max-mem=50000000', '--beam=15',
        '--lattice-beam=8', '--acoustic-scale=0.1', '--allow-partial=true',
        '--word-symbol-table='+str(assets/'tri6b/graph_tgsmall/words.txt'),
        str(assets/'tri6b/final.mdl'), str(assets/'tri6b/graph_tgsmall/HCLG.fst'),
        'ark:-', 'ark:'+str(output/'lat.ark')]
    batches = []
    with (output/'decode.log').open('wb') as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=log)
        try:
            with torch.inference_mode():
                for i, batch in enumerate(loader):
                    started = time.perf_counter()
                    prediction = model(batch['x'].to(device, dtype=torch.float32)).cpu()
                    records = []
                    for j, frames in enumerate(batch['num_frs']):
                        key = batch['utt_ids'][j][0]
                        # Author uses raw logits minus priors, without log-softmax.
                        matrix = (prediction[j, :frames]-log_prior).contiguous().numpy()
                        if not np.isfinite(matrix).all():
                            raise FloatingPointError('Nonfinite acoustic output')
                        kaldiio.save_ark(process.stdin, {key:matrix})
                        records.append(dict(decode_id=key, shape=list(matrix.shape),
                            loglikes_sha256=hashlib.sha256(matrix.tobytes()).hexdigest()))
                    process.stdin.flush()
                    row = dict(batch=i, padded_frames=batch['x'].shape[1], records=records,
                        seconds=time.perf_counter()-started)
                    batches.append(row)
                    with (output/'batches.jsonl').open('a') as stream:
                        stream.write(json.dumps(row)+'\n')
                    print(json.dumps(dict(asr_batch=i+1, total_batches=len(loader))), flush=True)
            process.stdin.close()
            if process.wait():
                raise RuntimeError('Original Kaldi decoder failed; inspect decode.log')
        except BaseException:
            process.stdin.close()
            process.terminate()
            process.wait()
            raise
    acoustic_seconds = time.perf_counter()-begin
    commands = [[str(KALDI/'fstproject'), '--project_type=output', str(assets/'lang_test_tgsmall/G.fst'), str(output/'G.projected.fst')]]
    pipeline(commands, output/'project.log')
    pipeline([[str(KALDI/'lattice-lmrescore'), '--lm-scale=-1.0', 'ark:'+str(output/'lat.ark'),
        str(output/'G.projected.fst'), 'ark:-'],
        [str(KALDI/'lattice-lmrescore-const-arpa'), '--lm-scale=1.0', 'ark:-',
        str(assets/'lang_test_fglarge/G.carpa'), 'ark:'+str(output/'rescored.ark')]], output/'rescore.log')
    symbols = {int(line.rsplit(' ', 1)[1]):line.rsplit(' ', 1)[0]
        for line in (assets/'lang_test_fglarge/words.txt').read_text().splitlines()}
    hypotheses = []
    for lmwt, wip in GRID:
        path = output/f'transcript_{lmwt}_{wip:.1f}.txt'
        pipeline([[str(KALDI/'lattice-scale'), f'--inv-acoustic-scale={lmwt}', 'ark:'+str(output/'rescored.ark'), 'ark:-'],
            [str(KALDI/'lattice-add-penalty'), f'--word-ins-penalty={wip}', 'ark:-', 'ark:-'],
            [str(KALDI/'lattice-best-path'), '--word-symbol-table='+str(assets/'lang_test_fglarge/words.txt'),
                'ark:-', 'ark,t:'+str(path)]], output/f'score_{lmwt}_{wip:.1f}.log')
        current = {}
        for line in path.read_text().splitlines():
            fields = line.split()
            current[fields[0]] = [symbols[int(t)] for t in fields[1:] if symbols[int(t)] != '<UNK>']
        if set(current) != {r['decode_id'] for r in inputs}:
            raise RuntimeError('Missing or duplicate decoded utterances')
        hypotheses.append(dict(lmwt=lmwt, word_insertion_penalty=wip, hypotheses=current))
    write_jsonl(output/'hypotheses.jsonl', hypotheses)
    asset_names = ['model.mmi.tar', 'tri6b/final.occs', 'tri6b/final.mdl',
        'tri6b/graph_tgsmall/HCLG.fst', 'tri6b/graph_tgsmall/words.txt',
        'lang_test_tgsmall/G.fst', 'lang_test_fglarge/G.carpa', 'lang_test_fglarge/words.txt']
    source_names = ['feature/feature.py', 'feature/mel80_window.txt', 'models/lstm.py',
        'data/dataloader.py', 'decode.py', 'example/OpenCSS/configs/decode_960.yaml']
    binaries = ['latgen-faster-mapped-parallel', 'fstproject', 'lattice-lmrescore',
        'lattice-lmrescore-const-arpa', 'lattice-scale', 'lattice-add-penalty', 'lattice-best-path']
    result = dict(status='completed_original_libricss_ASR', input_streams=len(inputs),
        seed=seed, batch_size=20, device=device, parameters=sum(p.numel() for p in model.parameters()),
        source_commit=subprocess.check_output(['git', '-C', str(AUTHOR), 'rev-parse', 'HEAD'], text=True).strip(),
        source_hashes={str(AUTHOR/p):digest(AUTHOR/p) for p in source_names},
        worker_sha256=digest(__file__), assets={str(assets/p):digest(assets/p) for p in asset_names},
        binaries={str(KALDI/p):digest(KALDI/p) for p in binaries}, configuration=config,
        predictions_sha256=digest(output/'hypotheses.jsonl'), acoustic_decode_seconds=acoustic_seconds,
        end_to_end_seconds=time.perf_counter()-begin,
        peak_torch_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
        runtime_scope='Features, AM loading/inference, decoder, all33 LM/WIP scores, serialization and provenance; CPU peak/FLOPs unmeasured',
        adaptations=['PyKaldi IO replaced by binary-compatible kaldiio and native Kaldi executables',
            'module-local np.int alias; fstproject --project_type=output replaces removed --project_output=true',
            'explicit seed and manifest ordering; original random batch ordering has no published seed',
            'current PyTorch/NumPy/Kaldi versions; no old-container numerical equivalence claim',
            'CPU execution allowed; original script forces CUDA'],
        oracle_boundary_evaluation=True, full_seven_baselines_complete=False)
    (output/'provenance.json').write_text(json.dumps(result, indent=2)+'\n')
    return hypotheses, result


def score_grid(rows, hypotheses, streams):
    scored = []
    cumulative_errors = cumulative_words = 0
    for setting in hypotheses:
        utterances = []
        for row in rows:
            keys = [row['utterance_id']+f'_{i}' for i in range(streams)] if streams > 1 else [row['utterance_id']]
            candidates = [setting['hypotheses'][key] for key in keys]
            errors = [word_error(row['reference'], candidate) for candidate in candidates]
            chosen = int(np.argmin(errors))
            utterances.append(dict(utterance_id=row['utterance_id'], reference=row['reference'],
                hypothesis=candidates[chosen], stream_errors=errors, oracle_stream=chosen if streams > 1 else None,
                word_errors=errors[chosen], reference_words=len(row['reference'])))
        errors = sum(r['word_errors'] for r in utterances)
        words = sum(r['reference_words'] for r in utterances)
        cumulative_errors += errors
        cumulative_words += words
        scored.append(dict(lmwt=setting['lmwt'], word_insertion_penalty=setting['word_insertion_penalty'],
            word_errors=errors, reference_words=words, WER=errors/words, utterances=utterances,
            author_cumulative_selection_score=cumulative_errors/cumulative_words))
    return scored


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets', default='/dev/shm/multispeaker_libricss_asr/AM')
    p.add_argument('--output', required=True)
    p.add_argument('--limit', type=int, help='Smoke only; never usable for training validation')
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    rows = original_inputs('dev', a.limit)
    inputs = [dict(r, decode_id=r['utterance_id'], channel=0) for r in rows]
    write_jsonl(out/'inputs.jsonl', inputs)
    hypotheses, provenance = decode(inputs, a.assets, out/'asr', a.device)
    scored = score_grid(rows, hypotheses, streams=1)
    write_jsonl(out/'scores.jsonl', scored)
    best = min(scored, key=lambda r:r['WER'])
    compatibility = min(scored, key=lambda r:r['author_cumulative_selection_score'])
    summary = dict(status='completed_raw_channel0_original_ASR_dev', dataset='libricss', split='dev',
        utterances=len(rows), complete_session0=a.limit is None,
        corrected_dev_min={k:best[k] for k in ['WER','word_errors','reference_words','lmwt','word_insertion_penalty']},
        author_cumulative_ordered_grid={k:compatibility[k] for k in ['WER','word_errors','reference_words','lmwt','word_insertion_penalty']},
        selection_issue='Author get_wer.py pick_setup fails to reset E/R per setting; cumulative score depends on filesystem glob order. Both explicit ordered-grid cumulative and independent dev minimum retained.',
        asr_provenance=provenance, original_paper_reproduction=False)
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ['status','utterances','corrected_dev_min']}), flush=True)


if __name__ == '__main__':
    main()
