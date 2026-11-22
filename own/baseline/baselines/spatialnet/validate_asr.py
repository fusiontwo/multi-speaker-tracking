"""Real original LibriCSS session0 ASR callback for supervised epoch selection."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from evaluation.io import digest, write_jsonl
from evaluation.libricss_original_asr import original_inputs, decode, score_grid
from .system import load_trained
from .continuous import stitch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True, help='Fresh result JSON expected by training driver')
    p.add_argument('--assets', default='/dev/shm/multispeaker_libricss_asr/AM')
    p.add_argument('--device', default='cuda')
    p.add_argument('--asr-device', default='cpu')
    p.add_argument('--selection-policy', required=True, choices=['corrected_dev_min','author_cumulative_ordered_grid'])
    p.add_argument('--diagnostic-contract', action='store_true')
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    if (a.limit is not None) != a.diagnostic_contract:
        raise ValueError('Contract diagnostics require explicit subset; training validation forbids subsets')
    result_path = Path(a.output)
    if result_path.exists():
        raise FileExistsError(result_path)
    out = result_path.with_suffix('')
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    checkpoint_hash = digest(a.checkpoint)
    model, saved = load_trained(a.checkpoint, a.device, allow_contract=a.diagnostic_contract)
    model.eval()
    torch.set_num_threads(4)
    rows = original_inputs('dev', a.limit)
    inputs = []
    separation = []
    waves = out/'waveforms'
    waves.mkdir()
    if a.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    for i, row in enumerate(rows):
        wave, rate = sf.read(row['path'], dtype='float32', always_2d=True)
        begin = time.perf_counter()
        with torch.inference_mode():
            estimate, chunks = stitch(torch.from_numpy(wave.T).to(a.device), model, sample_rate=rate)
        if estimate.shape != (2, len(wave)):
            raise ValueError('Two complete output streams required')
        for stream in range(2):
            path = waves/f'{i:04d}_{stream}.wav'
            # No gain normalization or oracle reference selection at inference.
            sf.write(path, estimate[stream].numpy(), rate, subtype='FLOAT')
            inputs.append(dict(row, decode_id=row['utterance_id']+f'_{stream}',
                path=str(path), channel=0, separated_sha256=digest(path)))
        separation.append(dict(utterance_id=row['utterance_id'], source_sha256=row['audio_sha256'],
            samples=len(wave), seconds=time.perf_counter()-begin, chunks=chunks))
        if (i+1) % 20 == 0:
            print(json.dumps(dict(separated=i+1, total=len(rows))), flush=True)
    peak = torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None
    del model
    if a.device.startswith('cuda'):
        torch.cuda.empty_cache()
    write_jsonl(out/'separation.jsonl', separation)
    write_jsonl(out/'inputs.jsonl', inputs)
    hypotheses, provenance = decode(inputs, a.assets, out/'asr', a.asr_device)
    scored = score_grid(rows, hypotheses, streams=2)
    write_jsonl(out/'scores.jsonl', scored)
    corrected = min(scored, key=lambda r:r['WER'])
    author = min(scored, key=lambda r:r['author_cumulative_selection_score'])
    chosen = corrected if a.selection_policy == 'corrected_dev_min' else author
    predictions = out/'selected_predictions.jsonl'
    write_jsonl(predictions, chosen['utterances'])
    result = dict(status='diagnostic_contract_only' if a.diagnostic_contract else 'completed_original_session0_ASR_validation',
        dataset='libricss', split='dev', parent_sessions=['session0'], complete_session0=not a.diagnostic_contract,
        checkpoint_sha256=checkpoint_hash, checkpoint_kind=saved['kind'],
        utterances=len(rows), word_errors=chosen['word_errors'], reference_words=chosen['reference_words'],
        WER=chosen['WER'], selection_policy=a.selection_policy,
        selection_parameters={k:chosen[k] for k in ['lmwt','word_insertion_penalty']},
        corrected_dev_min={k:corrected[k] for k in ['WER','lmwt','word_insertion_penalty']},
        author_cumulative_ordered_grid={k:author[k] for k in ['WER','lmwt','word_insertion_penalty']},
        asr_provenance=provenance, predictions_sha256=digest(predictions),
        separation_peak_torch_allocated_bytes=peak, runtime_seconds=time.perf_counter()-started,
        boundary_policy='Original release oracle utterance files; seven physical microphones in release order',
        stream_selection='Minimum reference-token edit distance of two streams, original evaluation-only oracle',
        output_encoding='Float32 WAV without gain normalization; exact original separation-output encoding unspecified',
        source_hashes={str(p):digest(p) for p in [Path(__file__),Path('baselines/spatialnet/continuous.py'),Path('baselines/spatialnet/system.py')]},
        original_paper_reproduction=False)
    result_path.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','utterances','WER','runtime_seconds']}), flush=True)


if __name__ == '__main__':
    main()
