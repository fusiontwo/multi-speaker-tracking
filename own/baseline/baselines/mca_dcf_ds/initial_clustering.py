"""The cited ESPnet LibriCSS SC initializer, using its original x-vector model.

Runs vendored upstream VAD, cosine scoring, NME clustering and RTTM conversion.
Input is audio-only JSON; annotations and a speaker-count argument are absent.
This is a predecessor component, not the trained MCA-DCF-DS system.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

from evaluation.io import digest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'vendor/espnet_libricss'
UTILS = ROOT / 'vendor/nsd_ms2s/utils/data'
MODEL = ROOT / 'checkpoints/espnet_libricss_xvector/0012_diarization_v1/exp/xvector_nnet_1a'


def frame_range(start, end, frames, shift):
    """Kaldi subsegment_data_dir.sh awk rounding + fix_subsegment_feats.pl."""
    first, last = int(start / shift + 0.5), int(end / shift - 0.5)
    if first >= frames:
        return None
    return first, min(last, frames - 1)


def run_recording(item, output):
    # Reject an input that accidentally brings references into inference.
    allowed = {'dataset', 'session', 'recording', 'audio_path', 'channel', 'sample_rate', 'duration'}
    if set(item) != allowed:
        raise ValueError(f'Audio-only input fields required: {sorted(allowed)}')
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONHASHSEED='2026')
    bins = ROOT / '.kaldi/bin'
    commands = []

    def run(argv, stdout=None):
        argv = [str(x) for x in argv]
        started = time.perf_counter()
        with (out / f'{len(commands):02d}_{Path(argv[0]).name}.log').open('w') as log:
            if stdout is None:
                result = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
            else:
                with Path(stdout).open('w') as target:
                    result = subprocess.run(argv, env=env, stdout=target, stderr=log)
        commands.append(dict(argv=argv, seconds=time.perf_counter()-started,
                             returncode=result.returncode, stdout_path=str(stdout) if stdout else None))
        (out / 'commands.json').write_text(json.dumps(commands, indent=2))
        if result.returncode:
            raise RuntimeError(f'Command failed; inspect {out}')

    info = sf.info(item['audio_path'])
    if info.samplerate != 16000 or item['sample_rate'] != 16000 or info.subtype != 'PCM_16':
        raise ValueError('Original 16 kHz PCM16 source required; no implicit resampling/quantization')
    if not 0 <= item['channel'] < info.channels:
        raise ValueError('Invalid physical channel')
    if abs(info.duration - item['duration']) > 1 / info.samplerate:
        raise ValueError('Audio duration differs from frozen input')
    pcm, sr = sf.read(item['audio_path'], dtype='int16', always_2d=True)
    channel = pcm[:, item['channel']]
    sf.write(out / 'input.wav', channel, sr, subtype='PCM_16')
    assert np.array_equal(sf.read(out / 'input.wav', dtype='int16')[0], channel)
    del pcm, channel
    (out / 'input.json').write_text(json.dumps(item, indent=2))
    data = out / 'data'
    data.mkdir()
    (data / 'wav.scp').write_text(f'recording {out}/input.wav\n')
    run([sys.executable, SOURCE / 'local/segmentation/apply_webrtcvad.py', '--mode', '0', data], data / 'segments')
    if not (data / 'segments').stat().st_size:
        raise ValueError('Original VAD returned no speech; x-vector clustering is undefined')
    run([bins / 'extract-segments', f'scp:{data}/wav.scp', data / 'segments', f'ark:{out}/wave_segments.ark'])
    run([bins / 'compute-mfcc-feats', f'--config={SOURCE}/conf/mfcc_hires.conf',
         f'ark:{out}/wave_segments.ark', f'ark:{out}/mfcc_raw.ark'])
    run([bins / 'copy-feats', '--compress=true', f'ark:{out}/mfcc_raw.ark', f'ark:{out}/mfcc.ark'])
    run([bins / 'apply-cmvn-sliding', '--norm-vars=false', '--center=true', '--cmn-window=300',
         f'ark:{out}/mfcc.ark', f'ark:{out}/cmn_raw.ark'])
    run([bins / 'copy-feats', '--compress=true', f'--write-num-frames=ark,t:{out}/utt2num_frames',
         f'ark:{out}/cmn_raw.ark', f'ark,scp:{out}/cmn.ark,{out}/cmn.scp'])
    run([sys.executable, UTILS / 'get_uniform_subsegments.py', '--max-segment-duration=1.5',
         '--overlap-duration=0.75', '--max-remaining-duration=0.5', '--constant-duration=True',
         data / 'segments'], out / 'subsegments')
    segments = {r[0]: (r[1], float(r[2]), float(r[3])) for r in
                (line.split() for line in (data / 'segments').read_text().splitlines())}
    lengths = {k: int(n) for k, n in (line.split() for line in (out / 'utt2num_frames').read_text().splitlines())}
    locations = dict(line.split(maxsplit=1) for line in (out / 'cmn.scp').read_text().splitlines())
    # prepare_feats.sh does not copy frame_shift. get_frame_shift.sh estimates it
    # from the first ten sorted utterances and rounds near-10-ms shifts downward.
    first = sorted(segments)[:10]
    shift = sum(segments[k][2]-segments[k][1] for k in first) / sum(lengths[k] for k in first)
    if .01 < shift < .0102:
        shift = .01
    shift = float(f'{shift:.6g}')  # awk default output precision
    scp, absolute, removed = [], [], []
    for line in (out / 'subsegments').read_text().splitlines():
        key, parent, a, b = line.split()
        a, b = float(a), float(b)
        interval = frame_range(a, b, lengths[parent], shift)
        if interval is None:
            removed.append(key)
            continue
        scp.append(f'{key} {locations[parent]}[{interval[0]}:{interval[1]}]\n')
        reco, start, _ = segments[parent]
        absolute.append(f'{key} {reco} {start+a:.6g} {start+b:.6g}\n')
    if len(scp) <= 20:
        raise ValueError('Original NME pmax=20 requires >20 embeddings; no silent fallback')
    (out / 'subfeats.scp').write_text(''.join(sorted(scp)))
    (out / 'absolute_segments').write_text(''.join(sorted(absolute)))
    ids = [line.split()[0] for line in sorted(scp)]
    (out / 'reco2utt').write_text('recording ' + ' '.join(ids) + '\n')
    run([bins / 'nnet3-copy', f'--nnet-config={MODEL}/extract.config', MODEL / 'final.raw', out / 'extract.raw'])
    run([bins / 'nnet3-xvector-compute', '--use-gpu=no',
         f'--min-chunk-size={(MODEL / "min_chunk_size").read_text().strip()}',
         f'--chunk-size={(MODEL / "max_chunk_size").read_text().strip()}',
         out / 'extract.raw', f'scp:{out}/subfeats.scp', f'ark,scp:{out}/xvector.ark,{out}/xvector.scp'])
    run([sys.executable, SOURCE / 'diarization/calc_cossim_scores.py', out / 'reco2utt',
         f'scp:{out}/xvector.scp', f'ark:{out}/scores.ark'])
    run([sys.executable, SOURCE / 'diarization/spec_clust.py', f'ark:{out}/scores.ark',
         out / 'reco2utt', out / 'labels'])
    run([sys.executable, SOURCE / 'diarization/make_rttm.py', '--rttm-channel', '1',
         out / 'absolute_segments', out / 'labels', out / 'prediction.rttm'])
    prediction = []
    for line in (out / 'prediction.rttm').read_text().splitlines():
        r = line.split()
        prediction.append(dict(speaker=r[7], start=float(r[3]), end=float(r[3])+float(r[4])))
    checkpoint = digest(MODEL / 'final.raw')
    metadata = dict(status='completed', scope='cited_DCF_SC_initializer_not_full_MCA',
                    conditioning='estimated', input=item, checkpoint_sha256=checkpoint,
                    source_manifest_sha256=digest(SOURCE / 'source_manifest.json'),
                    adapter_sha256=digest(__file__), frame_shift_seconds=shift,
                    removed_subsegments=removed, vad_segments=len(segments), xvectors=len(ids),
                    estimated_speakers=len({x['speaker'] for x in prediction}),
                    seconds=time.perf_counter()-begin, physical_channels=[item['channel']],
                    source_audio_sha256=digest(item['audio_path']),
                    seed=2026, sklearn_random_state=0, kaldi_srand='native executable default',
                    versions={m: importlib.metadata.version(m) for m in
                              ['numpy', 'scipy', 'scikit-learn', 'kaldiio', 'webrtcvad', 'soundfile']},
                    helper_hashes={str(p.relative_to(ROOT)): digest(p) for p in
                                   [UTILS/'get_uniform_subsegments.py', UTILS/'subsegment_data_dir.sh',
                                    UTILS/'get_frame_shift.sh', UTILS/'fix_subsegment_feats.pl']},
                    limitations=['CPU implementation/version differs from historical execution environment',
                                 'GT-free single-channel predecessor initializer; no MCA trained separator/RTM',
                                 'MFCC dither follows native executable default; no modified feature recipe',
                                 'No GPU cost or FLOPs claimed; timing includes native process startup and derived cache IO'])
    metadata['rtf'] = metadata['seconds']/item['duration']
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    provenance = dict(algorithm='ESPnet LibriCSS x-vector + NME spectral clustering',
                      metadata_path=str(out / 'metadata.json'), checkpoint_sha256=checkpoint)
    identity = {k:item[k] for k in ('dataset','session','recording')}
    (out / 'prior.json').write_text(json.dumps(dict(**identity, conditioning='estimated',
                                                  provenance=provenance, segments=prediction), indent=2))
    result = dict(**identity, baseline='espnet_libricss_SC_initializer', status='completed',
                  run_id=str(out.relative_to(ROOT)), conditioning='estimated',
                  checkpoint_sha256=checkpoint, experiment_profile='original_recipe_predecessor_component',
                  cost_scope='CPU inference including process startup and cache IO', segments=prediction)
    (out / 'prediction.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k:metadata[k] for k in ('status','estimated_speakers','vad_segments','xvectors','seconds','rtf')}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Frozen audio-only JSON list; no references')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.input).read_text())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'input_plan.json').write_text(json.dumps(plan, indent=2))
    with (out / 'predictions.jsonl').open('w') as stream:
        for index,item in enumerate(plan):
            result = run_recording(item, out / f'{index:03d}')
            stream.write(json.dumps(result)+'\n')
            stream.flush()


if __name__ == '__main__':
    main()
