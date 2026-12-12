"""Compare each published LibriSpeechMix arrangement to the DiCoW ASR and diarizer inputs."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import tempfile

from lhotse import CutSet
from lhotse.cut import PaddingCut
from lhotse.utils import compute_num_samples
import numpy as np
import soundfile as sf


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('speakers', type=int, choices=(1, 2, 3))
subset = parser.add_mutually_exclusive_group()
subset.add_argument('--pilot',action='store_true',help='Check the first waveform and its preserved source bytes.')
subset.add_argument('--recording', help='Check one specific waveform before running the full split.')
subset.add_argument('--check-clipping', action='store_true',
                    help='Inspect only the recordings with unequal ASR and diarizer samples in a completed audit.')
args = parser.parse_args()
name = f'test-clean-{args.speakers}mix'
metadata = root/'data/dicow-mixture-metadata/librispeechmix/list'/(name+'.jsonl')
reference = root/'data/manifests/librispeechmix'/('librispeechmix_cutset_'+name+'.jsonl.gz')
folder = root/'outputs'/f'dicow-masks-lsmix-{args.speakers}'
source = root/'data/libri-verified/LibriSpeech'
arrangements = [json.loads(line) for line in metadata.read_text().splitlines()]
published = {Path(row['id']).name: row for row in arrangements}
observations = {row['cut_id']: row for row in json.loads((folder/'recordings.json').read_text())}
cuts = CutSet.from_file(reference)
assert len(cuts) == len(arrangements) == len(published) == len(observations) == 2620
assert set(published) == set(observations)
report_path = base/'evidence/inputs'/f'dicow-lsmix-{args.speakers}-waveforms.json'
if args.pilot:
    report_path = report_path.with_stem(report_path.stem+'-pilot')
if args.recording:
    assert args.recording in published
    report_path = report_path.with_stem(report_path.stem+'-'+args.recording)
if args.check_clipping:
    previous = json.loads(report_path.read_text())
    assert previous['reference_sha256'] == hashlib.sha256(reference.read_bytes()).hexdigest()
    assert previous['raw_run_sha256'] == hashlib.sha256((folder/'recordings.json').read_bytes()).hexdigest()
    assert set(previous['rows']) == set(published)
    changed = {uid for uid, item in previous['rows'].items() if item['different_mask_samples']}
    clipping = {}
    with tempfile.TemporaryDirectory() as temp:
        for cut in cuts:
            if cut.id not in changed:
                continue
            asr = cut.load_audio()[0]
            assert hashlib.sha256(asr.astype('<f4', copy=False).tobytes()).hexdigest() == previous['rows'][cut.id]['asr_float32_sha256']
            wav = Path(temp)/'mixed.wav'
            cut.save_audio(wav)
            assert hashlib.sha256(wav.read_bytes()).hexdigest() == observations[cut.id]['input_sha256']
            actual, rate = sf.read(wav, dtype='float32')
            assert rate == 16000 and sf.info(wav).subtype == 'PCM_16'
            clipped = np.clip(asr, -1.0, 32767/32768)
            clipping[cut.id] = dict(below=int(np.count_nonzero(asr < -1)),
                                    above=int(np.count_nonzero(asr > 32767/32768)),
                                    different_after_clipping=int(np.count_nonzero(clipped != actual)))
    assert set(clipping) == changed
    check = dict(records_checked=len(clipping), total_records=previous['records'],
                 different_samples=previous['different_mask_samples'],
                 after_clipping=sum(r['different_after_clipping'] for r in clipping.values()),
                 lower_saturated_samples=sum(r['below'] for r in clipping.values()),
                 upper_saturated_samples=sum(r['above'] for r in clipping.values()),
                 waveform_audit_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(), rows=clipping)
    report_path.with_name(f'dicow-lsmix-{args.speakers}-clipping.json').write_text(json.dumps(check,indent=2)+'\n')
    print({k:v for k,v in check.items() if k!='rows'},flush=True)
    raise SystemExit(0)
def mix_sources(signals, offsets):
    length = max(offset + len(signal) for offset, signal in zip(offsets, signals, strict=True))
    mixed = np.zeros(length, dtype=np.float32)
    for offset, signal in zip(offsets, signals):
        mixed[offset:offset + len(signal)] += signal
    return mixed


rows = {}
offset_changes = {}
source_hashes = json.loads((base/'evidence/inputs/librispeech-test-clean.json').read_text())['files']
verified_sources = set()
with tempfile.TemporaryDirectory() as temp:
    for cut in (islice(cuts,1) if args.pilot else cuts):
        if args.recording and cut.id != args.recording:
            continue
        layout = published[cut.id]
        observation = observations[cut.id]
        files = [source/Path(w).with_suffix('.flac') for w in layout['wavs']]
        assert len(files) == len(layout['delays']) == args.speakers
        direct_offsets = [compute_num_samples(t, 16000) for t in layout['delays']]
        # The pinned Lhotse pad() stores the left padding at eight decimal places.
        # AudioMixer converts the stored track offset to samples using ROUND_HALF_UP.
        if args.speakers > 1:
            source_tracks = {track.cut.recording.id: track.offset for track in cut.tracks
                             if not isinstance(track.cut, PaddingCut)}
        else:
            source_tracks = {cut.recording.id: 0.0}
        track_delays = [source_tracks[f.stem] for f in files]
        assert len(source_tracks) == args.speakers
        assert all(abs(raw - stored) <= 5.1e-9 for raw, stored in zip(layout['delays'], track_delays))
        offsets = [compute_num_samples(t, 16000) for t in track_delays]
        signals = []
        for speech_file in files:
            if speech_file not in verified_sources:
                assert hashlib.sha256(speech_file.read_bytes()).hexdigest() == source_hashes[str(speech_file.relative_to(source.parent))]
                verified_sources.add(speech_file)
            signal, rate = sf.read(speech_file, dtype='float32')
            assert rate == 16000 and signal.ndim == 1
            signals.append(signal)
        reconstructed = mix_sources(signals, offsets)
        asr = cut.load_audio()[0]
        assert asr.shape == reconstructed.shape and cut.sampling_rate == 16000
        if offsets != direct_offsets:
            direct = mix_sources(signals, direct_offsets)
            common = min(len(asr), len(direct))
            offset_changes[cut.id] = dict(delays_seconds=layout['delays'], release_seconds=track_delays,
                                           direct_samples=direct_offsets, release_samples=offsets,
                                           direct_frames=len(direct), release_frames=len(asr),
                                           unequal_common_samples=int(np.count_nonzero(asr[:common] != direct[:common])))
        if args.speakers == 1:
            audio_path = Path(cut.recording.sources[0].source)
        else:
            audio_path = Path(temp)/'mixed.wav'
            cut.save_audio(audio_path)
        with audio_path.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest() == observation['input_sha256']
        mask, rate = sf.read(audio_path, dtype='float32')
        assert rate == 16000 and mask.shape == asr.shape and cut.id not in rows
        rows[cut.id] = dict(frames=len(asr), input_sha256=observation['input_sha256'],
                            asr_float32_sha256=hashlib.sha256(asr.astype('<f4',copy=False).tobytes()).hexdigest(),
                            different_source_samples=int(np.count_nonzero(asr!=reconstructed)),
                            max_source_difference=float(np.abs(asr-reconstructed).max()),
                            different_mask_samples=int(np.count_nonzero(asr!=mask)),
                            max_mask_difference=float(np.abs(asr-mask).max()))
        if len(rows)%500 == 0:
            print(len(rows), flush=True)
if args.pilot or args.recording:
    assert len(rows)==1
else:
    assert set(rows)==set(published)
report = dict(dataset=name, pilot=bool(args.pilot or args.recording), records=len(rows), verified_sources=len(verified_sources),
              offset_changes=offset_changes, frames=sum(r['frames'] for r in rows.values()),
              different_source_samples=sum(r['different_source_samples'] for r in rows.values()),
              different_mask_samples=sum(r['different_mask_samples'] for r in rows.values()),
              max_source_difference=max(r['max_source_difference'] for r in rows.values()),
              max_mask_difference=max(r['max_mask_difference'] for r in rows.values()),
              layout_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
              reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
              raw_run_sha256=hashlib.sha256((folder/'recordings.json').read_bytes()).hexdigest(), rows=rows)
report_path.write_text(json.dumps(report, indent=2)+'\n')
print({k:v for k,v in report.items() if k!='rows'},flush=True)
