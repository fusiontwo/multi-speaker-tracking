"""Compare each published LibriSpeechMix arrangement to the DiCoW ASR and diarizer inputs."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import tempfile

from lhotse import CutSet
import numpy as np
import soundfile as sf


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('speakers', type=int, choices=(1, 2, 3))
parser.add_argument('--pilot',action='store_true',help='Check the first waveform and its preserved source bytes.')
parser.add_argument('--check-clipping', action='store_true',
                    help='Inspect only the recordings with unequal ASR and diarizer samples in a completed audit.')
args = parser.parse_args()
if args.pilot and args.check_clipping:
    parser.error('--check-clipping uses the completed full waveform audit')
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
rows = {}
source_hashes = json.loads((base/'evidence/inputs/librispeech-test-clean.json').read_text())['files']
verified_sources = set()
with tempfile.TemporaryDirectory() as temp:
    for cut in (islice(cuts,1) if args.pilot else cuts):
        layout = published[cut.id]
        observation = observations[cut.id]
        files = [source/Path(w).with_suffix('.flac') for w in layout['wavs']]
        assert len(files) == len(layout['delays']) == args.speakers
        offsets = [round(t*16000) for t in layout['delays']]
        signals = []
        for speech_file in files:
            if speech_file not in verified_sources:
                assert hashlib.sha256(speech_file.read_bytes()).hexdigest() == source_hashes[str(speech_file.relative_to(source.parent))]
                verified_sources.add(speech_file)
            signal, rate = sf.read(speech_file, dtype='float32')
            assert rate == 16000 and signal.ndim == 1
            signals.append(signal)
        reconstructed = np.zeros(max(o+len(s) for o,s in zip(offsets,signals)), dtype=np.float32)
        for offset, signal in zip(offsets, signals):
            reconstructed[offset:offset+len(signal)] += signal
        asr = cut.load_audio()[0]
        assert asr.shape == reconstructed.shape and cut.sampling_rate == 16000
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
if args.pilot:
    assert len(rows)==1
else:
    assert set(rows)==set(published)
report = dict(dataset=name, pilot=args.pilot, records=len(rows), verified_sources=len(verified_sources), frames=sum(r['frames'] for r in rows.values()),
              different_source_samples=sum(r['different_source_samples'] for r in rows.values()),
              different_mask_samples=sum(r['different_mask_samples'] for r in rows.values()),
              max_source_difference=max(r['max_source_difference'] for r in rows.values()),
              max_mask_difference=max(r['max_mask_difference'] for r in rows.values()),
              layout_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
              reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
              raw_run_sha256=hashlib.sha256((folder/'recordings.json').read_bytes()).hexdigest(), rows=rows)
report_path.write_text(json.dumps(report, indent=2)+'\n')
print({k:v for k,v in report.items() if k!='rows'},flush=True)
