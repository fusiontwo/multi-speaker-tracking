"""Check the LS-EEND scorer's handling of simultaneous turns with identical boundaries."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import hyperpyyaml
from pyannote.metrics.diarization import DiarizationErrorRate

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
repo = root / 'src/lseend'
source = repo / 'LS-EEND'
sys.path.insert(0, str(source))
from metrics import gen_ref as released_scorer

parser = argparse.ArgumentParser()
parser.add_argument('raw_run', type=Path)
parser.add_argument('kaldi_dir', type=Path, help='Same waveform and annotations with readable wav.scp paths')
parser.add_argument('output', type=Path)
parser.add_argument('--pilot', metavar='RECORDING')
args = parser.parse_args()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def collisions(annotation):
    tracks = Counter((int(segment.start), int(segment.end)) for segment, _ in annotation.itertracks())
    return dict(intervals=sum(n > 1 for n in tracks.values()),
                extra_speaker_frames=sum((n - 1) * (end - start) for (start, end), n in tracks.items()))


with TemporaryDirectory() as tempname:
    temp = Path(tempname)
    cloned = temp / 'LS-EEND/metrics.py'
    cloned.parent.mkdir()
    original = subprocess.check_output(['git', '-C', repo, 'show', 'HEAD:LS-EEND/metrics.py'])
    assert original == (source / 'metrics.py').read_bytes()
    cloned.write_bytes(original)
    patch = base / 'patches/lseend-overlap-tracks.patch'
    subprocess.run(['git', 'apply', '-p1', str(patch)], cwd=temp, check=True)
    spec = importlib.util.spec_from_file_location('lseend_metrics_with_tracks', cloned)
    corrected = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(corrected)

    data = temp / 'kaldi'
    data.mkdir()
    for name in ('segments', 'utt2spk', 'reco2dur'):
        assert digest(args.raw_run / name) == digest(args.kaldi_dir / name)
        shutil.copyfile(args.kaldi_dir / name, data / name)
    rows = (args.kaldi_dir / 'wav.scp').read_text().splitlines()
    if args.pilot:
        rows = [row for row in rows if row.split()[0] == args.pilot]
        assert len(rows) == 1
    uids = [row.split()[0] for row in rows]
    assert len(uids) == len(set(uids)) and all((args.raw_run / (uid + '.h5')).is_file() for uid in uids)
    (data / 'wav.scp').write_text('\n'.join(rows) + '\n')
    config_path = source / 'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
    with config_path.open() as stream:
        cfg = hyperpyyaml.load_hyperpyyaml(stream)
    cfg['data']['val_data_dir'] = str(data)

    metric = DiarizationErrorRate(collar=0, skip_overlap=False)
    details = []
    def measure(reference, hypothesis, **kwargs):
        result = metric(reference, hypothesis, **kwargs)
        details.append(dict(reference=collisions(reference), hypothesis=collisions(hypothesis)))
        return result
    corrected.gen_ref(cfg, str(args.raw_run.resolve()), measure, threshold=0.5, median=1)
    assert len(details) == len(uids)
    if args.pilot:
        prior = DiarizationErrorRate(collar=0, skip_overlap=False)
        released_scorer(cfg, str(args.raw_run.resolve()), prior, threshold=0.5, median=1)
        before = 100 * float(abs(prior))
        assert any(d['hypothesis']['intervals'] or d['reference']['intervals'] for d in details)
    else:
        before = json.loads((args.raw_run / 'score.json').read_text())['DER_percent']
    report = dict(raw_run=args.raw_run.resolve().name, wave_index_sha256=digest(args.kaldi_dir / 'wav.scp'),
                  config_sha256=digest(config_path), source_sha256=digest(source / 'metrics.py'),
                  patch_sha256=digest(patch), patched_sha256=digest(cloned), released_DER=before,
                  corrected_DER=100 * float(abs(metric)), components={k: float(v) for k, v in metric.accumulated_.items()},
                  rows=[dict(uid=uid, posterior_sha256=digest(args.raw_run / (uid + '.h5')), **detail)
                        for uid, detail in zip(uids, details)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(report, indent=2) + '\n'
    with args.output.open('x') as stream:
        stream.write(encoded)
    print(before, report['corrected_DER'])
