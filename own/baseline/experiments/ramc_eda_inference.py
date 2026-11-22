"""Run the frozen EDA attractor on every publisher-verified RAMC test waveform."""
import gzip
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

import soundfile as sf
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.http_range_stream import RangeStream
from evaluation.io import digest
from experiments.ramc_test_repack import LFS, URL
from scripts.acquire_librispeech460_local import HashingReader
from scripts.serial_experiments import save

ROOT = Path('results/metrics/ramc_eda')
IDENTITY = Path('results/metrics/ramc_official_member_identity/complete.json')
CFG = Path('configs/beyond_der_eda_evaluation.json')
WEIGHT = Path('checkpoints/beyond_der_local_eda_baseline/averaged.pt')


def main():
    import fcntl
    ROOT.mkdir(exist_ok=True)
    lock = (ROOT / 'writer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    truth = json.loads(IDENTITY.read_text())['original_audio_sha256']
    model, frontend, checkpoint = load_checkpoint(WEIGHT, 'cpu')
    cfg = json.loads(CFG.read_text())
    if len(truth) != 43 or model.config.attractor != 'eda' or len(checkpoint['averaging']) != 10:
        raise ValueError('Expected the published test roster and the local ten-checkpoint EDA average')
    if any('ramc' in g.lower() for k in ('train_groups', 'dev_groups') for g in checkpoint['training_provenance'][k]):
        raise ValueError('Training or selection used RAMC')
    protocol = dict(model_sha256=digest(WEIGHT), config_sha256=digest(CFG), author_archive_sha256=digest(IDENTITY),
                    code_sha256=digest(__file__), transport=URL, torch=torch.__version__, seed=cfg['seed'],
                    matching='Verified source SHA256 for each original WAV before inference',
                    model_scope='Local 150-epoch EDA, one recording-seeded shuffle, frozen 0.5 activity and existence thresholds')
    pp = ROOT / 'protocol.json'
    if pp.exists() and json.loads(pp.read_text()) != protocol:
        raise ValueError('EDA registration changed')
    save(pp, protocol)
    torch.set_num_threads(2)
    torch.manual_seed(cfg['seed'])
    torch.backends.mha.set_fastpath_enabled(False)
    rows = {}
    with RangeStream(URL, connections=6, chunk_bytes=2*1024**2) as stream:
        reader = HashingReader(stream)
        with gzip.GzipFile(fileobj=reader) as gz:
            with tarfile.open(fileobj=gz, mode='r|', bufsize=512*1024) as archive:
                for member in archive:
                    name = Path(member.name)
                    if not member.isfile() or name.suffix.lower() != '.wav':
                        continue
                    sid = name.stem
                    if sid not in truth or sid in rows:
                        raise ValueError('Unexpected waveform in test archive')
                    body = archive.extractfile(member).read()
                    if len(body) != member.size or hashlib.sha256(body).hexdigest() != truth[sid]:
                        raise ValueError('Audio differs from the OpenSLR source')
                    op = ROOT / (sid+'.json')
                    if op.exists():
                        old = json.loads(op.read_text())
                        if old['protocol_sha256'] != digest(pp) or old['audio_sha256'] != truth[sid]:
                            raise ValueError('Saved prediction input changed')
                    else:
                        wave, rate = sf.read(io.BytesIO(body), dtype='float32', always_2d=True)
                        if rate != 16000:
                            raise ValueError('Unexpected RAMC sample rate')
                        seed = int.from_bytes(hashlib.sha256(f"{cfg['seed']}|ramc|{sid}".encode()).digest()[:8], 'little')
                        gen = torch.Generator().manual_seed(seed)
                        start = time.perf_counter()
                        feat = features(wave, rate, frontend)
                        ft = time.perf_counter()-start
                        start = time.perf_counter()
                        with torch.inference_mode():
                            output = model(feat[None], generator=gen)
                            count, segs = decode_segments(output, len(wave)/rate, frontend.frame_shift/1000,
                                cfg['thresholds']['activity'], cfg['thresholds']['existence'])
                        save(op, dict(session=sid, segments=segs, first_stop=count, audio_sha256=truth[sid],
                             protocol_sha256=digest(pp), seed=seed, frames=len(wave), sample_rate=rate, channels=wave.shape[1],
                             frontend_s=ft, model_s=time.perf_counter()-start, existence_logits=output['existence_logits'][0].tolist()))
                    rows[sid] = digest(op)
                    print(len(rows), sid, flush=True)
            while gz.read(1024**2):
                pass
        while reader.read(1024**2):
            pass
    if set(rows) != set(truth) or reader.bytes != 1774488582 or reader.sha.hexdigest() != LFS:
        raise ValueError('Incomplete archive or roster')
    save(ROOT/'complete.json', dict(receipts=rows, protocol_sha256=digest(pp), archive_sha256=LFS, bytes=reader.bytes))


if __name__ == '__main__':
    main()
