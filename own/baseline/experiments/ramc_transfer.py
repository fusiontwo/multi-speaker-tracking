"""Evaluate frozen TA models on the official 43-recording MagicData-RAMC test list."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time

import soundfile as sf
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.http_range_stream import RangeStream
from evaluation.io import digest
from scripts.acquire_librispeech460_local import HashingReader

OUT = Path('results/metrics/beyond_der_ramc')
URL = 'https://www.openslr.org/resources/123/MagicData-RAMC.tar.gz'
META = Path('docs/sources/original_assets_20261122')
PROFILES = ['baseline','hybrid_alpha1','hybrid_alpha2']


def save(path, obj):
    tmp = path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)


def predict(body, session, models):
    path = OUT/session/'predictions.json'
    wav_hash = hashlib.sha256(body).hexdigest()
    if path.exists():
        old = json.loads(path.read_text())
        if old['audio_sha256'] != wav_hash or old['protocol_sha256'] != digest(OUT/'protocol.json'):
            raise ValueError('Changed source audio or evaluation protocol')
        return
    wave, rate = sf.read(io.BytesIO(body),always_2d=True,dtype='float32')
    if rate != 16000:
        raise ValueError('Unexpected RAMC original sample rate')
    start = time.perf_counter()
    feat = features(wave,rate,models[PROFILES[0]][1])
    frontend_s = time.perf_counter()-start
    duration = len(wave)/rate
    output = {}
    for profile,(model,_,_) in models.items():
        start = time.perf_counter()
        with torch.inference_mode():
            pred = model(feat[None])
            count,segs = decode_segments(pred,duration)
        output[profile] = dict(first_stop=count,segments=segs,model_s=time.perf_counter()-start,
                               existence_logits=pred['existence_logits'][0].tolist())
    save(path,dict(session=session,audio_sha256=wav_hash,channels=wave.shape[1],frames=len(wave),
                   sample_rate=rate,frontend_s=frontend_s,profiles=output,protocol_sha256=digest(OUT/'protocol.json')))


def main():
    OUT.mkdir(exist_ok=True)
    test = META/'ramc_test.tsv'
    roster = {Path(s).stem for s in test.read_text().splitlines() if s}
    if len(roster) != 43:
        raise ValueError('Expected official 43 test conversations')
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    torch.backends.mha.set_fastpath_enabled(False)
    checkpoints = {k:Path(f'checkpoints/beyond_der_local_{k}/averaged.pt') for k in PROFILES}
    models = {k:load_checkpoint(p,'cpu') for k,p in checkpoints.items()}
    for _,_,ck in models.values():
        if len(ck['averaging']) != 10 or any('ramc' in g.lower() for k in ('train_groups','dev_groups') for g in ck['training_provenance'][k]):
            raise ValueError('Unexpected weight provenance')
    spec = dict(author_commit='3f945d23f3707fd2a7972f6730ebc5053d5f15bb',test_sha256=digest(test),
                author_conversion_sha256=digest(META/'ramc_author_prepare_magicdata_180h.py.txt'),
                audio_archive=URL,expected_size=15470673657,checkpoints={k:digest(v) for k,v in checkpoints.items()},
                runner_sha256=digest(__file__),seed=2026,device='CPU',torch=torch.__version__,
                coverage='All 43 official test-list IDs, full original PCM, downmix in the mono diarizer. Official two-decimal RTTM duration and all source rows, full waveform UEM, zero collar, overlap scored. Local 150-epoch TA weights frozen before transfer.')
    lock = OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text()) != spec:
        raise ValueError('Changing the frozen RAMC protocol requires a separate result directory')
    save(lock,spec)
    seen = {'WAV':set(),'TXT':set()}
    with RangeStream(URL,connections=4,chunk_bytes=4*1024**2) as source:
        if source.length != spec['expected_size']:
            raise ValueError('OpenSLR original object length changed')
        reader = HashingReader(source)
        with gzip.GzipFile(fileobj=reader) as uncompressed:
            with tarfile.open(fileobj=uncompressed,mode='r|',bufsize=512*1024) as tar:
                for member in tar:
                    part = Path(member.name)
                    if not member.isfile() or part.stem not in roster:
                        continue
                    kind = part.parent.name.upper()
                    if kind not in seen or part.suffix.lower() != '.'+kind.lower():
                        continue
                    sid = part.stem
                    if sid in seen[kind]:
                        raise ValueError(f'Duplicated member {member.name}')
                    seen[kind].add(sid)
                    folder = OUT/sid
                    folder.mkdir(exist_ok=True)
                    body = tar.extractfile(member).read()
                    if len(body) != member.size:
                        raise ValueError('Incomplete member')
                    if kind == 'TXT':
                        (folder/'reference.txt').write_bytes(body)
                    else:
                        predict(body,sid,models)
                    print(kind,len(seen[kind]),sid,flush=True)
            while uncompressed.read(512*1024):
                pass
        if seen['WAV'] != roster or seen['TXT'] != roster or reader.bytes != source.length:
            raise ValueError('Original archive did not cover every frozen test ID')
    receipts = {sid:{p:digest(OUT/sid/p) for p in ['predictions.json','reference.txt']} for sid in sorted(roster)}
    save(OUT/'complete.json',dict(sessions=len(roster),records=3*len(roster),archive_bytes=reader.bytes,
         archive_sha256=reader.sha.hexdigest(),gzip_crc_verified=True,receipts=receipts,protocol_sha256=digest(lock)))


if __name__ == '__main__':
    main()
