"""Bounded storage access to the full LibriSpeech source universe.

The author's __getitem__, mixture equations and sampler remain unchanged. This
module only replaces file enumeration with indexed remote speech and lazy RIRs.
It does not assert that unpublished room settings are author-confirmed.
"""
from .runtime import activate
activate()

import hashlib
import io
import json
from pathlib import Path
import sqlite3
import threading
import time
from urllib.parse import urlparse, parse_qs

import numpy as np
import requests
import soundfile as sf
import torch
from huggingface_hub import get_token

from data_loaders.libricss import LibriCSSDataset
from data_loaders.utils.array_geometry import libricss_array_geometry
from data_loaders.utils.diffuse_noise import gen_desired_spatial_coherence
from evaluation.io import digest


class RemoteSpeech:
    """Same uniform utterance indexing as author paths, with a bounded FLAC cache."""
    def __init__(self, inventory, role, cache, max_bytes=1024**3):
        self.inventory_path = Path(inventory)
        source = json.loads(self.inventory_path.read_text())
        if source['utterances'] != 132553 or len(source['rows']) != 132553:
            raise ValueError('Entire 460h source inventory is required')
        self.repository, self.revision = source['repository'], source['revision']
        self.rows = sorted((r for r in source['rows'] if r['role'] == role),
            key=lambda r:f"{r['subset']}/{r['speaker_id']}/{r['chapter_id']}/{r['id']}.flac")
        self.root = Path(cache); self.root.mkdir(parents=True, exist_ok=True)
        self.limit = max_bytes
        self.lock = threading.RLock()
        self.key_locks = [threading.Lock() for _ in range(128)]
        self.metadata_lock = threading.RLock()
        self.metadata = {}
        self.next_request = 0.
        self.db = sqlite3.connect(self.root/'audio_receipts.sqlite', check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS audio (id TEXT PRIMARY KEY, sha TEXT, pcm_sha TEXT, '
            'nbytes INTEGER, frames INTEGER, cached INTEGER, used REAL)')
        self.db.commit()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return io.BytesIO(self.fetch(int(index)))

    def _request(self, url, **kwargs):
        last = None
        metadata = urlparse(url).path in ('/rows', '/filter')
        if metadata:
            token = get_token()
            if token:
                kwargs['headers'] = {'Authorization': 'Bearer '+token}
        for attempt in range(12):
            try:
                if metadata:
                    delay = self.next_request-time.monotonic()
                    if delay > 0: time.sleep(delay)
                    self.next_request = time.monotonic()+1.2
                response = requests.get(url, timeout=(20, 90), **kwargs)
                if response.status_code in (429, 500, 502, 503, 504):
                    response.raise_for_status()
                response.raise_for_status()
                return response
            except requests.RequestException as exc:
                last = exc
                if attempt != 11:
                    retry = getattr(exc, 'response', None)
                    seconds = min(2**attempt, 45)
                    if retry is not None and retry.status_code == 429:
                        header = retry.headers.get('Retry-After', '')
                        seconds = max(seconds, float(header)) if header.isdigit() else max(seconds, 45)
                    time.sleep(min(seconds, 60))
        # Do not expose signed URLs or authentication headers in a traceback.
        status = getattr(getattr(last, 'response', None), 'status_code', None)
        raise RuntimeError(f'Remote original audio unavailable (HTTP {status}); no substitute utterance') from None

    def prepare(self, indices):
        """Get up to 100 chosen utterance URLs in one documented /filter request.

        Batching changes transport only, never the sampler's source distribution.
        """
        with self.metadata_lock:
            rows = {self.rows[i]['id']: self.rows[i] for i in indices}
            missing = []
            for key, row in rows.items():
                if (self.root/f'{key}.flac').exists(): continue
                saved = self.metadata.get(key)
                if saved is None or saved[0] < time.time()+120:
                    missing.append(row)
            for split in sorted({r['viewer_split'] for r in missing}):
                subset = [r for r in missing if r['viewer_split'] == split]
                for start in range(0, len(subset), 100):
                    group = subset[start:start+100]
                    ids = {r['id'] for r in group}
                    if any(not key.replace('-', '').isdigit() for key in ids):
                        raise ValueError('Invalid original speech identifier')
                    where = ' OR '.join(f'"id"=\'{key}\'' for key in sorted(ids))
                    viewer = self._request('https://datasets-server.huggingface.co/filter', params=dict(
                        dataset=self.repository, config='clean', split=split,
                        where=where, offset=0, length=len(ids))).json()
                    actual = [item['row'] for item in viewer['rows']]
                    if len(actual) != len(ids) or {r['id'] for r in actual} != ids:
                        raise ValueError('Filtered audio does not match complete chosen source set')
                    for row in actual:
                        url = row['audio'][0]['src']
                        parsed = urlparse(url)
                        if parsed.netloc != 'datasets-server.huggingface.co' or f'/--/{self.revision}/--/' not in parsed.path:
                            raise ValueError('Audio revision differs from frozen source inventory')
                        expiry = float(parse_qs(parsed.query)['Expires'][0])
                        self.metadata[row['id']] = (expiry, row)

    def fetch(self, index):
        row = self.rows[index]
        key = row['id']
        lock = self.key_locks[int(hashlib.sha256(key.encode()).hexdigest(), 16) % 128]
        with lock:
            path = self.root/f'{key}.flac'
            with self.lock:
                saved = self.db.execute('SELECT sha,pcm_sha,nbytes,cached FROM audio WHERE id=?', (key,)).fetchone()
                if path.exists():
                    content = path.read_bytes()
                    if saved is None or hashlib.sha256(content).hexdigest() != saved[0]:
                        raise ValueError('Corrupt or unreceipted speech cache')
                    self.db.execute('UPDATE audio SET used=?,cached=1 WHERE id=?', (time.time(), key)); self.db.commit()
                    return content
            self.prepare([index])
            with self.metadata_lock:
                actual = self.metadata[key][1]
            if actual['id'] != key or actual['speaker_id'] != row['speaker_id'] or actual['chapter_id'] != row['chapter_id']:
                raise ValueError('Viewer identity disagrees with pinned Parquet index')
            url = actual['audio'][0]['src']
            parsed = urlparse(url)
            if parsed.netloc != 'datasets-server.huggingface.co' or f'/--/{self.revision}/--/' not in parsed.path:
                raise ValueError('Audio revision differs from frozen source inventory')
            content = self._request(url).content
            audio, rate = sf.read(io.BytesIO(content), dtype='int16')
            if rate != 16000 or audio.ndim != 1 or not len(audio):
                raise ValueError('Original mono 16 kHz speech required')
            sha = hashlib.sha256(content).hexdigest()
            pcm_sha = hashlib.sha256(audio.astype('<i2', copy=False).tobytes()).hexdigest()
            if saved is not None and (sha, pcm_sha) != saved[:2]:
                raise ValueError('Re-downloaded source bytes changed')
            with self.lock:
                # Evict only this module's receipted, re-downloadable FLAC cache.
                used = self.db.execute('SELECT COALESCE(SUM(nbytes),0) FROM audio WHERE cached=1').fetchone()[0]
                for old, nbytes in self.db.execute('SELECT id,nbytes FROM audio WHERE cached=1 ORDER BY used').fetchall():
                    if used + len(content) <= self.limit:
                        break
                    old_path = self.root/f'{old}.flac'
                    old_path.unlink(missing_ok=True)
                    self.db.execute('UPDATE audio SET cached=0 WHERE id=?', (old,)); used -= nbytes
                tmp = path.with_suffix('.partial'); tmp.write_bytes(content); tmp.replace(path)
                self.db.execute('INSERT OR REPLACE INTO audio VALUES (?,?,?,?,?,?,?)',
                    (key, sha, pcm_sha, len(content), len(audio), 1, time.time()))
                self.db.commit()
            return content

    def selected_indices(self, seed, spk1_prob=1/3, spk2_prob=.8):
        # Prefetch only; the original dataset independently repeats these draws.
        rng = np.random.default_rng(np.random.PCG64(seed))
        prob, prob2 = rng.uniform(), rng.uniform()
        number = 1 if prob < spk1_prob else (2 if prob2 < spk2_prob else 3)
        return [int(rng.integers(0, len(self))) for _ in range(number)]


class LazyRIRs:
    def __init__(self, role, settings):
        self.settings = settings
        self.count = settings['train_count' if role == 'train' else 'dev_count']
        self.offset = 0 if role == 'train' else settings['train_count']

    def __len__(self):
        return self.count

    def parameters(self, index):
        from generate_rirs import generate_rir_cfg_list
        cfg = self.settings['geometry']
        state = np.random.get_state()
        try:
            return generate_rir_cfg_list(index=int(index)+self.offset, **cfg)
        finally:
            np.random.set_state(state)

    def arrays(self, index):
        from generate_rirs import generate_rir_gpu
        p = self.parameters(index)
        # Full ISM: original function's default; no stochastic diffuse tail to
        # change after cache eviction/resume. Author task-specific value unknown.
        rir = generate_rir_gpu(p['room_sz'], p['pos_src'], p['pos_rcv'], p['RT60'],
            16000, beta=p['beta'], att_diff=None)
        direct = generate_rir_gpu(p['room_sz'], p['pos_src'], p['pos_rcv'], 0, 16000)
        if not np.isfinite(rir).all() or not np.isfinite(direct).all():
            raise ValueError('Nonfinite original gpuRIR output')
        return dict(fs=16000, RT60=p['RT60'], room_sz=p['room_sz'], pos_src=p['pos_src'],
            pos_rcv=p['pos_rcv'], rir=rir, rir_dp=direct, beta=p['beta'])

    def __getitem__(self, index):
        result = io.BytesIO()
        np.savez(result, **self.arrays(index))
        result.seek(0)
        return result


class LocalSpeech(RemoteSpeech):
    """Complete original archive bytes on local storage, with per-file hash checks."""
    def __init__(self, inventory, role, root):
        self.inventory_path = Path(inventory)
        source = json.loads(self.inventory_path.read_text())
        if source['utterances'] != 132553 or len(source['rows']) != 132553:
            raise ValueError('Entire original source inventory required')
        self.repository, self.revision = source['repository'], source['revision']
        self.rows = sorted((r for r in source['rows'] if r['role'] == role),
            key=lambda r:f"{r['subset']}/{r['speaker_id']}/{r['chapter_id']}/{r['id']}.flac")
        self.root = Path(root)
        self.sha = {}
        expected_checksums = {'100':'2a93770f6d5c6c964bc36631d331a522', '360':'c0e676e450a7ff2f54aeade5171606fa'}
        for subset, checksum in expected_checksums.items():
            receipt = json.loads((self.root.parent/f'librispeech_{subset}_local.json').read_text())
            if receipt['status'] != 'complete_original_archive_verified_and_locally_extracted' or receipt['md5'] != checksum:
                raise ValueError('Original archive validation missing')
            for line in Path(receipt['file_inventory']).read_text().splitlines():
                row = json.loads(line)
                if row['path'].endswith('.flac'):
                    key = Path(row['path']).stem
                    if key in self.sha: raise ValueError('Duplicate source ID')
                    self.sha[key] = row['sha256']
        if set(self.sha) != {r['id'] for r in source['rows']}:
            raise ValueError('Incomplete local corpus')
        for row in self.rows:
            if not self.path(row).is_file():
                raise FileNotFoundError('Original speech missing (RAM may have been cleared): '+str(self.path(row)))

    def path(self, row):
        return self.root/row['subset']/str(row['speaker_id'])/str(row['chapter_id'])/(row['id']+'.flac')

    def fetch(self, index):
        row = self.rows[index]; content = self.path(row).read_bytes()
        if hashlib.sha256(content).hexdigest() != self.sha[row['id']]:
            raise ValueError('Original local speech bytes changed')
        return content

    def prepare(self, indices):
        # No network or replacement sampling; all selected original sources are local.
        for index in indices:
            if not self.path(self.rows[index]).is_file(): raise FileNotFoundError(self.path(self.rows[index]))


class StreamingLibriCSSDataset(LibriCSSDataset):
    """Inherit the unmodified author mixing implementation, not a reimplementation."""
    def __init__(self, assets, role):
        torch.utils.data.Dataset.__init__(self)
        self.dataset = 'SimTrain' if role == 'train' else 'SimVal'
        self.target = 'direct_path'; self.ovlp = 'hms'
        self.speech_overlap_ratio = [.1, 1.]; self.sir = [-5, 5]; self.snr = [5, 20]
        self.audio_time_len = 4.; self.sample_rate = 16000
        self.spk1_prob = 1/3; self.spk2_prob = .8
        if assets.get('local_speech_dir'):
            self.uttrs = LocalSpeech(assets['speech_inventory'], role, assets['local_speech_dir'])
        else:
            self.uttrs = RemoteSpeech(assets['speech_inventory'], role,
                Path(assets['speech_cache'])/role, assets['cache_bytes_per_split'])
        self.rirs = LazyRIRs(role, assets['rir'])
        noise_dir = Path(assets['reverb_dir'])/('reverb_tools_for_Generate_mcTrainData' if role == 'train'
            else 'reverb_tools_for_Generate_SimData')/'NOISE'
        self.noises = sorted(noise_dir.glob('*.wav'))
        if not self.noises:
            raise FileNotFoundError(noise_dir)
        _, self.Cs = gen_desired_spatial_coherence(pos_mics=libricss_array_geometry(),
            fs=16000, noise_field='spherical', c=343, nfft=256)


def datasets(assets):
    train, dev = [StreamingLibriCSSDataset(assets, r) for r in ['train', 'dev']]
    speakers = [{r['speaker_id'] for r in ds.uttrs.rows} for ds in [train, dev]]
    if speakers[0] & speakers[1]:
        raise ValueError('Speech speaker leakage')
    audit = dict(speech_inventory_sha256=digest(assets['speech_inventory']),
        train_source_files=len(train.uttrs), dev_source_files=len(dev.uttrs),
        train_speakers=len(speakers[0]), dev_speakers=len(speakers[1]),
        noise_files={str(p):digest(p) for ds in [train, dev] for p in ds.noises},
        rir_settings=assets['rir'], epoch_mixtures=len(train), validation_mixtures=len(dev),
        unchanged_author_methods=['LibriCSSDataset.__getitem__', 'LibriCSSDataset.__len__',
            'MyDistributedSampler', 'mix functions', 'diffuse noise', 'SA-SDR/PIT'],
        differences=assets['reconstruction_choices'])
    if assets.get('local_speech_dir'):
        audit['local_archive_receipts'] = {str(Path(assets['local_speech_dir']).parent/f'librispeech_{s}_local.json'):
            digest(Path(assets['local_speech_dir']).parent/f'librispeech_{s}_local.json') for s in ['100','360']}
    return train, dev, audit
