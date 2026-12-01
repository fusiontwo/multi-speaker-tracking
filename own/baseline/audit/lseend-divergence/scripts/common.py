"""Shared helpers for the LS-EEND divergence audit (read-only use of the official source and stored outputs)."""
import hashlib, sys
from pathlib import Path
import numpy as np

ROOT = Path('/home/yereum/speech-official-XyMSS1')
SOURCE = ROOT / 'src/lseend/LS-EEND'
OUT = ROOT / 'outputs'
CONF = SOURCE / 'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
PRED_SUB = 'outputs/data/onl_allspk_version_10w_ver_204_ch_ver_88/preds'
sys.path.insert(0, str(SOURCE))
# the native runs used PYTHONPATH=<root>/env/lseend-lightning-overlay (tools/reproduce.py:99); -I ignores
# PYTHONPATH, so the same overlay is placed on sys.path explicitly (before site-packages, as PYTHONPATH would be)
sys.path.insert(1, str(ROOT / 'env' / __import__('os').environ.get('LSEEND_OVERLAY', 'lseend-lightning-overlay')))

import torch  # noqa: E402
import hyperpyyaml  # noqa: E402
from datasets import diarization_dataset as DD  # noqa: E402  (official module used by metrics.py)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cfg(val_dir):
    with CONF.open() as f:
        cfg = hyperpyyaml.load_hyperpyyaml(f)
    cfg['data']['val_data_dir'] = str(val_dir)
    return cfg


class LabelOnly(DD.KaldiDiarizationDataset):
    """Official KaldiDiarizationDataset (constructor, chunk indices, Kaldi parsing unchanged); only
    __getfulllabel__ is replaced by a verbatim copy of the label part of feature.get_labeledSTFT
    (feature.py:288-315), with the STFT frame count computed instead of the STFT itself:
    the read length is (ed-st)*frame_shift samples, a multiple of frame_shift, so librosa
    (center=True) gives 1+(ed-st) frames and the release's HACK (feature.py:186-188) drops one.
    Equality with the official method is checked on a real recording by verify_labels.py."""

    def __getfulllabel__(self, i):
        rec, st, ed = self.chunk_indices[i]
        n_frames = ed - st
        rate, frame_shift = 8000, self.frame_shift
        start, end = st, ed
        filtered_segments = self.data.segments[rec]
        speakers = np.unique([self.data.utt2spk[seg['utt']] for seg in filtered_segments]).tolist()
        n_speakers = len(speakers) if self.n_speakers is None else self.n_speakers
        T = np.zeros((n_frames, n_speakers), dtype=np.int32)
        for seg in filtered_segments:
            speaker_index = speakers.index(self.data.utt2spk[seg['utt']])
            start_frame = np.rint(seg['st'] * rate / frame_shift).astype(int)
            end_frame = np.rint(seg['et'] * rate / frame_shift).astype(int)
            rel_start = rel_end = None
            if start <= start_frame and start_frame < end:
                rel_start = start_frame - start
            if start < end_frame and end_frame <= end:
                rel_end = end_frame - start
            if rel_start is not None or rel_end is not None:
                T[rel_start:rel_end, speaker_index] = 1
        return torch.from_numpy(T).float(), rec


def label_set(val_dir, cfg):
    d = cfg['data']
    return LabelOnly(data_dir=str(val_dir), chunk_size=d['chunk_size'], context_size=d['context_recp'],
                     input_transform=d['feat_type'], frame_size=d['feat']['win_length'],
                     frame_shift=d['feat']['hop_length'], subsampling=d['subsampling'],
                     rate=d['feat']['sample_rate'], label_delay=d['label_delay'], n_speakers=d['num_speakers'],
                     use_last_samples=d['use_last_samples'], shuffle=d['shuffle'])
