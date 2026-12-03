"""Render one LibriSpeechMix recording from the audit table and its source FLACs on CPU."""
import argparse
import csv
import gzip
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

OUT = Path(__file__).resolve().parent


def render(cut, cache):
    os.environ.update(MPLCONFIGDIR=cache, XDG_CACHE_HOME=cache, MPLBACKEND='Agg')
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    match = re.fullmatch(r'test-clean-([123])mix-[0-9]{4}', cut)
    if not match:
        raise ValueError('Expected a cut ID such as test-clean-3mix-2051')
    with gzip.open(OUT / f'lsmix-{match[1]}-recordings.tsv.gz', 'rt') as f:
        row, = [r for r in csv.DictReader(f, delimiter='\t') if r['cut'] == cut]
    sources = OUT.parents[1] / '.artifacts/data/libri-verified/LibriSpeech/test-clean'
    speakers = row['speakers'].split('|')
    duration = float(row['duration_s'])
    fig = Figure(figsize=(8, 2 + len(speakers) * 0.86), layout='constrained')
    axes = fig.subplots(len(speakers), 1, sharex=True, squeeze=False)[:, 0]
    colors = dict(S='#edeff0', T='#b3dcc7', N='#ccd9ef', O='#f6c784')
    for i, (ax, speaker) in enumerate(zip(axes, speakers)):
        uid = row['sources'].split('|')[i]
        start, end = map(float, row['oracle_start_end_s'].split('|')[i].split(','))
        path = sources / speaker / uid.split('-')[1] / (uid + '.flac')
        audio, rate = sf.read(path, dtype='float32')
        assert rate == 16000 and audio.ndim == 1 and abs(len(audio)/rate - (end-start)) < 1e-6
        frame = 0
        for token in row['stno_frame_runs'].split('|')[i].split():
            next_frame = frame + int(token[1:])
            ax.axvspan(frame * .02, next_frame * .02, color=colors[token[0]], lw=0)
            frame = next_frame
        # Show a 5 ms peak envelope of the clean source at its actual mixture offset.
        block = 80
        padded = np.pad(audio, (0, -len(audio) % block)).reshape(-1, block)
        peaks = np.abs(padded).max(axis=1)
        times = start + (np.arange(len(peaks)) + .5) * block / rate
        ax.fill_between(times, -peaks, peaks, color='#273645', lw=0)
        ax.set(xlim=(0, duration), ylim=(-1, 1), yticks=[], ylabel=speaker)
        ax.yaxis.label.set_rotation(0)
        ax.yaxis.labelpad = 23
        ax.spines[['top', 'left', 'right']].set_visible(False)
    axes[-1].set_xlabel('Seconds from mixture start')
    fig.suptitle(f'{cut}   ·   Oracle mask for each target speaker', fontsize=14)
    labels = ['Silence', 'Target only', 'Other speakers only', 'Target + others']
    axes[0].legend(handles=[Patch(facecolor=color, label=name) for color, name in zip(colors.values(), labels)],
                   loc='lower left', bbox_to_anchor=(0, 1.02), ncol=4, frameon=False, fontsize=9)
    fig.savefig(OUT / (cut + '.png'), dpi=140)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cut')
    with tempfile.TemporaryDirectory(dir=OUT) as cache:
        render(parser.parse_args().cut, cache)
