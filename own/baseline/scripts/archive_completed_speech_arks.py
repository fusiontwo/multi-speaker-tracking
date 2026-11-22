"""Reversibly archive PCM intermediates from the 60 completed LibriCSS DCF precursor runs."""
import argparse
import json
from pathlib import Path
from evaluation.derived_cache_archive import archive_file,restore_file,atomic_json

ROOT=Path('results/metrics')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--restore',action='store_true');args=parser.parse_args()
    rows=[]
    for split,n in [('dev',6),('test',54)]:
        for i in range(n):
            nsd=ROOT/'nsd_full_cohort'/split/f'{i:03d}'
            sc=ROOT/('espnet_libricss_sc_'+split)/f'{i:03d}'
            if json.loads((sc/'metadata.json').read_text())['status']!='completed' or json.loads((nsd/'run.json').read_text())['status']!='completed_qualified_component':
                raise ValueError('Expected completed native outputs')
            for f in [sc/'wave_segments.ark',nsd/'frontend/segments.ark']:
                if args.restore:restore_file(f.with_suffix('.ark.archive.json'),f.parent)
                else:rows.append(archive_file(f,f.parent,'/dev/shm/multispeaker_archive_staging'))
    if not args.restore:
        atomic_json(Path('results/logs/host_incident_20261122/wave_segment_storage.json'),dict(files=rows,
            original_bytes=sum(r['original_bytes'] for r in rows),compressed_bytes=sum(r['archive_bytes'] for r in rows),
            restore_command='.venv/bin/python -m scripts.archive_completed_speech_arks --restore',
            scope='Only derived waveform ARKs from the 60 completed SC and 60 NSD frontends. Source WAVs, input features and native prediction files retained. Each archive passes a decompressed SHA256 round trip.'))


if __name__=='__main__':main()
