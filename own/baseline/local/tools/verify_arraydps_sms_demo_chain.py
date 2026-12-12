"""Check the five SMS-WSJ demos from publisher source tracks through native IVA output."""
import hashlib
import json
from pathlib import Path


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
inputs = base / 'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    published = inputs / 'arraydps-sms-author-ground-truth.json'
    separated = inputs / 'arraydps-sms-author-iva.json'
    author = read(published)
    iva_reference = read(separated)
    assert author['revision'] == iva_reference['revision'] and author['examples'] == iva_reference['examples']
    assert len(author['files']) == 25 and len(iva_reference['files']) == 10
    for catalog in (author, iva_reference):
        for key, expected in catalog['files'].items():
            assert sha(root / 'data/arraydps/author-spatial' / key) == expected['file_sha256']
    rows = []
    for uid in author['examples']:
        number = uid.split('_')[0]
        folder = root / 'outputs/arraydps-sms-demo-renders' / uid
        render_path = inputs / f'arraydps-sms-author-render-{number}.json'
        legacy_path = inputs / f'arraydps-sms-native-input-{number}-sox011.json'
        modern_path = inputs / f'arraydps-sms-native-input-{number}-modern.json'
        iva_path = inputs / f'arraydps-sms-iva-{number}.json'
        render, legacy, modern, iva = map(read, (render_path, legacy_path, modern_path, iva_path))
        assert all(r['example'] == uid for r in (render, legacy, modern, iva))
        assert render['author_demos_sha256'] == sha(published)
        assert sha(folder / 'signals.npz') == render['six_channel_outputs_sha256']
        assert sha(render_path) == legacy['render_sha256'] == modern['render_sha256']
        assert iva['input_receipt_sha256'] == sha(legacy_path) and iva['author_iva_receipt_sha256'] == sha(separated)
        assert legacy['source_commit'] == modern['source_commit'] == iva['source_commit']
        for path, digest in legacy['files'].items():
            assert sha(folder / 'native-input' / path) == digest == modern['files'][path]
            assert sha(folder / 'native-input-sox-011' / path) == legacy['float_wav_backend_comparison'][path]['sox_reader_export_sha256']
        for channels in ('3', '6'):
            for role in ('observation', 'early', 'tail'):
                a, b = [r['native_inputs'][channels][role] for r in (legacy, modern)]
                assert a['shape'] == b['shape'] and a['sha256'] == b['original_reader_via_export_sha256']
        mix = render['microphone_1_observation']
        row = dict(example=uid, samples=mix['samples'], mix_correlation=mix['correlation'],
                   mix_max_abs=mix['unity_gain_max_abs'],
                   image_correlations=[r['correlation'] for r in render['microphone_1_full_images']],
                   receipts={p.name: sha(p) for p in (render_path, legacy_path, modern_path, iva_path)})
        for kind, score in iva['results'].items():
            assert sha(folder / 'iva' / (kind + '.npz')) == score['waveform_file_sha256']
            assert sorted(r['estimated_source'] for r in score['matching']) == [1, 2]
            row[kind + '_correlations'] = [r['correlation'] for r in score['matching']]
        rows.append(row)
    assert len(rows) == 5
    report = dict(demo_revision=author['revision'], published_tracks=35, samples=sum(r['samples'] for r in rows),
                  minimum_mixture_correlation=min(r['mix_correlation'] for r in rows),
                  maximum_mixture_absolute_error=max(r['mix_max_abs'] for r in rows),
                  minimum_image_correlation=min(min(r['image_correlations']) for r in rows),
                  minimum_standalone_iva_correlation=min(min(r['standalone_correlations']) for r in rows),
                  minimum_padded_iva_correlation=min(min(r['warm_start_correlations']) for r in rows),
                  examples=rows, scope='Five synchronized PCM16 demonstrations from test_eval92. '
                  'Only one microphone of mixture and source images is published. '
                  'Three-channel IVA is checked against the ten author separation tracks.')
    (inputs / 'arraydps-sms-demo-chain.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print({k: v for k, v in report.items() if k not in ('examples', 'scope')})


if __name__ == '__main__':
    main()
