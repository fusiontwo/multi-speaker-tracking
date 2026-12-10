"""Check whether the published demo targets can be recovered by reordering the released scene list."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf

from verify_spatex_demo_utterances import base, builder, dataset_module, read, root, sha


def selected_files(dataset, index):
    files = []
    class SelectionComplete(Exception):
        pass
    def remember(path, *args):
        files.append(Path(path).name)
        if len(files) == 4:
            raise SelectionComplete
    # The released __getitem__ chooses all four files before calling _load_wav.
    with patch.object(dataset_module, '_load_wav', remember):
        try:
            dataset[index]
        except SelectionComplete:
            target, enrollment, first, second = files
            return dict(target=target, enrollment=enrollment, interferer_1=first, interferer_2=second)
    raise AssertionError('Incomplete upstream selection')


def main():
    inputs = base / 'evidence/inputs'
    retrieved = read(inputs / 'spatex-demo-source-high-band.json')['results']
    scenes = read(inputs / 'spatex-published-scenes.json')['scenes']
    builder.COMMON['input_dir'] = str(root / 'data/libri-verified/LibriSpeech')
    groups = []
    for demo in retrieved:
        scene = next(x for x in scenes if x['scene'] == demo['scene'])
        index = int(scene['source_scene'])
        subset = builder._subset_configs()[scene['subset']]
        six, _ = builder._make_dataset(6., 500, subset)
        two, _ = builder._make_dataset(2., 500, subset)
        roster = [selected_files(six, i) for i in range(len(six))]
        assert len(roster) == len(two) == 500
        assert all(row == selected_files(two, i) for i, row in enumerate(roster))
        expected = Path(demo['official_generator_request']['file']).name
        observed = Path(demo['retrieved']['file']).name
        assert roster[index]['target'] == expected
        occurrences=[dict(index=i, role=k) for i, row in enumerate(roster)
                     for k, value in row.items() if value == observed]
        controls=[]
        for hit in occurrences:
            if hit['role'] != 'target':
                continue
            # The target file alone is insufficient to identify the room or microphone layout.
            sample=six[hit['index']]
            meta=sample['metadata']
            channels=meta['n_valid_mics']
            generated=builder._to_int16(sample['target'][:channels]).cpu().numpy().T
            published, rate=sf.read(root/'data/spatex-author-scenes'/(scene['scene']+'-target.wav'),
                                    dtype='int16', always_2d=True)
            assert rate==8000 and len(generated)==len(published)==48000
            rows=read(root/'src/spatex/docs/demo/manifest.json')['scenes']
            released=next(r for r in rows if r['id']==scene['scene'])
            controls.append(dict(index=hit['index'], generated_mics=channels, released_mics=released['microphones'],
                                 generated_geometry=meta['geometry_type'], released_geometry=released['geometry'],
                                 generated_azimuth=meta['azim_deg'], released_azimuth=released['azimuth'],
                                 generated_pcm_sha256=hashlib.sha256(generated.astype('<i2').tobytes()).hexdigest(),
                                 released_pcm_sha256=hashlib.sha256(published.astype('<i2').tobytes()).hexdigest(),
                                 matched_first_channel_samples=int(np.count_nonzero(generated[:,0]==published[:,0]))))
        groups.append(dict(subset=scene['subset'], declared_index=index, generator_seed=six.random_seed,
                           released_target=observed, current_selection=roster[index],
                           exact_occurrences=occurrences, alternate_index_controls=controls,
                           complete_2_and_6_second_selection_sha256=hashlib.sha256(
                               json.dumps(roster, sort_keys=True).encode()).hexdigest()))
    result = dict(source_sha256=sha(Path(dataset_module.__file__)), generator_sha256=sha(Path(builder.__file__)),
                  published_source_evidence_sha256=sha(inputs / 'spatex-demo-source-high-band.json'),
                  scenes_per_subset=500, results=groups,
                  scope='Ordered target, enrollment and interferer WAV requests before cropping or room simulation.')
    out = inputs / 'spatex-demo-source-roster.json'
    tmp = out.with_suffix('.pending')
    tmp.write_text(json.dumps(result, indent=2) + '\n')
    tmp.replace(out)
    print([(r['subset'],r['released_target'],r['exact_occurrences']) for r in groups])


if __name__ == '__main__':
    main()
