"""Tie four causal controls to the author WAV hashes and both directions of the fixed-array cue pilot."""
import json
from spatex_figure2 import base, root, read, sha, verify_offset


def main():
    demo = root/'outputs/spatex-demo-reconstructed-decode'
    src = root/'src/spatex'
    authors = read(src/'docs/demo/manifest.json')
    seed_receipt = base/'evidence/inputs/spatex-published-scene-seeds.json'
    geom_receipt = base/'evidence/inputs/spatex-published-unmatched-geometry.json'
    raw = {}
    for case in ('fixed','matched','unmatched','unmatched-published-coordinates'):
        dest = demo/case
        record = read(dest/'results.json')
        cfg = record['configuration']
        row, = [r for r in authors['scenes'] if r['id']==cfg['scene']]
        assert cfg['source_commit']==read(base/'locks/sources.json')['spatex']['commit']
        assert cfg['model_sha256']==sha(src/'checkpoints/spatex_variable.pt')==authors['checkpoint_sha256']
        assert cfg['generator_receipt_sha256']==sha(geom_receipt if cfg['published_geometry'] else seed_receipt)
        assert (case=='unmatched-published-coordinates')==cfg['published_geometry']
        assert row['source_hashes']==cfg['original_wavs']
        for role in ('mixture','target'):
            assert sha(dest/(role+'.wav'))==record['inputs'][role]['recreated_file_sha256']
            assert sha(root/'data/spatex-author-scenes'/(row['id']+'-'+role+'.wav'))==row['source_hashes'][role]
        assert sha(src/'docs/demo'/row['multichannel_download'])==record['author_estimate_sha256']
        assert sha(root/'outputs/spatex-author-scenes'/row['id']/'estimate.npy')==record['original_input_control_sha256']
        assert sha(dest/'estimate.npy')==record['estimate_sha256']
        raw[case]=dict(receipt_sha256=sha(dest/'results.json'),**record)
    before,after=raw['unmatched'],raw['unmatched-published-coordinates']
    assert before['configuration']['seed']==after['configuration']['seed']
    assert before['configuration']['original_wavs']==after['configuration']['original_wavs']
    assert before['original_input_control_sha256']==after['original_input_control_sha256']
    pilot=root/'outputs/spatex-recovered-doa-cpu-1_4ch_fixed-pilot'
    scenes=root/'outputs/spatex-recovered-seed/data/seg_2s/1_4ch_fixed'
    offsets={}
    for angle in (-15,-10,-5,0,5,10,15):
        folder=pilot/f'offset-{angle:+d}'
        receipt=verify_offset(folder,2,angle,root/'env/spatex/bin/python',full_wave_readback=True,scene_dir=scenes)
        assert receipt==read(folder/'completed.json') and receipt['valid']==2
        offsets[angle]=dict(receipt_sha256=sha(folder/'completed.json'),**receipt)
    result=dict(scope='Three published six-second demos and a two-scene Figure 2 pilot; no full two-second benchmark.',
                demos=raw,fixed_two_second_cue_pilot=offsets)
    (base/'evidence/inputs/spatex-recovered-demo-decodes.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({case:r['measurements_on_author_mixture_and_target']['reconstructed']['reference_scale_invariant_signal_noise_ratio_i'] for case,r in raw.items()},flush=True)


if __name__=='__main__':
    main()
