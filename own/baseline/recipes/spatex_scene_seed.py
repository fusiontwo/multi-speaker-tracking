"""Test the earlier SPATEX scene seed against published audio, then build two-second inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
src=root/'src/spatex'
sys.path.insert(0,str(src))
from src.training import build_testsets as builder, dataset


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validation_seed(seed,epoch,index):
    assert epoch==0 and seed==42
    return seed+index


def compare_demos(use_published_geometry=False):
    manifest=src/'docs/demo/manifest.json'
    previous={s['scene']:s for s in read(base/'evidence/inputs/spatex-published-scenes.json')['scenes']}
    located={s['scene']:s for s in read(base/'evidence/inputs/spatex-demo-interferers.json')['scenes']}
    results=[]
    for demo in read(manifest)['scenes']:
        name=demo['id']
        if use_published_geometry and name!='unmatched':
            continue
        number=int(demo['source_scene'])
        ds,_=builder._make_dataset(6.,500,builder._subset_configs()[demo['subset']])
        load=dataset._load_wav
        sources=[]
        def trace(path,*args):
            sources.append(Path(path).name)
            return load(path,*args)
        original_array=ds._sample_array
        def array_with_published_coordinates(*args):
            n,geometry,xyz=original_array(*args)
            if use_published_geometry:
                coordinates=xyz.new_tensor(demo['mic_xyz'])
                assert coordinates.shape==xyz.shape and n==demo['microphones']
                return n,geometry,coordinates
            return n,geometry,xyz
        with patch.object(dataset,'_load_wav',trace),patch.object(ds,'_sample_array',array_with_published_coordinates):
            sample=ds[number]
        meta=sample['metadata']
        n=meta['n_valid_mics']
        assert n==demo['microphones'] and meta['sample_seed']==42+number
        assert sources[0]==located[name]['target']
        assert set(sources[2:])=={Path(r['file']).name for r in located[name]['ranked'][:2]}
        xyz=np.asarray(meta['mic_xyz'])[:n]
        geometry_error=float(np.max(abs(xyz-np.array(demo['mic_xyz']))))
        signals={}
        for role in ('mixture','target'):
            original=root/'data/spatex-author-scenes'/f'{name}-{role}.wav'
            assert sha(original)==demo['source_hashes'][role]
            target,sr=sf.read(original,always_2d=True,dtype='int16')
            pcm=builder._to_int16(sample[role][:n]).T.contiguous().numpy()
            assert target.shape==pcm.shape==(48000,n) and sr==8000
            delta=pcm.astype('int32')-target
            signals[role]=dict(author_wav_sha256=sha(original),author_pcm_sha256=hashlib.sha256(target.astype('<i2').tobytes()).hexdigest(),
                               reconstructed_pcm_sha256=hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest(),
                               samples=pcm.size,different_samples=int(np.count_nonzero(delta)),max_abs_pcm_error=int(np.max(abs(delta))))
        results.append(dict(scene=name,index=number,subset=demo['subset'],sample_seed=meta['sample_seed'],waveform_inputs=sources,
                            published_azimuth=demo['azimuth'],release_seed_azimuth=previous[name]['regenerated_azimuth'],
                            recovered_azimuth=meta['azim_deg'],published_rt60=demo['rt60'],recovered_rt60=meta['rt60'],
                            published_sir_db=demo['input_sir_db'],recovered_sir_db=meta['sir_db'],
                            microphones=n,geometry=meta['geometry_type'],max_abs_coordinate_error_m=geometry_error,signals=signals))
    result=dict(author_manifest_sha256=sha(manifest),dataset_source_sha256=sha(Path(dataset.__file__)),test_builder_sha256=sha(Path(builder.__file__)),
                seed_rule='Python and Torch per-scene seed = validation seed + scene index',python=sys.executable,results=results)
    if use_published_geometry:
        before=read(base/'evidence/inputs/spatex-published-scene-seeds.json')
        control=next(r for r in before['results'] if r['scene']=='unmatched')
        after,=results
        for key in ('waveform_inputs','published_azimuth','recovered_azimuth','recovered_rt60','recovered_sir_db','microphones'):
            assert control[key]==after[key]
        result.update(intervention='Replace only microphone coordinates after the original random draws.',
                      original_geometry_control=control)
    name='spatex-published-unmatched-geometry' if use_published_geometry else 'spatex-published-scene-seeds'
    dest=base/'evidence/inputs'/(name+'.json')
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print([(r['scene'],r['max_abs_coordinate_error_m'],r['signals']['target']['max_abs_pcm_error']) for r in results])


def build(subset,count):
    out=root/'outputs/spatex-recovered-seed/data/seg_2s'/subset
    complete={}
    for path in sorted((out/'mixture').glob('*.wav')):
        name=path.stem
        if int(name)>=count:
            continue
        # The official builder writes the JSON last. Preserve any interrupted scene separately.
        files=[out/'meta'/(name+'.json')]+[out/r/(name+'.wav') for r in ('target','enrollment','mixture')]
        if not all(p.is_file() for p in files):
            recovery=out/'incomplete'/name
            recovery.mkdir(parents=True,exist_ok=False)
            for p in files:
                if p.exists():p.rename(recovery/(p.parent.name+p.suffix))
            continue
        assert read(files[0])['sample_seed']==42+int(name)
        assert sf.info(files[-1]).frames==16000
        complete[name]=[sha(p) for p in files]
    if len(complete)<count:
        builder.build_one_subset(out,2.,count,builder._subset_configs()[subset],n_workers=0)
    hashes={}
    for i in range(count):
        name=f'{i:06}'
        meta=out/'meta'/(name+'.json')
        assert read(meta)['sample_seed']==42+i
        paths=[meta]+[out/r/(name+'.wav') for r in ('target','enrollment','mixture')]
        hashes[name]=[sha(p) for p in paths]
        if name in complete:assert hashes[name]==complete[name]
    (out.parent.parent.parent/(subset+f'-{count}-inputs.json')).write_text(json.dumps(dict(
        count=count,subset=subset,sample_rate=8000,seconds=2,validation_seed=42,
        file_order=['metadata','target','enrollment','mixture'],sha256=hashes),indent=2)+'\n')
    print(subset,len(complete),len(hashes))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('demos','unmatched-geometry','build'))
    parser.add_argument('--subset',choices=('1_4ch_fixed','3_var_match','4_var_unmatch'))
    parser.add_argument('--count',type=int,choices=(1,500))
    args=parser.parse_args()
    upstream=read(base/'evidence/inputs/spatex-generator-history.json')['code_sha256']
    assert sha(Path(dataset.__file__))==upstream['src/training/dataset.py'] and sha(Path(builder.__file__))==upstream['src/training/build_testsets.py']
    builder.COMMON['input_dir']=str(root/'data/libri-verified/LibriSpeech')
    with patch.object(dataset,'_compose_sample_seed',validation_seed):
        if args.action in ('demos','unmatched-geometry'):compare_demos(args.action=='unmatched-geometry')
        elif args.subset and args.count:build(args.subset,args.count)
        else:parser.error('build requires --subset and --count')
