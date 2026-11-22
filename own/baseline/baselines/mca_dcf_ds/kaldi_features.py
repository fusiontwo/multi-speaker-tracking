"""Real Kaldi frontend and original NSD i-vector extractor, with explicit priors.

No estimated diarization is invented. The supplied JSON declares whether its
segments are estimated or oracle. This is a component adapter, not trained MCA.
The independent NSD source uses a 10 ms FBANK shift. The DCF separation decoder
uses 16 ms STFT frames and resizes separately computed 10 ms NSD probabilities.
A 16 ms FBANK shift is therefore only an explicit unconfirmed component ablation.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import soundfile as sf
from evaluation.io import read_jsonl, digest

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',default='results/manifests/sessions.jsonl')
    p.add_argument('--dataset',required=True);p.add_argument('--session',required=True)
    p.add_argument('--recording',required=True);p.add_argument('--channel',type=int,default=0)
    p.add_argument('--prior',required=True,help='JSON with conditioning, provenance, segments')
    p.add_argument('--output',required=True);p.add_argument('--kaldi',default='.kaldi/bin')
    p.add_argument('--fbank-frame-shift-ms',type=float,required=True)
    p.add_argument('--allow-pcm16-cache',action='store_true',help='Explicit derived mono PCM16 cache for unsupported float WAV input; no resampling/normalization')
    p.add_argument('--seed',type=int,default=2026)
    a=p.parse_args()
    import kaldiio
    sessions=[s for s in read_jsonl(a.manifest) if s['dataset']==a.dataset and s['session']==a.session]
    if len(sessions)!=1:raise ValueError('Unknown or ambiguous session')
    session=sessions[0]
    recs=[r for r in session['recordings'] if r['recording']==a.recording]
    if len(recs)!=1:raise ValueError('Unknown recording')
    rec=recs[0]
    if rec['sample_rate']!=16000 or not 0<=a.channel<rec['channels']:
        raise ValueError('Requires a real channel at 16 kHz')
    prior=json.loads(Path(a.prior).read_text())
    if prior.get('conditioning') not in ('oracle','estimated') or not prior.get('provenance'):
        raise ValueError('Missing prior provenance/conditioning')
    if any(prior.get(k)!=v for k,v in [('dataset',a.dataset),('session',a.session),('recording',a.recording)]):
        raise ValueError('Prior/recording identity mismatch')
    if not prior.get('segments'):raise ValueError('Empty prior cannot yield speaker embeddings')
    for u in prior['segments']:
        if not 0<=u['start']<u['end']<=rec['duration'] or any(c.isspace() for c in str(u['speaker'])):
            raise ValueError('Invalid prior interval/identifier')
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
    bins=(ROOT/a.kaldi).resolve();source=ROOT/'vendor/nsd_ms2s'
    extractor=source/'exp/nnet3_recipe_ivector/extractor'
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    commands=[]
    def run(name,arguments):
        cmd=[str(bins/name),*map(str,arguments)] if (bins/name).exists() else [name,*map(str,arguments)]
        begin=time.perf_counter()
        with (out/f'{len(commands):02d}_{Path(name).name}.log').open('w') as log:
            r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
        row=dict(argv=cmd,seconds=time.perf_counter()-begin,returncode=r.returncode)
        commands.append(row);(out/'commands.json').write_text(json.dumps(commands,indent=2))
        if r.returncode:raise RuntimeError(f'Failed {name}; see {out}')
    start_time=time.perf_counter()
    input_channel=a.channel if len(rec['audio_paths'])==1 else 0
    audio_path=Path(rec['audio_paths'][0 if len(rec['audio_paths'])==1 else a.channel])
    if sf.info(audio_path).samplerate!=16000:raise ValueError('No resampling')
    original_audio_path=audio_path
    pcm_conversion=None
    if sf.info(audio_path).subtype!='PCM_16':
        if not a.allow_pcm16_cache:
            raise ValueError('Kaldi accepts PCM16 only; explicit --allow-pcm16-cache required for a derived copy')
        original,sr=sf.read(audio_path,dtype='float32',always_2d=True)
        original=original[:,input_channel]
        quantized=np.rint(original.astype(np.float64)*32768)
        if not np.isfinite(quantized).all() or quantized.min()<-32768 or quantized.max()>32767:
            raise ValueError('PCM16 conversion would clip; no implicit gain normalization')
        quantized=quantized.astype(np.int16)
        audio_path=out/'input_channel_pcm16.wav'
        sf.write(audio_path,quantized,sr,subtype='PCM_16');input_channel=0
        error=original.astype(np.float64)-quantized.astype(np.float64)/32768
        pcm_conversion=dict(profile='explicit_derived_mono_PCM16_cache',rounding='nearest, ties to even',
            sample_count=len(original),sample_rate=sr,normalization=False,resampling=False,
            clipping=False,max_absolute_quantization_error=float(np.max(np.abs(error))),
            rms_quantization_error=float(np.sqrt(np.mean(error**2))),path=str(audio_path),sha256=digest(audio_path))
    data=out/'data';data.mkdir();key='recording'
    (data/'wav.scp').write_text(f'{key} {audio_path}\n')
    rttm=out/'initial.rttm'
    rttm.write_text(''.join(f'SPEAKER {key} 1 {u["start"]:.8f} {u["end"]-u["start"]:.8f} <NA> <NA> {u["speaker"]} <NA> <NA>\n'
                          for u in prior['segments']))
    speakers=sorted({str(u['speaker']) for u in prior['segments']})
    ivdata=out/'ivector_data'
    prepare=source/'local/prepare_ivector_extractor_dir_with_rttm.py'
    original_code=prepare.read_text()
    if original_code.count('list(spk_weights)')!=1:raise ValueError('Unexpected author preparation source')
    compatibility=out/'prepare_ivector_numpy2_compat.py'
    compatibility.write_text(original_code.replace('list(spk_weights)','spk_weights.tolist()'))
    run(sys.executable,[compatibility,
        '--silence_weight','0','--overlap_weight','0','--datadir',data,
        '--ivector_dir',ivdata,'--rttm',rttm,'--max_speaker',str(len(speakers)),
        '--min_segment_length','10'])
    # The author script quantizes prior intervals to 10 ms and removes overlap.
    # Add only the explicitly selected physical input channel to its segments.
    segs=[line.split() for line in (ivdata/'segments').read_text().splitlines()]
    if not segs:raise ValueError('No exclusive >=100 ms prior segments')
    (ivdata/'segments').write_text(''.join(' '.join(row+[str(input_channel)])+'\n' for row in segs))
    spk2utt=defaultdict(list)
    for line in (ivdata/'utt2spk').read_text().splitlines():
        utt,spk=line.split();spk2utt[spk].append(utt)
    if set(spk2utt)!={key+'-'+s for s in speakers}:
        raise ValueError('Some speakers have no usable enrollment; no zero/fake embeddings')
    (ivdata/'spk2utt').write_text(''.join(spk+' '+' '.join(sorted(us))+'\n' for spk,us in sorted(spk2utt.items())))
    run('extract-segments',[f'scp:{data}/wav.scp',ivdata/'segments',f'ark:{out}/segments.ark'])
    run('compute-mfcc-feats',[f'--config={source}/conf/mfcc_hires_16k.conf',f'ark:{out}/segments.ark',f'ark:{out}/mfcc_raw.ark'])
    # Match the author's make_mfcc.sh lossy feature storage before extraction.
    run('copy-feats',['--compress=true',f'ark:{out}/mfcc_raw.ark',f'ark,scp:{out}/mfcc.ark,{out}/mfcc.scp'])
    run('apply-cmvn-online',[f'--spk2utt=ark:{ivdata}/spk2utt',f'--config={extractor}/online_cmvn.conf',
        extractor/'global_cmvn.stats',f'scp:{out}/mfcc.scp',f'ark:{out}/mfcc_online_cmn.ark'])
    splice=(extractor/'splice_opts').read_text().split()
    for name,feat in [('gmm','mfcc_online_cmn.ark'),('ivector','mfcc.ark')]:
        run('splice-feats',[*splice,f'ark:{out}/{feat}',f'ark:{out}/{name}_spliced.ark'])
        run('transform-feats',[extractor/'final.mat',f'ark:{out}/{name}_spliced.ark',f'ark:{out}/{name}_feats.ark'])
    run('gmm-global-get-post',['--n=5','--min-post=0.025',extractor/'final.dubm',f'ark:{out}/gmm_feats.ark',f'ark:{out}/post.ark'])
    run('weight-post',[f'ark:{out}/post.ark',f'ark:{ivdata}/weights',f'ark:{out}/weighted_post.ark'])
    run('ivector-extract',['--num-threads=1','--acoustic-weight=0.1','--compute-objf-change=true',
        '--max-count=75',f'--spk2utt=ark:{ivdata}/spk2utt',extractor/'final.ie',
        f'ark:{out}/ivector_feats.ark',f'ark:{out}/weighted_post.ark',f'ark,t:{out}/ivectors.ark'])
    fbank_cfg=out/'fbank.conf'
    fbank_cfg.write_text((source/'conf/fbank_16k.conf').read_text()+f'\n--frame-shift={a.fbank_frame_shift_ms}\n--channel={input_channel}\n')
    run('compute-fbank-feats',[f'--config={fbank_cfg}',f'scp:{data}/wav.scp',f'ark:{out}/fbank_raw.ark'])
    run('copy-feats',['--compress=true',f'ark:{out}/fbank_raw.ark',f'ark:{out}/fbank_compressed.ark'])
    run('apply-cmvn-sliding',['--norm-vars=false','--center=true','--cmn-window=300',
        f'ark:{out}/fbank_compressed.ark',f'ark:{out}/fbank.ark'])
    with kaldiio.ReadHelper(f'ark:{out}/ivectors.ark') as reader:
        ivectors={k.removeprefix(key+'-'):v for k,v in reader}
    with kaldiio.ReadHelper(f'ark:{out}/fbank.ark') as reader:
        fbanks=dict(reader)
    fbank=fbanks[key];embedding=np.stack([ivectors[s] for s in speakers])
    if fbank.shape[1]!=40 or embedding.shape!=(len(speakers),100) or not all(np.isfinite(x).all() for x in [fbank,embedding]):
        raise RuntimeError('Invalid real features/embeddings')
    # DCF decode decision-grid convention, distinct from FBANK acoustic center.
    times=np.arange(len(fbank))*a.fbank_frame_shift_ms/1000
    activity=np.zeros((len(speakers),len(times)),np.float32)
    for u in prior['segments']:
        ia=int(u['start']*1000/a.fbank_frame_shift_ms)
        ib=ia+int((u['end']-u['start'])*1000/a.fbank_frame_shift_ms)
        activity[speakers.index(str(u['speaker'])),ia:ib]=1
    np.savez_compressed(out/'features.npz',fbank=fbank,ivectors=embedding,initial_activity=activity,decision_times_seconds=times)
    sources=[source/'local/prepare_ivector_extractor_dir_with_rttm.py',source/'local/extract_feature.sh',
        source/'steps/online/nnet2/extract_ivectors.sh',source/'conf/mfcc_hires_16k.conf',source/'conf/fbank_16k.conf']
    meta=dict(status='real_Kaldi_features_and_author_ivectors_completed_not_full_MCA',
        dataset=a.dataset,session=a.session,recording=a.recording,channel=a.channel,
        audio_path=str(original_audio_path),pcm_conversion=pcm_conversion,
        prior_sha256=digest(a.prior),conditioning=prior['conditioning'],
        initial_diarization_provenance=prior['provenance'],speakers=speakers,
        fbank_shape=list(fbank.shape),ivectors_shape=list(embedding.shape),seed=a.seed,
        fbank_provenance=dict(implementation='Kaldi5.5.1172 native binary',frame_shift_ms=a.fbank_frame_shift_ms,
            frame_length_ms=25,snip_edges=True,dither=1,window='povey',cmn_window=300,
            config_sha256=digest(fbank_cfg),decision_time='n*frame_shift; DCF decoder convention',
            acoustic_center='n*frame_shift+12.5ms; not silently called identical to STFT centers',
            profile=('source_NSD_default_10ms' if a.fbank_frame_shift_ms==10 else 'explicit_nondefault_frame_shift_ablation'),
            limitation='10ms matches independent NSD source; SC checkpoint is not the separately trained RTM NSD checkpoint. DCF 16ms STFT hop does not establish a 16ms NSD FBANK hop'),
        ivector_provenance=dict(source='original NSD-MS2S Kaldi extractor and extraction recipe',
            files={f.name:digest(f) for f in extractor.iterdir() if f.is_file()},
            max_count=75,posterior_scale=.1,num_gselect=5,min_post=.025),
        source_hashes={str(p.relative_to(ROOT)):digest(p) for p in sources},
        compatibility_patch=dict(source_sha256=digest(prepare),overlay_sha256=digest(compatibility),
            change='list(spk_weights) -> spk_weights.tolist(); NumPy2 scalar repr repair only'),
        binaries={name:digest(bins/name) for name in ['compute-mfcc-feats','compute-fbank-feats','ivector-extract']},
        wall_seconds=time.perf_counter()-start_time,performance_metrics=None,
        random_note='Python seed recorded; native Kaldi dither uses its own default random state, not a claimed seed2026 override')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)


if __name__=='__main__':main()
