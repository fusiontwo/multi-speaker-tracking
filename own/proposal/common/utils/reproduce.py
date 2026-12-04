"""Recompute one study from its journals, optionally running the associated local inference."""
import argparse,datetime,json,os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
experiments=sorted((root/'experiments').glob('E[0-9][0-9]_*'))
# Each model retains its own installed environment and checkpoint.
interpreters={'vad':Path('/usr/bin/python3'),'eval':root/'evaluation/.venv/bin/python','voice':root/'acoustic-only/.venv/bin/python',
              'qwen':root/'llm-only/.venv/bin/python','asr':root.parents[1]/'motivation_exp/.venv/bin/python',
              'diar':root.parent/'baseline/.artifacts/env/diarizen-gpu/bin/python','py':Path(sys.executable)}
# Prefix * marks local, checkpointed inference. @ designates an opt-in subscription call.
recipes=[
 [('eval','main'),('eval','mapping_sensitivity'),('eval','provenance'),('eval','diagnostics')],
 [('eval','main'),('eval','coverage'),('py','official_metadata'),('eval','metadata'),('eval','ambiguity_views'),('qwen','*raw_ambiguity'),('eval','enrich'),('voice','*E08:audio --protocol-c'),('eval','selection')],
 [('eval','prepare'),('voice','*extract'),('eval','main'),('eval','external_prepare'),('voice','*external_audio'),('eval','external_score'),('eval','analyze'),('eval','paired_doses'),('eval','astra_dose_prepare'),('py','@E11:astra_select_infer --panel enrollment'),('eval','astra_dose_score'),('py','*local_matched_dose'),('py','*high_dose_panel'),('eval','high_dose_score'),('eval','local_dose_score'),('eval','dose_interaction')],
 [('eval','prepare'),('py','*infer --model 30b --threads 2'),('py','*infer --model 4b-control --threads 2'),('py','@astra'),('eval','analyze'),('qwen','*original_replay --limit 902'),('eval','original_replay_score'),('py','*runtime_audit'),('eval','runtime_score'),('eval','within_run'),('eval','context_interaction'),('eval','astra_panel'),('eval','strata'),('eval','validation_selection'),('eval','*oracle_candidates --infer'),('eval','oracle_candidates')],
 [('eval','main'),('qwen','*reencode'),('eval','sensitivity')],
 [('eval','main'),('eval','simulate'),('eval','scenarios'),('eval','tracked_sources'),('eval','measured_rir')],
 [('eval','main'),('voice','*intervene'),('eval','analyze'),('voice','*stability'),('eval','stability_analysis'),('diar','*second_encoder'),('eval','compare_encoders')],
 [('eval','main'),('eval','cases'),('eval','joint_null'),('eval','language_implementations')],
 [('eval','prepare'),('voice','*audio'),('eval','main'),('eval','contrast'),('eval','matched_arrays'),('eval','ami_annotations'),('eval','speaker_clusters'),('eval','wolf_reference'),('voice','*wolf_audio'),('eval','wolf_score'),('eval','earnings_replay'),('voice','*earnings_audio'),('eval','earnings_score')],
 [('eval','main'),('eval','cross'),('eval','roster_profiles'),('eval','wolf_twelve'),('voice','*wolf_twelve_audio'),('eval','wolf_twelve_score'),('eval','probe_ten'),('voice','*probe_audio'),('asr','*probe_asr'),('eval','probe_score'),('eval','target_transcript')],
 [('eval','features'),('eval','main'),('eval','language_scores'),('eval','language_consistency'),('eval','transport')],
 [('eval','main'),('eval','paired'),('eval','transfer'),('eval','token_fusion'),('eval','acoustic_control'),('eval','astra_select_prepare'),('py','@astra_select_infer'),('eval','astra_select_score')],
 [('eval','prepare'),('eval','oracle'),('vad','*segment webrtc'),('asr','*segment asr'),('diar','*diarize'),('voice','*attribute webrtc asr diarizen oracle_activity'),('eval','text_panel'),('eval','main'),('eval','score_language'),('eval','reference_scorer'),('vad','*online_routes'),('eval','routed_score'),('eval','risk_transfer'),('eval','reference_scorer'),('eval','score_small_language')],
 [('eval','prepare'),('voice','*capture'),('eval','notsofar'),('eval','main'),('eval','paired'),('eval','spatial_information'),('eval','channel_quality')],
 [('eval','main'),('eval','natural'),('eval','modalities'),('eval','matched_budget'),('eval','*causal_channels'),('eval','causal_policy'),('eval','*retain_core'),('eval','retain_core_score'),('eval','endpoint_setup'),('voice','*endpoint_benchmark'),('eval','endpoint_score'),('eval','equal_budget')],
]
def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('experiment',choices=[p.name[:3] for p in experiments])
    cli.add_argument('--inference',action='store_true');cli.add_argument('--subscription',action='store_true')
    cli.add_argument('--list',action='store_true');args=cli.parse_args()
    i=int(args.experiment[1:]);rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
    env=os.environ|{'PYTHONPATH':os.pathsep.join(map(str,[root,root/'common/evaluation',root/'evaluation'])),
                      'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'',
                      'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','OVERNIGHT_RUN_ID':rid,'OVERNIGHT_ASTRA_WORKERS':'1'}
    for engine,line in recipes[i]:
        inference=line.startswith('*');subscription=line.startswith('@')
        if inference and not args.inference or subscription and not args.subscription:continue
        parts=line.lstrip('*@').split();name=parts[0];j=i
        if ':' in name:
            ex,name=name.split(':');j=int(ex[1:])
        cmd=[str(interpreters[engine]),'-u',str(experiments[j]/'src'/(name+'.py')),*parts[1:]]
        print(' '.join(cmd),flush=True)
        if not args.list:
            local=env.copy()
            if engine=='vad':local['PYTHONPATH']=str(Path.home()/'speech-official-XyMSS1/tools/rsl-vad')+':'+env['PYTHONPATH']
            subprocess.run(cmd,cwd=root,env=local,check=True)
    if args.inference and i in (1,2,8,9,12):
        cmd=[sys.executable,'-u',str(root/'common/evaluation/language_batch.py'),str(i),'--threads','2']
        print(' '.join(cmd),flush=True)
        if not args.list:
            subprocess.run(cmd,cwd=root,env=env,check=True)
            repeat=['analyze','external_score','paired_doses'] if i==2 else (['main','contrast','earnings_score','matched_arrays'] if i==8 else (['score_language'] if i==12 else (['probe_score'] if i==9 else ['selection'])))
            for name in repeat:subprocess.run([str(interpreters['eval']),str(experiments[i]/'src'/(name+'.py'))],cwd=root,env=env,check=True)
if __name__=='__main__':main()
